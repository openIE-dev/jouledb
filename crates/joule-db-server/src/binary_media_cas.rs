//! Zero-Tag Binary Media, 3D Scene, & Model Tensor CAS Span Indexer (`binary_media_cas`).
//!
//! Bridges `LoreWorldEngine` (`FastCDC` + sparse `Hole` binary CAS + `WebDAV HTTP 206` range
//! mounts) directly into `ScholarMorphicRuntime` (`DeformableAttractorStore` + `COSE_Sign1`
//! `PricePerDistinctionReceipt`) and the 14th live `WorldCommit` SQL catalog table
//! `sys_world_media_spans`:
//!
//! 1. **`WAV` / `RIFF` Uncompressed PCM Audio (`.wav`):**
//!    Parses `fmt ` & `data` chunks and slices raw PCM audio into seekable temporal windows
//!    (`audio_window_ms`, default `1000 ms`), extracting 8 physical acoustic descriptors
//!    (`[rms_norm, peak, zcr, diff1_flux, low_band, mid_band, high_band, crest_factor]`) and
//!    exact file byte offsets `#bytes=start-end&t=start_ms`.
//! 2. **Images & Raw Keyframes (`.ppm`, `.bmp`, `.png`):**
//!    Extracts luminance, opponent chromaticity (`R-G`, `B-Y`), horizontal/vertical Sobel-style
//!    edge energy, top/bottom contrast, `IHDR` geometry, `tEXt` metadata, and pixel/IDAT byte spans.
//! 3. **3D Spatial Assets (`glTF 2.0` Binary `.glb` & Wavefront `.obj`):**
//!    Reads `.glb` JSON Chunk 0 + `BIN` Chunk 1 offsets via $O(\log N)$ sparse range reads,
//!    computing 3D bounding-box centroids `spatial_xyz = [cx, cy, cz]`, extents `[dx, dy, dz]`,
//!    and exact `bufferView` geometry byte spans inside the `.glb` container.
//! 4. **AI / ML Model Weights (`.safetensors`):**
//!    Reads only the `8`-byte + JSON header via $O(\log N)$ sparse range read (plus optional
//!    `256`-byte sparse tensor prefix probe) without decompressing multi-GiB tensor bodies,
//!    indexing every tensor's `dtype`, `shape`, parameter count, and exact `HTTP 206` byte slice!

use crate::query::QueryErrorResponse;
use crate::scholar_morphic_routes::ScholarMorphicRuntime;
use crate::world_commit::WorldRuntime;
use joule_db_amorphic::morphic_distinction::{MorphicClaimInput, MorphicModality, PmestFacets};
use serde::{Deserialize, Serialize};
use serde_json::Value as JsonValue;
use std::collections::BTreeMap;
use std::time::{SystemTime, UNIX_EPOCH};

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Content-addressed sub-file media, 3D geometry, or model-tensor span indexed from `LoreWorldEngine`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BinaryMediaSpanRecord {
    pub span_id: String,
    pub world: String,
    pub path: String,
    pub format: String,
    pub modality: String,
    pub label: String,
    pub byte_start: u64,
    pub byte_end: u64,
    pub byte_len: u64,
    pub t_start_ms: u64,
    pub t_end_ms: u64,
    pub spatial_xyz: Option<[f32; 3]>,
    pub feature_summary: Vec<f32>,
    pub citation_uri: String,
    pub content_cid: String,
    pub root_blake3: String,
    pub summary_text: String,
    pub indexed_at_ms: u64,
}

/// Request parameters for `WORLD INDEX MEDIA`, `POST /api/v1/worlds/{world}/media/index`, and MCP `world.index_binary_media`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct BinaryMediaIndexRequest {
    #[serde(default)]
    pub path_prefix: Option<String>,
    #[serde(default)]
    pub audio_window_ms: Option<u64>,
    #[serde(default)]
    pub max_spans_per_file: Option<usize>,
    #[serde(default)]
    pub ingest_morphic: Option<bool>,
    #[serde(default)]
    pub channel_owner: Option<String>,
}

/// Cryptographically attested receipt returned by `index_world_binary_media`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BinaryMediaIndexReceipt {
    pub world: String,
    pub path_prefix: String,
    pub files_scanned: usize,
    pub files_indexed: usize,
    pub spans_extracted: usize,
    pub morphic_states_ingested: usize,
    pub morphic_states_deduplicated: usize,
    pub formats_detected: BTreeMap<String, usize>,
    pub sample_citations: Vec<String>,
    pub index_attestation_blake3: String,
}

struct RawExtractedSpan {
    format: &'static str,
    modality: MorphicModality,
    modality_label: &'static str,
    label: String,
    summary_text: String,
    byte_start: u64,
    byte_end: u64,
    t_start_ms: u64,
    t_end_ms: u64,
    media_duration_ms: u64,
    spectral: Vec<f32>,
    visual: Vec<f32>,
    sensor: Vec<f32>,
    spatial_xyz: Option<[f32; 3]>,
    matter_tags: Vec<String>,
}

fn is_supported_binary_media_path(path: &str) -> bool {
    let low = path.to_ascii_lowercase();
    [
        ".wav",
        ".ppm",
        ".bmp",
        ".png",
        ".glb",
        ".obj",
        ".safetensors",
        ".gguf",
        ".stl",
        ".step",
        ".stp",
        ".mp4",
        ".m4a",
        ".mov",
        ".pdf",
        ".sqlite",
        ".sqlite3",
        ".db",
    ]
    .iter()
    .any(|ext| low.ends_with(ext))
}

fn format_seekable_dav_uri(
    world: &str,
    norm_path: &str,
    byte_start: u64,
    byte_end: u64,
    t_start_ms: u64,
    t_end_ms: u64,
) -> String {
    let end_incl = if byte_end > byte_start {
        byte_end - 1
    } else {
        byte_start
    };
    if t_end_ms > 0 {
        format!(
            "/dav/worlds/{world}{norm_path}#bytes={byte_start}-{end_incl}&t={t_start_ms}-{t_end_ms}ms"
        )
    } else {
        format!("/dav/worlds/{world}{norm_path}#bytes={byte_start}-{end_incl}")
    }
}

/// Scan binary media, 3D scene, and `.safetensors` files in `world`, register their exact
/// sub-chunk byte spans in `sys_world_media_spans`, and batch-ingest them into `ScholarMorphicRuntime`.
pub fn index_world_binary_media(
    world_rt: &WorldRuntime,
    scholar_opt: Option<&ScholarMorphicRuntime>,
    world: &str,
    req: &BinaryMediaIndexRequest,
) -> Result<BinaryMediaIndexReceipt, QueryErrorResponse> {
    if !world_rt.has_world(world) {
        return Err(QueryErrorResponse::execution_error(&format!(
            "world '{world}' not found"
        )));
    }
    let raw_prefix = req.path_prefix.as_deref().unwrap_or("/").trim();
    let norm_prefix = if raw_prefix.is_empty() || raw_prefix == "/" {
        "/".to_string()
    } else if raw_prefix.starts_with('/') {
        raw_prefix.to_string()
    } else {
        format!("/{raw_prefix}")
    };
    let window_ms = req.audio_window_ms.unwrap_or(1_000).clamp(100, 60_000);
    let max_spans = req.max_spans_per_file.unwrap_or(256).clamp(1, 4_096);
    let do_morphic = req.ingest_morphic.unwrap_or(true);
    let owner = req
        .channel_owner
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or("LoreWorldCAS");

    let all_paths = world_rt.list_effective_paths(world, true);
    let mut files_scanned = 0usize;
    let mut files_indexed = 0usize;
    let mut formats_detected: BTreeMap<String, usize> = BTreeMap::new();
    let mut pending_records: Vec<(String, Vec<BinaryMediaSpanRecord>)> = Vec::new();
    let mut morphic_batch: Vec<MorphicClaimInput> = Vec::new();
    let mut batch_to_rec_pos: Vec<(usize, usize)> = Vec::new();
    let ts_now = now_ms();

    for path in all_paths {
        if norm_prefix != "/" && !path.starts_with(&norm_prefix) {
            continue;
        }
        if !is_supported_binary_media_path(&path) {
            continue;
        }
        files_scanned += 1;

        let root_blake3 = world_rt
            .lore()
            .stat_manifest(world, &path)
            .map(|m| m.root_address.blake3_hex)
            .unwrap_or_else(|| {
                if let Ok(Some((head, total))) =
                    world_rt.read_effective_range(world, &path, 0, 4096)
                {
                    let mut h = blake3::Hasher::new();
                    h.update(&total.to_le_bytes());
                    h.update(&head);
                    h.finalize().to_hex().to_string()
                } else {
                    "0".repeat(64)
                }
            });

        let extracted = extract_spans_for_world_file(world_rt, world, &path, window_ms, max_spans)?;
        if extracted.is_empty() {
            continue;
        }

        files_indexed += 1;
        let file_idx = pending_records.len();
        let mut file_recs = Vec::with_capacity(extracted.len());

        for (span_ord, sp) in extracted.into_iter().enumerate() {
            *formats_detected.entry(sp.format.to_string()).or_insert(0) += 1;
            let citation_uri = format_seekable_dav_uri(
                world,
                &path,
                sp.byte_start,
                sp.byte_end,
                sp.t_start_ms,
                sp.t_end_ms,
            );
            let mut sid_hasher = blake3::Hasher::new();
            sid_hasher.update(b"jouledb.media_span.v1:");
            sid_hasher.update(world.as_bytes());
            sid_hasher.update(path.as_bytes());
            sid_hasher.update(&sp.byte_start.to_le_bytes());
            sid_hasher.update(&sp.byte_end.to_le_bytes());
            sid_hasher.update(sp.label.as_bytes());
            let span_id = format!("mspan-{}", &sid_hasher.finalize().to_hex()[..24]);

            let feat_summary = if !sp.spectral.is_empty() {
                sp.spectral.clone()
            } else if !sp.visual.is_empty() {
                sp.visual.clone()
            } else {
                sp.sensor.clone()
            };

            let rec = BinaryMediaSpanRecord {
                span_id: span_id.clone(),
                world: world.to_string(),
                path: path.clone(),
                format: sp.format.to_string(),
                modality: sp.modality_label.to_string(),
                label: sp.label.clone(),
                byte_start: sp.byte_start,
                byte_end: sp.byte_end,
                byte_len: sp.byte_end.saturating_sub(sp.byte_start),
                t_start_ms: sp.t_start_ms,
                t_end_ms: sp.t_end_ms,
                spatial_xyz: sp.spatial_xyz,
                feature_summary: feat_summary,
                citation_uri: citation_uri.clone(),
                content_cid: format!("cid:blake3:{}", &span_id[6..]),
                root_blake3: root_blake3.clone(),
                summary_text: sp.summary_text.clone(),
                indexed_at_ms: ts_now,
            };
            file_recs.push(rec);

            if do_morphic {
                let mut matter = sp.matter_tags;
                matter.push(format!("format:{}", sp.format));
                matter.push(format!("bytes:{}-{}", sp.byte_start, sp.byte_end));
                let space_vec = match sp.spatial_xyz {
                    Some([x, y, z]) => vec![
                        format!("world:{world}"),
                        format!("path:{path}"),
                        format!("xyz:{x:.3},{y:.3},{z:.3}"),
                    ],
                    None => vec![format!("world:{world}"), format!("path:{path}")],
                };
                let pmest = PmestFacets {
                    personality: vec![owner.to_string(), sp.label.clone()],
                    matter,
                    energy: Vec::new(),
                    space: space_vec,
                    time: vec![format!("t_ms:{}", sp.t_start_ms)],
                };
                morphic_batch.push(MorphicClaimInput {
                    seam: "lore_binary_cas".to_string(),
                    media_id: format!("{world}:{path}"),
                    citation_uri,
                    modality: sp.modality,
                    speaker: sp.label,
                    channel_owner: owner.to_string(),
                    t_start_ms: sp.t_start_ms,
                    t_end_ms: sp.t_end_ms,
                    media_duration_ms: sp.media_duration_ms,
                    quote: sp.summary_text.clone(),
                    statement: sp.summary_text,
                    upstream_source_blake3: Some(root_blake3.clone()),
                    verification_mask: Some("verified_cas_binary_span".to_string()),
                    spectral_features: sp.spectral,
                    visual_features: sp.visual,
                    sensor_readings: sp.sensor,
                    spatial_xyz: sp.spatial_xyz,
                    pmest: Some(pmest),
                });
                batch_to_rec_pos.push((file_idx, span_ord));
            }
        }
        pending_records.push((path, file_recs));
    }

    let mut morphic_ingested = 0usize;
    let mut morphic_dedup = 0usize;
    if do_morphic
        && !morphic_batch.is_empty()
        && let Some(scholar) = scholar_opt
    {
        let outcomes = scholar
            .ingest_binary_claims_for_world(world, morphic_batch)
            .map_err(|e| QueryErrorResponse::execution_error(&e))?;
        for ((fi, si), (cid, is_new, _)) in batch_to_rec_pos.into_iter().zip(outcomes.into_iter()) {
            if is_new {
                morphic_ingested += 1;
            } else {
                morphic_dedup += 1;
            }
            if let Some((_, recs)) = pending_records.get_mut(fi)
                && let Some(r) = recs.get_mut(si)
            {
                r.content_cid = cid;
            }
        }
    }

    let mut spans_extracted = 0usize;
    let mut sample_citations = Vec::new();
    let mut att_hasher = blake3::Hasher::new();
    att_hasher.update(b"jouledb.binary_media_index.v1:");
    att_hasher.update(world.as_bytes());

    for (path, recs) in pending_records {
        spans_extracted += recs.len();
        for r in &recs {
            att_hasher.update(r.span_id.as_bytes());
            att_hasher.update(r.content_cid.as_bytes());
            if sample_citations.len() < 8 {
                sample_citations.push(r.citation_uri.clone());
            }
        }
        world_rt.lore().put_media_spans_for_file(world, &path, recs);
    }

    Ok(BinaryMediaIndexReceipt {
        world: world.to_string(),
        path_prefix: norm_prefix,
        files_scanned,
        files_indexed,
        spans_extracted,
        morphic_states_ingested: morphic_ingested,
        morphic_states_deduplicated: morphic_dedup,
        formats_detected,
        sample_citations,
        index_attestation_blake3: att_hasher.finalize().to_hex().to_string(),
    })
}

fn extract_spans_for_world_file(
    world_rt: &WorldRuntime,
    world: &str,
    path: &str,
    window_ms: u64,
    max_spans: usize,
) -> Result<Vec<RawExtractedSpan>, QueryErrorResponse> {
    let low = path.to_ascii_lowercase();
    if low.ends_with(".safetensors") {
        return extract_safetensors_sparse(world_rt, world, path, max_spans);
    }
    if low.ends_with(".gguf") {
        return extract_gguf_sparse(world_rt, world, path, max_spans);
    }
    if low.ends_with(".glb") {
        return extract_glb_sparse(world_rt, world, path, max_spans);
    }
    if low.ends_with(".mp4") || low.ends_with(".m4a") || low.ends_with(".mov") {
        return extract_mp4_isobmff_sparse(world_rt, world, path, max_spans);
    }
    if low.ends_with(".sqlite") || low.ends_with(".sqlite3") || low.ends_with(".db") {
        return extract_sqlite3_header_spans(world_rt, world, path, max_spans);
    }

    // Read up to 64 MiB for acoustic/image/CAD/PDF inspection via sparse range read:
    let Some((bytes, logical_size)) =
        world_rt.read_effective_range(world, path, 0, 64 * 1024 * 1024)?
    else {
        return Ok(Vec::new());
    };
    if bytes.is_empty() {
        return Ok(Vec::new());
    }

    if low.ends_with(".wav") {
        Ok(extract_wav_pcm_spans(&bytes, path, window_ms, max_spans))
    } else if low.ends_with(".ppm") {
        Ok(extract_ppm_spans(&bytes, path))
    } else if low.ends_with(".bmp") {
        Ok(extract_bmp_spans(&bytes, path))
    } else if low.ends_with(".png") {
        Ok(extract_png_spans(&bytes, logical_size, path))
    } else if low.ends_with(".obj") {
        Ok(extract_obj_mesh_spans(&bytes, path, max_spans))
    } else if low.ends_with(".stl") {
        Ok(extract_stl_cad_spans(&bytes, logical_size, path))
    } else if low.ends_with(".step") || low.ends_with(".stp") {
        Ok(extract_step_iso10303_spans(&bytes, path, max_spans))
    } else if low.ends_with(".pdf") {
        Ok(extract_pdf_document_spans(
            &bytes,
            logical_size,
            path,
            max_spans,
        ))
    } else {
        Ok(Vec::new())
    }
}

/// Zero-ETL sparse binary header + span inspector for any file in a `WorldCommit` branch.
pub fn inspect_world_binary_header(
    world_rt: &WorldRuntime,
    world: &str,
    raw_path: &str,
) -> Result<JsonValue, QueryErrorResponse> {
    if !world_rt.has_world(world) {
        return Err(QueryErrorResponse::execution_error(&format!(
            "world '{world}' not found"
        )));
    }
    let path = if raw_path.starts_with('/') {
        raw_path.to_string()
    } else {
        format!("/{}", raw_path.trim())
    };
    let Some((magic_buf, logical_bytes)) = world_rt.read_effective_range(world, &path, 0, 64)?
    else {
        return Err(QueryErrorResponse::execution_error(&format!(
            "path '{path}' not found in world '{world}'"
        )));
    };
    let spans = extract_spans_for_world_file(world_rt, world, &path, 1_000, 64)?;
    let detected_format = spans.first().map(|s| s.format).unwrap_or_else(|| {
        if magic_buf.starts_with(b"GGUF") {
            "gguf"
        } else if magic_buf.starts_with(b"SQLite format 3\0") {
            "sqlite3"
        } else if magic_buf.starts_with(b"%PDF-") {
            "pdf"
        } else if magic_buf.len() >= 8 && &magic_buf[4..8] == b"ftyp" {
            "mp4_isobmff"
        } else if magic_buf.starts_with(b"glTF") {
            "glb_gltf2"
        } else if magic_buf.starts_with(b"RIFF") {
            "wav_pcm"
        } else if magic_buf.starts_with(b"ISO-10303-21") {
            "step_iso10303"
        } else {
            "binary_blob"
        }
    });
    let span_items: Vec<JsonValue> = spans
        .iter()
        .map(|sp| {
            serde_json::json!({
                "label": sp.label,
                "format": sp.format,
                "modality": sp.modality_label,
                "byte_start": sp.byte_start,
                "byte_end": sp.byte_end,
                "byte_len": sp.byte_end.saturating_sub(sp.byte_start),
                "t_start_ms": sp.t_start_ms,
                "t_end_ms": sp.t_end_ms,
                "spatial_xyz": sp.spatial_xyz,
                "citation_uri": format_seekable_dav_uri(
                    world,
                    &path,
                    sp.byte_start,
                    sp.byte_end,
                    sp.t_start_ms,
                    sp.t_end_ms
                ),
                "summary": sp.summary_text,
            })
        })
        .collect();
    let magic_hex: String = magic_buf
        .iter()
        .take(16)
        .map(|b| format!("{b:02x}"))
        .collect();
    Ok(serde_json::json!({
        "ok": true,
        "world": world,
        "path": path,
        "logical_bytes": logical_bytes,
        "detected_format": detected_format,
        "magic_prefix_hex": magic_hex,
        "span_count": span_items.len(),
        "spans": span_items,
    }))
}

// ── 1. WAV / RIFF Uncompressed PCM Audio Parser ─────────────────────────────

fn extract_wav_pcm_spans(
    bytes: &[u8],
    path: &str,
    window_ms: u64,
    max_spans: usize,
) -> Vec<RawExtractedSpan> {
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Vec::new();
    }
    let mut audio_format: u16 = 1;
    let mut channels: u16 = 1;
    let mut sample_rate: u32 = 16_000;
    let mut bits_per_sample: u16 = 16;
    let mut data_offset: Option<usize> = None;
    let mut data_len: usize = 0;

    let mut pos = 12usize;
    while pos + 8 <= bytes.len() {
        let chunk_id = &bytes[pos..pos + 4];
        let chunk_sz = u32::from_le_bytes([
            bytes[pos + 4],
            bytes[pos + 5],
            bytes[pos + 6],
            bytes[pos + 7],
        ]) as usize;
        let body_start = pos + 8;
        let body_end = body_start.saturating_add(chunk_sz).min(bytes.len());
        if chunk_id == b"fmt " && body_end >= body_start + 16 {
            let f = &bytes[body_start..body_end];
            audio_format = u16::from_le_bytes([f[0], f[1]]);
            channels = u16::from_le_bytes([f[2], f[3]]).max(1);
            sample_rate = u32::from_le_bytes([f[4], f[5], f[6], f[7]]).max(1);
            bits_per_sample = u16::from_le_bytes([f[14], f[15]]).max(8);
        } else if chunk_id == b"data" {
            data_offset = Some(body_start);
            data_len = body_end.saturating_sub(body_start);
            break;
        }
        let padded = chunk_sz.saturating_add(chunk_sz & 1);
        pos = body_start.saturating_add(padded);
    }

    let Some(d_off) = data_offset else {
        return Vec::new();
    };
    if data_len == 0 || !matches!(audio_format, 1 | 3) {
        return Vec::new();
    }
    let bytes_per_sample = ((bits_per_sample as usize) / 8).max(1);
    let frame_bytes = bytes_per_sample.saturating_mul(channels as usize).max(1);
    let total_frames = data_len / frame_bytes;
    if total_frames == 0 {
        return Vec::new();
    }
    let total_duration_ms = ((total_frames as u64).saturating_mul(1_000)) / (sample_rate as u64);
    let frames_per_win = (((sample_rate as u64).saturating_mul(window_ms)) / 1_000).max(1) as usize;

    let mut out = Vec::new();
    let mut f_start = 0usize;
    let mut win_idx = 0usize;
    while f_start < total_frames && out.len() < max_spans {
        let f_end = (f_start + frames_per_win).min(total_frames);
        let b_start = d_off + f_start * frame_bytes;
        let b_end = d_off + f_end * frame_bytes;
        let slice = &bytes[b_start..b_end];

        let t_start_ms = ((f_start as u64).saturating_mul(1_000)) / (sample_rate as u64);
        let t_end_ms = ((f_end as u64).saturating_mul(1_000)) / (sample_rate as u64).max(1);
        let te = t_end_ms.max(t_start_ms + 1);

        // Decode mono-averaged samples in [-1.0, 1.0]:
        let n_frames = f_end - f_start;
        let mut sum_sq = 0.0f64;
        let mut peak = 0.0f32;
        let mut zc = 0usize;
        let mut diff1_sq = 0.0f64;
        let mut low_acc = 0.0f64;
        let mut high_acc = 0.0f64;
        let mut prev_s = 0.0f32;
        let mut lp_state = 0.0f32;

        for fi in 0..n_frames {
            let base = fi * frame_bytes;
            let s: f32 = match (audio_format, bytes_per_sample) {
                (1, 1) => ((slice[base] as f32) - 128.0) / 128.0,
                (1, 2) if base + 2 <= slice.len() => {
                    (i16::from_le_bytes([slice[base], slice[base + 1]]) as f32) / 32768.0
                }
                (1, 4) if base + 4 <= slice.len() => {
                    (i32::from_le_bytes([
                        slice[base],
                        slice[base + 1],
                        slice[base + 2],
                        slice[base + 3],
                    ]) as f32)
                        / 2_147_483_648.0
                }
                (3, 4) if base + 4 <= slice.len() => {
                    let v = f32::from_le_bytes([
                        slice[base],
                        slice[base + 1],
                        slice[base + 2],
                        slice[base + 3],
                    ]);
                    if v.is_finite() {
                        v.clamp(-1.0, 1.0)
                    } else {
                        0.0
                    }
                }
                _ => 0.0,
            };
            let abs_s = s.abs();
            if abs_s > peak {
                peak = abs_s;
            }
            sum_sq += f64::from(s * s);
            if fi > 0 {
                if (s >= 0.0 && prev_s < 0.0) || (s < 0.0 && prev_s >= 0.0) {
                    zc += 1;
                }
                let d = s - prev_s;
                diff1_sq += f64::from(d * d);
            }
            // One-pole low-pass / high-pass split (`alpha = 0.15`):
            lp_state += 0.15 * (s - lp_state);
            let hp = s - lp_state;
            low_acc += f64::from(lp_state * lp_state);
            high_acc += f64::from(hp * hp);
            prev_s = s;
        }

        let nf = (n_frames.max(1)) as f64;
        let rms = (sum_sq / nf).sqrt() as f32;
        let zcr = (zc as f32) / (n_frames.max(1) as f32);
        let flux = (diff1_sq / nf).sqrt() as f32;
        let low_e = (low_acc / nf).sqrt() as f32;
        let high_e = (high_acc / nf).sqrt() as f32;
        let mid_e = (rms - 0.5 * (low_e + high_e)).max(0.0);
        let crest = if rms > 1e-5 {
            (peak / rms).min(10.0) / 10.0
        } else {
            0.0
        };

        let acoustic_regime = if rms < 0.015 {
            "silence_floor"
        } else if zcr > 0.22 {
            "high_frequency_fricative_transient"
        } else if low_e > high_e * 1.6 {
            "low_frequency_harmonic_bass"
        } else {
            "midband_tonal_active"
        };

        let label = format!("wav_win_{win_idx:04}");
        let summary_text = format!(
            "WAV PCM {sample_rate}Hz {channels}ch {bits_per_sample}bit {path} [{t_start_ms}..{te}ms] {acoustic_regime} rms={rms:.3} zcr={zcr:.3}"
        );

        out.push(RawExtractedSpan {
            format: "wav_pcm",
            modality: MorphicModality::Audio,
            modality_label: "audio",
            label,
            summary_text,
            byte_start: b_start as u64,
            byte_end: b_end as u64,
            t_start_ms,
            t_end_ms: te,
            media_duration_ms: total_duration_ms.max(te),
            spectral: vec![rms, peak, zcr, flux, low_e, mid_e, high_e, crest],
            visual: Vec::new(),
            sensor: Vec::new(),
            spatial_xyz: None,
            matter_tags: vec![
                "medium:audio".to_string(),
                format!("sr:{sample_rate}"),
                format!("ch:{channels}"),
                format!("regime:{acoustic_regime}"),
            ],
        });

        f_start = f_end;
        win_idx += 1;
    }
    out
}

// ── 2. PPM / BMP / PNG Visual Frame Parsers ─────────────────────────────────

fn compute_rgb_visual_descriptor(rgb: &[u8], width: usize, height: usize) -> Vec<f32> {
    if width == 0 || height == 0 || rgb.len() < 3 {
        return vec![0.0; 8];
    }
    let n_pix = (rgb.len() / 3).min(width.saturating_mul(height)).max(1);
    let mut sum_l = 0.0f64;
    let mut sum_l2 = 0.0f64;
    let mut sum_rg = 0.0f64;
    let mut sum_by = 0.0f64;
    let mut top_l = 0.0f64;
    let mut bot_l = 0.0f64;
    let mut top_n = 0usize;
    let mut bot_n = 0usize;

    let step = (n_pix / 16_384).max(1);
    let mut sampled = 0usize;
    let mut idx = 0usize;
    while idx < n_pix {
        let base = idx * 3;
        let r = f64::from(rgb[base]) / 255.0;
        let g = f64::from(rgb[base + 1]) / 255.0;
        let b = f64::from(rgb[base + 2]) / 255.0;
        let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        sum_l += luma;
        sum_l2 += luma * luma;
        sum_rg += r - g;
        sum_by += b - 0.5 * (r + g);
        let row = idx / width.max(1);
        if row < height / 2 {
            top_l += luma;
            top_n += 1;
        } else {
            bot_l += luma;
            bot_n += 1;
        }
        sampled += 1;
        idx += step;
    }

    let inv = 1.0 / (sampled.max(1) as f64);
    let mean_l = sum_l * inv;
    let std_l = (sum_l2 * inv - mean_l * mean_l).max(0.0).sqrt();
    let rg = sum_rg * inv;
    let by = sum_by * inv;
    let tb_contrast = (top_l / (top_n.max(1) as f64)) - (bot_l / (bot_n.max(1) as f64));

    // Sample horizontal & vertical gradient energy:
    let mut h_edge = 0.0f64;
    let mut v_edge = 0.0f64;
    let mut edge_cnt = 0usize;
    let y_step = (height / 64).max(1);
    let x_step = (width / 64).max(1);
    let mut y = 0usize;
    while y + 1 < height {
        let mut x = 0usize;
        while x + 1 < width {
            let p0 = (y * width + x) * 3;
            let px = (y * width + (x + 1)) * 3;
            let py = ((y + 1) * width + x) * 3;
            if py + 2 < rgb.len() && px + 2 < rgb.len() {
                let l0 = (0.299 * f64::from(rgb[p0])
                    + 0.587 * f64::from(rgb[p0 + 1])
                    + 0.114 * f64::from(rgb[p0 + 2]))
                    / 255.0;
                let lx = (0.299 * f64::from(rgb[px])
                    + 0.587 * f64::from(rgb[px + 1])
                    + 0.114 * f64::from(rgb[px + 2]))
                    / 255.0;
                let ly = (0.299 * f64::from(rgb[py])
                    + 0.587 * f64::from(rgb[py + 1])
                    + 0.114 * f64::from(rgb[py + 2]))
                    / 255.0;
                h_edge += (lx - l0).abs();
                v_edge += (ly - l0).abs();
                edge_cnt += 1;
            }
            x += x_step;
        }
        y += y_step;
    }
    let einv = 1.0 / (edge_cnt.max(1) as f64);
    let aspect = (width as f32) / (height.max(1) as f32);

    vec![
        mean_l as f32,
        std_l as f32,
        rg as f32,
        by as f32,
        (h_edge * einv) as f32,
        (v_edge * einv) as f32,
        tb_contrast as f32,
        aspect,
    ]
}

fn extract_ppm_spans(bytes: &[u8], path: &str) -> Vec<RawExtractedSpan> {
    if bytes.len() < 11 || &bytes[0..2] != b"P6" {
        return Vec::new();
    }
    // Tokenize 3 ASCII header ints (`width`, `height`, `maxval`), skipping `#` comment lines:
    let mut pos = 2usize;
    let mut header_nums = [0usize; 3];
    let mut found = 0usize;
    while pos < bytes.len() && found < 3 {
        while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
            pos += 1;
        }
        if pos < bytes.len() && bytes[pos] == b'#' {
            while pos < bytes.len() && bytes[pos] != b'\n' {
                pos += 1;
            }
            continue;
        }
        let start = pos;
        while pos < bytes.len() && bytes[pos].is_ascii_digit() {
            pos += 1;
        }
        if pos == start {
            return Vec::new();
        }
        let Ok(s) = std::str::from_utf8(&bytes[start..pos]) else {
            return Vec::new();
        };
        let Ok(v) = s.parse::<usize>() else {
            return Vec::new();
        };
        header_nums[found] = v;
        found += 1;
    }
    if found < 3 || pos >= bytes.len() {
        return Vec::new();
    }
    // Single whitespace delimiter after maxval:
    if bytes[pos].is_ascii_whitespace() {
        pos += 1;
    }
    let (w, h, _maxv) = (header_nums[0], header_nums[1], header_nums[2]);
    if w == 0 || h == 0 || pos >= bytes.len() {
        return Vec::new();
    }
    let pix_bytes = &bytes[pos..];
    let vis = compute_rgb_visual_descriptor(pix_bytes, w, h);
    let tone = if vis[0] > 0.65 {
        "bright_high_key"
    } else if vis[0] < 0.25 {
        "dark_low_key"
    } else {
        "balanced_midtone"
    };
    let color_cast = if vis[2] > 0.12 {
        "warm_crimson"
    } else if vis[3] > 0.12 {
        "cool_cobalt"
    } else {
        "neutral_spectrum"
    };
    let summary = format!(
        "PPM P6 frame {w}x{h} {path} {tone} {color_cast} luma={:.3} contrast={:.3}",
        vis[0], vis[1]
    );
    vec![RawExtractedSpan {
        format: "ppm_frame",
        modality: MorphicModality::Image,
        modality_label: "image",
        label: format!("frame_{w}x{h}"),
        summary_text: summary,
        byte_start: pos as u64,
        byte_end: bytes.len() as u64,
        t_start_ms: 0,
        t_end_ms: 0,
        media_duration_ms: 0,
        spectral: Vec::new(),
        visual: vis,
        sensor: Vec::new(),
        spatial_xyz: None,
        matter_tags: vec![
            "medium:image".to_string(),
            format!("res:{w}x{h}"),
            format!("tone:{tone}"),
            format!("cast:{color_cast}"),
        ],
    }]
}

fn extract_bmp_spans(bytes: &[u8], path: &str) -> Vec<RawExtractedSpan> {
    if bytes.len() < 54 || &bytes[0..2] != b"BM" {
        return Vec::new();
    }
    let pixel_offset = u32::from_le_bytes([bytes[10], bytes[11], bytes[12], bytes[13]]) as usize;
    let width =
        i32::from_le_bytes([bytes[18], bytes[19], bytes[20], bytes[21]]).unsigned_abs() as usize;
    let height =
        i32::from_le_bytes([bytes[22], bytes[23], bytes[24], bytes[25]]).unsigned_abs() as usize;
    let bpp = u16::from_le_bytes([bytes[28], bytes[29]]) as usize;
    if width == 0 || height == 0 || pixel_offset >= bytes.len() || !matches!(bpp, 24 | 32) {
        return Vec::new();
    }
    let step = bpp / 8;
    let raw_pix = &bytes[pixel_offset..];
    let mut rgb = Vec::with_capacity((raw_pix.len() / step) * 3);
    let mut p = 0usize;
    while p + 3 <= raw_pix.len() {
        rgb.push(raw_pix[p + 2]);
        rgb.push(raw_pix[p + 1]);
        rgb.push(raw_pix[p]);
        p += step;
    }
    let vis = compute_rgb_visual_descriptor(&rgb, width, height);
    let summary = format!(
        "BMP {bpp}bpp image {width}x{height} {path} luma={:.3} contrast={:.3}",
        vis[0], vis[1]
    );
    vec![RawExtractedSpan {
        format: "bmp_frame",
        modality: MorphicModality::Image,
        modality_label: "image",
        label: format!("bmp_{width}x{height}"),
        summary_text: summary,
        byte_start: pixel_offset as u64,
        byte_end: bytes.len() as u64,
        t_start_ms: 0,
        t_end_ms: 0,
        media_duration_ms: 0,
        spectral: Vec::new(),
        visual: vis,
        sensor: Vec::new(),
        spatial_xyz: None,
        matter_tags: vec!["medium:image".to_string(), format!("res:{width}x{height}")],
    }]
}

fn extract_png_spans(bytes: &[u8], logical_size: u64, path: &str) -> Vec<RawExtractedSpan> {
    const PNG_SIG: &[u8; 8] = b"\x89PNG\r\n\x1a\n";
    if bytes.len() < 33 || &bytes[0..8] != PNG_SIG {
        return Vec::new();
    }
    let mut width = 0u32;
    let mut height = 0u32;
    let mut bit_depth = 8u8;
    let mut color_type = 2u8;
    let mut idat_start: Option<u64> = None;
    let mut idat_end: u64 = 0;
    let mut text_notes: Vec<String> = Vec::new();

    let mut pos = 8usize;
    while pos + 12 <= bytes.len() {
        let c_len = u32::from_be_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]])
            as usize;
        let c_type = &bytes[pos + 4..pos + 8];
        let body_start = pos + 8;
        let body_end = body_start.saturating_add(c_len).min(bytes.len());
        if c_type == b"IHDR" && body_end >= body_start + 13 {
            let b = &bytes[body_start..body_end];
            width = u32::from_be_bytes([b[0], b[1], b[2], b[3]]);
            height = u32::from_be_bytes([b[4], b[5], b[6], b[7]]);
            bit_depth = b[8];
            color_type = b[9];
        } else if c_type == b"IDAT" {
            if idat_start.is_none() {
                idat_start = Some(pos as u64);
            }
            idat_end = (body_end.saturating_add(4).min(bytes.len())) as u64;
        } else if (c_type == b"tEXt" || c_type == b"iTXt") && text_notes.len() < 4 {
            let txt: String = bytes[body_start..body_end]
                .iter()
                .map(|&ch| {
                    if ch == 0 {
                        '='
                    } else if ch.is_ascii_graphic() || ch == b' ' {
                        ch as char
                    } else {
                        ' '
                    }
                })
                .collect();
            let clean = txt.trim().to_string();
            if !clean.is_empty() {
                text_notes.push(clean);
            }
        } else if c_type == b"IEND" {
            break;
        }
        pos = body_start.saturating_add(c_len).saturating_add(4);
    }

    if width == 0 || height == 0 {
        return Vec::new();
    }
    let b_start = idat_start.unwrap_or(8);
    let b_end = if idat_end > b_start {
        idat_end
    } else {
        logical_size.max(bytes.len() as u64)
    };
    let aspect = (width as f32) / (height.max(1) as f32);
    let mpix = ((u64::from(width) * u64::from(height)) as f32) / 1_000_000.0;
    let raw_est = (u64::from(width) * u64::from(height) * 3).max(1) as f32;
    let comp_ratio = ((b_end - b_start) as f32) / raw_est;
    let vis = vec![
        comp_ratio.clamp(0.0, 2.0),
        (f32::from(bit_depth)) / 16.0,
        (f32::from(color_type)) / 6.0,
        mpix,
        aspect,
        0.5,
        0.5,
        aspect,
    ];
    let meta_str = if text_notes.is_empty() {
        String::new()
    } else {
        format!(" meta=[{}]", text_notes.join("; "))
    };
    let summary = format!(
        "PNG image {width}x{height} {bit_depth}bit color_type={color_type} {path}{meta_str}"
    );
    vec![RawExtractedSpan {
        format: "png_image",
        modality: MorphicModality::Image,
        modality_label: "image",
        label: format!("png_{width}x{height}"),
        summary_text: summary,
        byte_start: b_start,
        byte_end: b_end,
        t_start_ms: 0,
        t_end_ms: 0,
        media_duration_ms: 0,
        spectral: Vec::new(),
        visual: vis,
        sensor: Vec::new(),
        spatial_xyz: None,
        matter_tags: vec![
            "medium:image".to_string(),
            format!("res:{width}x{height}"),
            format!("png_color:{color_type}"),
        ],
    }]
}

// ── 3. 3D Spatial Assets (`glTF 2.0` Binary `.glb` & Wavefront `.obj`) ──────

fn extract_glb_sparse(
    world_rt: &WorldRuntime,
    world: &str,
    path: &str,
    max_spans: usize,
) -> Result<Vec<RawExtractedSpan>, QueryErrorResponse> {
    // Sparse read first 20 bytes (`12`-byte GLB header + `8`-byte JSON chunk header):
    let Some((hdr, total_len)) = world_rt.read_effective_range(world, path, 0, 20)? else {
        return Ok(Vec::new());
    };
    if hdr.len() < 20 || &hdr[0..4] != b"glTF" {
        return Ok(Vec::new());
    }
    let version = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]);
    let json_chunk_len = u32::from_le_bytes([hdr[12], hdr[13], hdr[14], hdr[15]]) as usize;
    let json_chunk_type = &hdr[16..20];
    if version != 2
        || json_chunk_type != b"JSON"
        || json_chunk_len == 0
        || json_chunk_len > 16 * 1024 * 1024
    {
        return Ok(Vec::new());
    }

    let Some((json_plus_bin_hdr, _)) =
        world_rt.read_effective_range(world, path, 20, json_chunk_len + 8)?
    else {
        return Ok(Vec::new());
    };
    if json_plus_bin_hdr.len() < json_chunk_len {
        return Ok(Vec::new());
    }
    let Ok(gltf_json) = serde_json::from_slice::<JsonValue>(&json_plus_bin_hdr[..json_chunk_len])
    else {
        return Ok(Vec::new());
    };

    let bin_body_file_offset = (20 + json_chunk_len + 8) as u64;
    let empty_arr = Vec::new();
    let accessors = gltf_json
        .get("accessors")
        .and_then(|v| v.as_array())
        .unwrap_or(&empty_arr);
    let buffer_views = gltf_json
        .get("bufferViews")
        .and_then(|v| v.as_array())
        .unwrap_or(&empty_arr);
    let meshes = gltf_json
        .get("meshes")
        .and_then(|v| v.as_array())
        .unwrap_or(&empty_arr);

    let mut out = Vec::new();
    for (mi, mesh) in meshes.iter().enumerate() {
        if out.len() >= max_spans {
            break;
        }
        let mesh_name = mesh
            .get("name")
            .and_then(|v| v.as_str())
            .filter(|s| !s.trim().is_empty())
            .map(String::from)
            .unwrap_or_else(|| format!("mesh_{mi}"));
        let prims = mesh
            .get("primitives")
            .and_then(|v| v.as_array())
            .unwrap_or(&empty_arr);

        for (pi, prim) in prims.iter().enumerate() {
            if out.len() >= max_spans {
                break;
            }
            let pos_acc_idx = prim
                .get("attributes")
                .and_then(|a| a.get("POSITION"))
                .and_then(|v| v.as_u64())
                .map(|u| u as usize);

            let mut centroid = [0.0f32; 3];
            let mut extent = [1.0f32; 3];
            let mut vtx_count = 0u64;
            let mut b_start = 20u64;
            let mut b_end = total_len.max(20);

            if let Some(ai) = pos_acc_idx
                && let Some(acc) = accessors.get(ai)
            {
                vtx_count = acc.get("count").and_then(|v| v.as_u64()).unwrap_or(0);
                if let (Some(mn), Some(mx)) = (
                    acc.get("min").and_then(|v| v.as_array()),
                    acc.get("max").and_then(|v| v.as_array()),
                ) && mn.len() >= 3
                    && mx.len() >= 3
                {
                    for axis in 0..3 {
                        let lo = mn[axis].as_f64().unwrap_or(0.0) as f32;
                        let hi = mx[axis].as_f64().unwrap_or(0.0) as f32;
                        centroid[axis] = 0.5 * (lo + hi);
                        extent[axis] = (hi - lo).abs();
                    }
                }
                if let Some(bvi) = acc.get("bufferView").and_then(|v| v.as_u64())
                    && let Some(bv) = buffer_views.get(bvi as usize)
                {
                    let bv_off = bv.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0);
                    let bv_len = bv.get("byteLength").and_then(|v| v.as_u64()).unwrap_or(0);
                    if bin_body_file_offset + bv_off < total_len && bv_len > 0 {
                        b_start = bin_body_file_offset + bv_off;
                        b_end = (b_start + bv_len).min(total_len);
                    }
                }
            }

            let label = if prims.len() > 1 {
                format!("mesh:{mesh_name}:prim{pi}")
            } else {
                format!("mesh:{mesh_name}")
            };
            let summary = format!(
                "GLB glTF2 3D mesh {mesh_name} in {path} vertices={vtx_count} centroid=({:.2},{:.2},{:.2}) bbox=({:.2},{:.2},{:.2})",
                centroid[0], centroid[1], centroid[2], extent[0], extent[1], extent[2]
            );
            out.push(RawExtractedSpan {
                format: "glb_gltf2",
                modality: MorphicModality::PhysicalSensor,
                modality_label: "spatial_3d",
                label,
                summary_text: summary,
                byte_start: b_start,
                byte_end: b_end,
                t_start_ms: 0,
                t_end_ms: 0,
                media_duration_ms: 0,
                spectral: Vec::new(),
                visual: Vec::new(),
                sensor: vec![extent[0], extent[1], extent[2], (vtx_count as f32).ln_1p()],
                spatial_xyz: Some(centroid),
                matter_tags: vec![
                    "medium:3d_mesh".to_string(),
                    "gltf:2.0".to_string(),
                    format!("mesh:{mesh_name}"),
                ],
            });
        }
    }
    Ok(out)
}

fn extract_obj_mesh_spans(bytes: &[u8], path: &str, max_spans: usize) -> Vec<RawExtractedSpan> {
    let Ok(text) = std::str::from_utf8(bytes) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    let mut cur_name = "default_object".to_string();
    let mut cur_start = 0usize;
    let mut min_xyz = [f32::INFINITY; 3];
    let mut max_xyz = [f32::NEG_INFINITY; 3];
    let mut v_cnt = 0usize;

    let flush_group = |out: &mut Vec<RawExtractedSpan>,
                       name: &str,
                       b_start: usize,
                       b_end: usize,
                       mn: [f32; 3],
                       mx: [f32; 3],
                       vcnt: usize| {
        if vcnt == 0 || out.len() >= max_spans {
            return;
        }
        let cx = 0.5 * (mn[0] + mx[0]);
        let cy = 0.5 * (mn[1] + mx[1]);
        let cz = 0.5 * (mn[2] + mx[2]);
        let dx = (mx[0] - mn[0]).abs();
        let dy = (mx[1] - mn[1]).abs();
        let dz = (mx[2] - mn[2]).abs();
        let summary = format!(
            "OBJ 3D mesh {name} in {path} vertices={vcnt} centroid=({cx:.2},{cy:.2},{cz:.2}) bbox=({dx:.2},{dy:.2},{dz:.2})"
        );
        out.push(RawExtractedSpan {
            format: "obj_mesh",
            modality: MorphicModality::PhysicalSensor,
            modality_label: "spatial_3d",
            label: format!("obj:{name}"),
            summary_text: summary,
            byte_start: b_start as u64,
            byte_end: b_end.max(b_start + 1) as u64,
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: Vec::new(),
            sensor: vec![dx, dy, dz, (vcnt as f32).ln_1p()],
            spatial_xyz: Some([cx, cy, cz]),
            matter_tags: vec!["medium:3d_mesh".to_string(), format!("obj:{name}")],
        });
    };

    let mut offset = 0usize;
    for raw_line in text.split_inclusive('\n') {
        let trimmed = raw_line.trim();
        if let Some(rest) = trimmed
            .strip_prefix("o ")
            .or_else(|| trimmed.strip_prefix("g "))
        {
            flush_group(
                &mut out, &cur_name, cur_start, offset, min_xyz, max_xyz, v_cnt,
            );
            cur_name = rest.trim().to_string();
            cur_start = offset;
            min_xyz = [f32::INFINITY; 3];
            max_xyz = [f32::NEG_INFINITY; 3];
            v_cnt = 0;
        } else if let Some(v_rest) = trimmed.strip_prefix("v ") {
            let mut it = v_rest.split_whitespace();
            if let (Some(xs), Some(ys), Some(zs)) = (it.next(), it.next(), it.next())
                && let (Ok(x), Ok(y), Ok(z)) =
                    (xs.parse::<f32>(), ys.parse::<f32>(), zs.parse::<f32>())
                && x.is_finite()
                && y.is_finite()
                && z.is_finite()
            {
                let pts = [x, y, z];
                for a in 0..3 {
                    if pts[a] < min_xyz[a] {
                        min_xyz[a] = pts[a];
                    }
                    if pts[a] > max_xyz[a] {
                        max_xyz[a] = pts[a];
                    }
                }
                v_cnt += 1;
            }
        }
        offset += raw_line.len();
    }
    flush_group(
        &mut out,
        &cur_name,
        cur_start,
        bytes.len(),
        min_xyz,
        max_xyz,
        v_cnt,
    );
    out
}

// ── 4. `.safetensors` Sparse Model-Weight Tensor Indexer ────────────────────

fn extract_safetensors_sparse(
    world_rt: &WorldRuntime,
    world: &str,
    path: &str,
    max_spans: usize,
) -> Result<Vec<RawExtractedSpan>, QueryErrorResponse> {
    // Sparse O(log N) read of the 8-byte header length:
    let Some((len_buf, total_file_bytes)) = world_rt.read_effective_range(world, path, 0, 8)?
    else {
        return Ok(Vec::new());
    };
    if len_buf.len() < 8 {
        return Ok(Vec::new());
    }
    let mut len_arr = [0u8; 8];
    len_arr.copy_from_slice(&len_buf[..8]);
    let header_len = u64::from_le_bytes(len_arr);
    if header_len == 0 || header_len > 32 * 1024 * 1024 || 8 + header_len > total_file_bytes {
        return Ok(Vec::new());
    }

    let Some((hdr_bytes, _)) =
        world_rt.read_effective_range(world, path, 8, header_len as usize)?
    else {
        return Ok(Vec::new());
    };
    let Ok(hdr_json) = serde_json::from_slice::<serde_json::Map<String, JsonValue>>(&hdr_bytes)
    else {
        return Ok(Vec::new());
    };

    let data_base = 8 + header_len;
    let mut out = Vec::new();

    for (tensor_name, spec) in hdr_json {
        if tensor_name == "__metadata__" {
            continue;
        }
        if out.len() >= max_spans {
            break;
        }
        let Some(obj) = spec.as_object() else {
            continue;
        };
        let dtype = obj
            .get("dtype")
            .and_then(|v| v.as_str())
            .unwrap_or("F32")
            .to_string();
        let shape: Vec<u64> = obj
            .get("shape")
            .and_then(|v| v.as_array())
            .map(|arr| arr.iter().filter_map(|x| x.as_u64()).collect())
            .unwrap_or_default();
        let offsets = obj.get("data_offsets").and_then(|v| v.as_array());
        let (rel_start, rel_end) = match offsets {
            Some(arr) if arr.len() >= 2 => {
                (arr[0].as_u64().unwrap_or(0), arr[1].as_u64().unwrap_or(0))
            }
            _ => continue,
        };
        let abs_start = data_base.saturating_add(rel_start);
        let abs_end = data_base.saturating_add(rel_end).min(total_file_bytes);
        if abs_end <= abs_start {
            continue;
        }

        let numel: u64 = if shape.is_empty() {
            1
        } else {
            shape.iter().copied().fold(1u64, u64::saturating_mul)
        };

        // Optional 128-byte sparse prefix probe for F32 tensors to capture real weight L2 magnitude:
        let mut l2_rms = 0.0f32;
        if dtype == "F32"
            && let Ok(Some((prefix_b, _))) =
                world_rt.read_effective_range(world, path, abs_start, 128)
            && prefix_b.len() >= 4
        {
            let mut acc = 0.0f64;
            let mut cnt = 0usize;
            for ch in prefix_b.chunks_exact(4) {
                let v = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                if v.is_finite() {
                    acc += f64::from(v * v);
                    cnt += 1;
                }
            }
            if cnt > 0 {
                l2_rms = (acc / (cnt as f64)).sqrt() as f32;
            }
        }

        let shape_str = shape
            .iter()
            .map(u64::to_string)
            .collect::<Vec<_>>()
            .join("x");
        let summary = format!(
            "safetensors tensor {tensor_name} dtype={dtype} shape=[{shape_str}] params={numel} bytes={} in {path}",
            abs_end - abs_start
        );
        out.push(RawExtractedSpan {
            format: "safetensors",
            modality: MorphicModality::PhysicalSensor,
            modality_label: "model_tensor",
            label: format!("tensor:{tensor_name}"),
            summary_text: summary,
            byte_start: abs_start,
            byte_end: abs_end,
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: Vec::new(),
            sensor: vec![
                (numel as f32).ln_1p(),
                shape.len() as f32,
                ((abs_end - abs_start) as f32).ln_1p(),
                l2_rms,
            ],
            spatial_xyz: None,
            matter_tags: vec![
                "medium:safetensors".to_string(),
                format!("dtype:{}", dtype.to_ascii_lowercase()),
                format!("shape:{shape_str}"),
            ],
        });
    }

    Ok(out)
}

// ── 5. `.gguf` Sparse Quantized Edge/Local LLM Tensor Indexer ────────────────

fn ggml_dtype_info(ggml_type: u32) -> (&'static str, u64, u64) {
    // Returns `(dtype_name, block_elements, block_bytes)`
    match ggml_type {
        0 => ("F32", 1, 4),
        1 => ("F16", 1, 2),
        2 => ("Q4_0", 32, 18),
        3 => ("Q4_1", 32, 20),
        6 => ("Q5_0", 32, 22),
        7 => ("Q5_1", 32, 24),
        8 => ("Q8_0", 32, 34),
        9 => ("Q8_1", 32, 36),
        10 => ("Q2_K", 256, 84),
        11 => ("Q3_K", 256, 110),
        12 => ("Q4_K", 256, 144),
        13 => ("Q5_K", 256, 176),
        14 => ("Q6_K", 256, 210),
        15 => ("Q8_K", 256, 292),
        24 => ("I8", 1, 1),
        25 => ("I16", 1, 2),
        26 => ("I32", 1, 4),
        27 => ("I64", 1, 8),
        28 => ("F64", 1, 8),
        30 => ("BF16", 1, 2),
        _ => ("QUANT", 1, 2),
    }
}

fn gguf_read_u32(buf: &[u8], cur: &mut usize) -> Option<u32> {
    if *cur + 4 > buf.len() {
        return None;
    }
    let v = u32::from_le_bytes([buf[*cur], buf[*cur + 1], buf[*cur + 2], buf[*cur + 3]]);
    *cur += 4;
    Some(v)
}

fn gguf_read_u64(buf: &[u8], cur: &mut usize) -> Option<u64> {
    if *cur + 8 > buf.len() {
        return None;
    }
    let mut a = [0u8; 8];
    a.copy_from_slice(&buf[*cur..*cur + 8]);
    *cur += 8;
    Some(u64::from_le_bytes(a))
}

fn gguf_read_str(buf: &[u8], cur: &mut usize) -> Option<String> {
    let slen = gguf_read_u64(buf, cur)? as usize;
    if slen > 1_048_576 || *cur + slen > buf.len() {
        return None;
    }
    let s = String::from_utf8_lossy(&buf[*cur..*cur + slen]).into_owned();
    *cur += slen;
    Some(s)
}

fn gguf_skip_val(buf: &[u8], cur: &mut usize, vtype: u32, depth: usize) -> Option<Option<String>> {
    if depth > 4 {
        return None;
    }
    match vtype {
        0 | 1 | 7 => {
            if *cur + 1 > buf.len() {
                return None;
            }
            let b = buf[*cur];
            *cur += 1;
            Some(Some(b.to_string()))
        }
        2 | 3 => {
            if *cur + 2 > buf.len() {
                return None;
            }
            let v = u16::from_le_bytes([buf[*cur], buf[*cur + 1]]);
            *cur += 2;
            Some(Some(v.to_string()))
        }
        4 | 5 | 6 => {
            let v = gguf_read_u32(buf, cur)?;
            Some(Some(v.to_string()))
        }
        8 => gguf_read_str(buf, cur).map(Some),
        9 => {
            let elem_t = gguf_read_u32(buf, cur)?;
            let count = gguf_read_u64(buf, cur)? as usize;
            if count > 4_194_304 {
                return None;
            }
            for _ in 0..count {
                let _ = gguf_skip_val(buf, cur, elem_t, depth + 1)?;
            }
            Some(None)
        }
        10 | 11 | 12 => {
            let v = gguf_read_u64(buf, cur)?;
            Some(Some(v.to_string()))
        }
        _ => None,
    }
}

fn extract_gguf_sparse(
    world_rt: &WorldRuntime,
    world: &str,
    path: &str,
    max_spans: usize,
) -> Result<Vec<RawExtractedSpan>, QueryErrorResponse> {
    // Sparse read of GGUF header + tensor descriptor table (up to 4 MiB without reading tensor weights):
    let Some((hdr, total_file_bytes)) =
        world_rt.read_effective_range(world, path, 0, 4 * 1024 * 1024)?
    else {
        return Ok(Vec::new());
    };
    if hdr.len() < 24 || &hdr[0..4] != b"GGUF" {
        return Ok(Vec::new());
    }
    let mut cur = 4usize;
    let Some(version) = gguf_read_u32(&hdr, &mut cur) else {
        return Ok(Vec::new());
    };
    if !(2..=3).contains(&version) {
        return Ok(Vec::new());
    }
    let Some(tensor_count) = gguf_read_u64(&hdr, &mut cur) else {
        return Ok(Vec::new());
    };
    let Some(kv_count) = gguf_read_u64(&hdr, &mut cur) else {
        return Ok(Vec::new());
    };
    if tensor_count > 262_144 || kv_count > 262_144 {
        return Ok(Vec::new());
    }

    let mut arch = "llm".to_string();
    let mut alignment: u64 = 32;
    for _ in 0..kv_count {
        let Some(kname) = gguf_read_str(&hdr, &mut cur) else {
            return Ok(Vec::new());
        };
        let Some(vtype) = gguf_read_u32(&hdr, &mut cur) else {
            return Ok(Vec::new());
        };
        let Some(val_opt) = gguf_skip_val(&hdr, &mut cur, vtype, 0) else {
            return Ok(Vec::new());
        };
        if kname == "general.architecture"
            && let Some(s) = val_opt
        {
            arch = s;
        } else if kname == "general.alignment"
            && let Some(s) = val_opt
            && let Ok(al) = s.parse::<u64>()
            && al.is_power_of_two()
        {
            alignment = al;
        }
    }

    struct GgufTensorDesc {
        name: String,
        dims: Vec<u64>,
        ggml_type: u32,
        rel_offset: u64,
        est_bytes: u64,
    }
    let mut descs = Vec::with_capacity((tensor_count as usize).min(4096));
    for _ in 0..tensor_count {
        let Some(tname) = gguf_read_str(&hdr, &mut cur) else {
            break;
        };
        let Some(ndims) = gguf_read_u32(&hdr, &mut cur) else {
            break;
        };
        if ndims > 8 {
            break;
        }
        let mut dims = Vec::with_capacity(ndims as usize);
        let mut numel = 1u64;
        let mut ok_d = true;
        for _ in 0..ndims {
            if let Some(d) = gguf_read_u64(&hdr, &mut cur) {
                dims.push(d);
                numel = numel.saturating_mul(d.max(1));
            } else {
                ok_d = false;
                break;
            }
        }
        if !ok_d {
            break;
        }
        let Some(gtype) = gguf_read_u32(&hdr, &mut cur) else {
            break;
        };
        let Some(rel_off) = gguf_read_u64(&hdr, &mut cur) else {
            break;
        };
        let (_, blk_elems, blk_bytes) = ggml_dtype_info(gtype);
        let est_bytes = numel
            .div_ceil(blk_elems.max(1))
            .saturating_mul(blk_bytes)
            .max(1);
        descs.push(GgufTensorDesc {
            name: tname,
            dims,
            ggml_type: gtype,
            rel_offset: rel_off,
            est_bytes,
        });
    }

    let rem = (cur as u64) % alignment;
    let data_base = if rem == 0 {
        cur as u64
    } else {
        (cur as u64).saturating_add(alignment - rem)
    };

    let mut out = Vec::new();
    for td in descs.into_iter().take(max_spans) {
        let (dtype_name, _, _) = ggml_dtype_info(td.ggml_type);
        let abs_start = data_base.saturating_add(td.rel_offset);
        if abs_start >= total_file_bytes {
            continue;
        }
        let abs_end = abs_start.saturating_add(td.est_bytes).min(total_file_bytes);
        if abs_end <= abs_start {
            continue;
        }
        let numel: u64 = td.dims.iter().copied().fold(1u64, u64::saturating_mul);
        let shape_str = td
            .dims
            .iter()
            .map(u64::to_string)
            .collect::<Vec<_>>()
            .join("x");
        let summary = format!(
            "gguf v{version} arch={arch} tensor {} dtype={dtype_name} shape=[{shape_str}] params={numel} bytes={} in {path}",
            td.name,
            abs_end - abs_start
        );
        out.push(RawExtractedSpan {
            format: "gguf",
            modality: MorphicModality::PhysicalSensor,
            modality_label: "model_tensor",
            label: format!("gguf:{}", td.name),
            summary_text: summary,
            byte_start: abs_start,
            byte_end: abs_end,
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: Vec::new(),
            sensor: vec![
                (numel as f32).ln_1p(),
                td.dims.len() as f32,
                ((abs_end - abs_start) as f32).ln_1p(),
                td.ggml_type as f32,
            ],
            spatial_xyz: None,
            matter_tags: vec![
                "medium:gguf".to_string(),
                format!("arch:{arch}"),
                format!("dtype:{}", dtype_name.to_ascii_lowercase()),
            ],
        });
    }
    Ok(out)
}

// ── 6. `.stl` Binary & ASCII CAD / Robotics / 3D-Printing Mesh Indexer ──────

fn extract_stl_cad_spans(bytes: &[u8], logical_size: u64, path: &str) -> Vec<RawExtractedSpan> {
    if bytes.len() < 16 {
        return Vec::new();
    }
    // Check binary STL first: 80-byte header + u32 triangle count + 50 bytes * tri_count
    if bytes.len() >= 84 {
        let tri_count = u32::from_le_bytes([bytes[80], bytes[81], bytes[82], bytes[83]]) as u64;
        let expected_sz = 84u64.saturating_add(tri_count.saturating_mul(50));
        if tri_count > 0 && (expected_sz == logical_size || expected_sz == bytes.len() as u64) {
            let mut min_xyz = [f32::INFINITY; 3];
            let mut max_xyz = [f32::NEG_INFINITY; 3];
            let mut area_sum = 0.0f64;
            let mut off = 84usize;
            let mut parsed_tris = 0u64;
            while off + 50 <= bytes.len() && parsed_tris < tri_count {
                let read_f32 = |o: usize| -> f32 {
                    f32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]])
                };
                let v0 = [read_f32(off + 12), read_f32(off + 16), read_f32(off + 20)];
                let v1 = [read_f32(off + 24), read_f32(off + 28), read_f32(off + 32)];
                let v2 = [read_f32(off + 36), read_f32(off + 40), read_f32(off + 44)];
                for v in [v0, v1, v2] {
                    for a in 0..3 {
                        if v[a].is_finite() {
                            min_xyz[a] = min_xyz[a].min(v[a]);
                            max_xyz[a] = max_xyz[a].max(v[a]);
                        }
                    }
                }
                let e1 = [
                    f64::from(v1[0] - v0[0]),
                    f64::from(v1[1] - v0[1]),
                    f64::from(v1[2] - v0[2]),
                ];
                let e2 = [
                    f64::from(v2[0] - v0[0]),
                    f64::from(v2[1] - v0[1]),
                    f64::from(v2[2] - v0[2]),
                ];
                let cx = e1[1] * e2[2] - e1[2] * e2[1];
                let cy = e1[2] * e2[0] - e1[0] * e2[2];
                let cz = e1[0] * e2[1] - e1[1] * e2[0];
                let tri_area = 0.5 * (cx * cx + cy * cy + cz * cz).sqrt();
                if tri_area.is_finite() {
                    area_sum += tri_area;
                }
                off += 50;
                parsed_tris += 1;
            }
            if min_xyz[0].is_finite() {
                let centroid = [
                    0.5 * (min_xyz[0] + max_xyz[0]),
                    0.5 * (min_xyz[1] + max_xyz[1]),
                    0.5 * (min_xyz[2] + max_xyz[2]),
                ];
                let extents = [
                    (max_xyz[0] - min_xyz[0]).max(0.0),
                    (max_xyz[1] - min_xyz[1]).max(0.0),
                    (max_xyz[2] - min_xyz[2]).max(0.0),
                ];
                let summary = format!(
                    "STL binary CAD mesh tris={tri_count} area={area_sum:.3} centroid=[{:.3},{:.3},{:.3}] extents=[{:.3},{:.3},{:.3}] in {path}",
                    centroid[0], centroid[1], centroid[2], extents[0], extents[1], extents[2]
                );
                return vec![RawExtractedSpan {
                    format: "stl_cad",
                    modality: MorphicModality::PhysicalSensor,
                    modality_label: "spatial_3d",
                    label: "stl:solid_0".to_string(),
                    summary_text: summary,
                    byte_start: 84,
                    byte_end: expected_sz.min(logical_size.max(bytes.len() as u64)),
                    t_start_ms: 0,
                    t_end_ms: 0,
                    media_duration_ms: 0,
                    spectral: Vec::new(),
                    visual: vec![extents[0], extents[1], extents[2], area_sum as f32],
                    sensor: vec![(tri_count as f32).ln_1p(), area_sum as f32],
                    spatial_xyz: Some(centroid),
                    matter_tags: vec!["medium:stl_cad".to_string(), format!("tris:{tri_count}")],
                }];
            }
        }
    }

    // ASCII STL (`solid <name> ... vertex x y z ... endsolid`)
    let text = String::from_utf8_lossy(bytes);
    if !text.trim_start().starts_with("solid") {
        return Vec::new();
    }
    let mut min_xyz = [f32::INFINITY; 3];
    let mut max_xyz = [f32::NEG_INFINITY; 3];
    let mut v_cnt = 0u64;
    for line in text.lines() {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix("vertex ") {
            let mut it = rest.split_whitespace();
            if let (Some(xs), Some(ys), Some(zs)) = (it.next(), it.next(), it.next())
                && let (Ok(x), Ok(y), Ok(z)) =
                    (xs.parse::<f32>(), ys.parse::<f32>(), zs.parse::<f32>())
                && x.is_finite()
                && y.is_finite()
                && z.is_finite()
            {
                min_xyz[0] = min_xyz[0].min(x);
                min_xyz[1] = min_xyz[1].min(y);
                min_xyz[2] = min_xyz[2].min(z);
                max_xyz[0] = max_xyz[0].max(x);
                max_xyz[1] = max_xyz[1].max(y);
                max_xyz[2] = max_xyz[2].max(z);
                v_cnt += 1;
            }
        }
    }
    if v_cnt == 0 || !min_xyz[0].is_finite() {
        return Vec::new();
    }
    let tris = v_cnt / 3;
    let centroid = [
        0.5 * (min_xyz[0] + max_xyz[0]),
        0.5 * (min_xyz[1] + max_xyz[1]),
        0.5 * (min_xyz[2] + max_xyz[2]),
    ];
    vec![RawExtractedSpan {
        format: "stl_cad",
        modality: MorphicModality::PhysicalSensor,
        modality_label: "spatial_3d",
        label: "stl:ascii_solid".to_string(),
        summary_text: format!(
            "STL ASCII CAD mesh tris={tris} centroid=[{:.3},{:.3},{:.3}] in {path}",
            centroid[0], centroid[1], centroid[2]
        ),
        byte_start: 0,
        byte_end: bytes.len() as u64,
        t_start_ms: 0,
        t_end_ms: 0,
        media_duration_ms: 0,
        spectral: Vec::new(),
        visual: vec![
            (max_xyz[0] - min_xyz[0]).max(0.0),
            (max_xyz[1] - min_xyz[1]).max(0.0),
            (max_xyz[2] - min_xyz[2]).max(0.0),
        ],
        sensor: vec![(tris as f32).ln_1p()],
        spatial_xyz: Some(centroid),
        matter_tags: vec!["medium:stl_cad".to_string(), format!("tris:{tris}")],
    }]
}

// ── 7. `.step` / `.stp` ISO-10303-21 Mechanical CAD / BIM Assembly Indexer ──

fn extract_step_iso10303_spans(
    bytes: &[u8],
    path: &str,
    max_spans: usize,
) -> Vec<RawExtractedSpan> {
    let text = String::from_utf8_lossy(bytes);
    if !text.contains("ISO-10303-21") {
        return Vec::new();
    }
    let mut schema = "AP242".to_string();
    if text.contains("AUTOMOTIVE_DESIGN") || text.contains("AP214") {
        schema = "AP214".to_string();
    } else if text.contains("CONFIG_CONTROL_DESIGN") || text.contains("AP203") {
        schema = "AP203".to_string();
    } else if text.contains("IFC") {
        schema = "IFC_BIM".to_string();
    }

    let mut min_xyz = [f32::INFINITY; 3];
    let mut max_xyz = [f32::NEG_INFINITY; 3];
    let mut pt_cnt = 0usize;
    let mut out = Vec::new();
    let mut offset = 0usize;

    for raw_line in text.split_inclusive('\n') {
        let line_len = raw_line.len();
        let trimmed = raw_line.trim();
        if trimmed.starts_with('#')
            && let Some(eq_pos) = trimmed.find('=')
        {
            let eid = trimmed[..eq_pos].trim();
            let rhs = trimmed[eq_pos + 1..].trim();
            if let Some(paren_pos) = rhs.find('(') {
                let etype = rhs[..paren_pos].trim().to_ascii_uppercase();
                if etype == "CARTESIAN_POINT"
                    && let Some(inner_lp) = rhs[paren_pos + 1..].find('(')
                    && let Some(inner_rp) = rhs[paren_pos + 1 + inner_lp + 1..].find(')')
                {
                    let coords_str =
                        &rhs[paren_pos + 1 + inner_lp + 1..paren_pos + 1 + inner_lp + 1 + inner_rp];
                    let nums: Vec<f32> = coords_str
                        .split(',')
                        .filter_map(|s| s.trim().parse::<f32>().ok())
                        .collect();
                    if nums.len() >= 3
                        && nums[0].is_finite()
                        && nums[1].is_finite()
                        && nums[2].is_finite()
                    {
                        for a in 0..3 {
                            min_xyz[a] = min_xyz[a].min(nums[a]);
                            max_xyz[a] = max_xyz[a].max(nums[a]);
                        }
                        pt_cnt += 1;
                    }
                } else if matches!(
                    etype.as_str(),
                    "PRODUCT"
                        | "MANIFOLD_SOLID_BREP"
                        | "BREP_WITH_VOIDS"
                        | "ADVANCED_FACE"
                        | "NEXT_ASSEMBLY_USAGE_OCCURRENCE"
                ) && out.len() < max_spans
                {
                    let centroid = if pt_cnt > 0 && min_xyz[0].is_finite() {
                        Some([
                            0.5 * (min_xyz[0] + max_xyz[0]),
                            0.5 * (min_xyz[1] + max_xyz[1]),
                            0.5 * (min_xyz[2] + max_xyz[2]),
                        ])
                    } else {
                        None
                    };
                    out.push(RawExtractedSpan {
                        format: "step_iso10303",
                        modality: MorphicModality::PhysicalSensor,
                        modality_label: "cad_brep",
                        label: format!("step:{eid}:{etype}"),
                        summary_text: format!(
                            "ISO-10303-21 STEP ({schema}) {etype} {eid}: {} in {path}",
                            trimmed.chars().take(120).collect::<String>()
                        ),
                        byte_start: offset as u64,
                        byte_end: (offset + line_len) as u64,
                        t_start_ms: 0,
                        t_end_ms: 0,
                        media_duration_ms: 0,
                        spectral: Vec::new(),
                        visual: Vec::new(),
                        sensor: vec![pt_cnt as f32, line_len as f32],
                        spatial_xyz: centroid,
                        matter_tags: vec![
                            "medium:step_iso10303".to_string(),
                            format!("schema:{schema}"),
                            format!("entity:{}", etype.to_ascii_lowercase()),
                        ],
                    });
                }
            }
        }
        offset += line_len;
    }

    if out.is_empty() {
        let centroid = if pt_cnt > 0 && min_xyz[0].is_finite() {
            Some([
                0.5 * (min_xyz[0] + max_xyz[0]),
                0.5 * (min_xyz[1] + max_xyz[1]),
                0.5 * (min_xyz[2] + max_xyz[2]),
            ])
        } else {
            None
        };
        out.push(RawExtractedSpan {
            format: "step_iso10303",
            modality: MorphicModality::PhysicalSensor,
            modality_label: "cad_brep",
            label: "step:assembly".to_string(),
            summary_text: format!(
                "ISO-10303-21 STEP ({schema}) CAD model points={pt_cnt} in {path}"
            ),
            byte_start: 0,
            byte_end: bytes.len() as u64,
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: Vec::new(),
            sensor: vec![pt_cnt as f32],
            spatial_xyz: centroid,
            matter_tags: vec![
                "medium:step_iso10303".to_string(),
                format!("schema:{schema}"),
            ],
        });
    }
    out
}

// ── 8. `.mp4` / `.m4a` / `.mov` Sparse ISOBMFF Video/Audio Box Indexer ──────

fn parse_moov_duration_and_tracks(moov: &[u8]) -> (u64, Vec<String>) {
    let mut duration_ms = 0u64;
    let mut tracks = Vec::new();
    let mut pos = 0usize;
    while pos + 8 <= moov.len() {
        let sz32 =
            u32::from_be_bytes([moov[pos], moov[pos + 1], moov[pos + 2], moov[pos + 3]]) as usize;
        let btype = &moov[pos + 4..pos + 8];
        let bsz = if sz32 == 0 {
            moov.len() - pos
        } else {
            sz32.min(moov.len() - pos)
        };
        if bsz < 8 {
            break;
        }
        let body = &moov[pos + 8..pos + bsz];
        if btype == b"mvhd" && body.len() >= 20 {
            let ver = body[0];
            if ver == 0 && body.len() >= 20 {
                let ts = u32::from_be_bytes([body[12], body[13], body[14], body[15]]) as u64;
                let dur = u32::from_be_bytes([body[16], body[17], body[18], body[19]]) as u64;
                if ts > 0 {
                    duration_ms = dur.saturating_mul(1_000) / ts;
                }
            } else if ver == 1 && body.len() >= 32 {
                let ts = u32::from_be_bytes([body[20], body[21], body[22], body[23]]) as u64;
                let mut d8 = [0u8; 8];
                d8.copy_from_slice(&body[24..32]);
                let dur = u64::from_be_bytes(d8);
                if ts > 0 {
                    duration_ms = dur.saturating_mul(1_000) / ts;
                }
            }
        } else if btype == b"trak" {
            if body.windows(4).any(|w| w == b"vide") {
                tracks.push("video".to_string());
            } else if body.windows(4).any(|w| w == b"soun") {
                tracks.push("audio".to_string());
            } else {
                tracks.push("meta".to_string());
            }
        }
        pos += bsz;
    }
    (duration_ms, tracks)
}

fn extract_mp4_isobmff_sparse(
    world_rt: &WorldRuntime,
    world: &str,
    path: &str,
    max_spans: usize,
) -> Result<Vec<RawExtractedSpan>, QueryErrorResponse> {
    let Some((head16, total_bytes)) = world_rt.read_effective_range(world, path, 0, 16)? else {
        return Ok(Vec::new());
    };
    if head16.len() < 8 {
        return Ok(Vec::new());
    }
    let mut pos = 0u64;
    let mut brand = "isom".to_string();
    let mut duration_ms = 0u64;
    let mut tracks: Vec<String> = Vec::new();
    let mut boxes: Vec<(String, u64, u64)> = Vec::new();

    while pos + 8 <= total_bytes && boxes.len() < 64 {
        let Some((bhdr, _)) = world_rt.read_effective_range(world, path, pos, 16)? else {
            break;
        };
        if bhdr.len() < 8 {
            break;
        }
        let sz32 = u32::from_be_bytes([bhdr[0], bhdr[1], bhdr[2], bhdr[3]]) as u64;
        let fourcc = String::from_utf8_lossy(&bhdr[4..8]).to_string();
        let (box_size, hdr_len) = if sz32 == 1 {
            if bhdr.len() < 16 {
                break;
            }
            let mut l8 = [0u8; 8];
            l8.copy_from_slice(&bhdr[8..16]);
            (u64::from_be_bytes(l8), 16u64)
        } else if sz32 == 0 {
            (total_bytes - pos, 8u64)
        } else {
            (sz32, 8u64)
        };
        if box_size < hdr_len {
            break;
        }
        let box_end = pos.saturating_add(box_size).min(total_bytes);
        if fourcc == "ftyp"
            && box_end > pos + hdr_len
            && let Ok(Some((fb, _))) = world_rt.read_effective_range(world, path, pos + hdr_len, 4)
            && fb.len() == 4
        {
            brand = String::from_utf8_lossy(&fb).trim().to_string();
        } else if fourcc == "moov" {
            let moov_body_len = box_end.saturating_sub(pos + hdr_len).min(4 * 1024 * 1024) as usize;
            if moov_body_len > 0
                && let Ok(Some((mb, _))) =
                    world_rt.read_effective_range(world, path, pos + hdr_len, moov_body_len)
            {
                let (d_ms, trks) = parse_moov_duration_and_tracks(&mb);
                duration_ms = d_ms;
                tracks = trks;
            }
        }
        if matches!(fourcc.as_str(), "ftyp" | "moov" | "mdat" | "moof") {
            boxes.push((fourcc, pos, box_end));
        }
        pos = box_end;
    }

    if boxes.is_empty() || !boxes.iter().any(|(t, _, _)| t == "ftyp" || t == "moov") {
        return Ok(Vec::new());
    }

    let track_desc = if tracks.is_empty() {
        "av".to_string()
    } else {
        tracks.join("+")
    };
    let mut out = Vec::new();
    for (btype, bstart, bend) in boxes.into_iter().take(max_spans) {
        if btype == "ftyp" {
            continue;
        }
        let (t0, t1) = if btype == "mdat" || btype == "moov" {
            (0, duration_ms)
        } else {
            (0, 0)
        };
        out.push(RawExtractedSpan {
            format: "mp4_isobmff",
            modality: MorphicModality::Video,
            modality_label: "video_container",
            label: format!("mp4:{btype}"),
            summary_text: format!(
                "ISOBMFF/MP4 brand={brand} box={btype} tracks={track_desc} duration_ms={duration_ms} bytes={} in {path}",
                bend.saturating_sub(bstart)
            ),
            byte_start: bstart,
            byte_end: bend,
            t_start_ms: t0,
            t_end_ms: t1,
            media_duration_ms: duration_ms,
            spectral: Vec::new(),
            visual: vec![
                duration_ms as f32 / 1000.0,
                tracks.len() as f32,
                ((bend.saturating_sub(bstart)) as f32).ln_1p(),
            ],
            sensor: Vec::new(),
            spatial_xyz: None,
            matter_tags: vec![
                "medium:mp4_isobmff".to_string(),
                format!("brand:{brand}"),
                format!("tracks:{track_desc}"),
            ],
        });
    }
    Ok(out)
}

// ── 9. `.pdf` Scientific Literature & Engineering Spec Object Span Indexer ───

fn extract_pdf_document_spans(
    bytes: &[u8],
    logical_size: u64,
    path: &str,
    max_spans: usize,
) -> Vec<RawExtractedSpan> {
    if bytes.len() < 8 || !bytes.starts_with(b"%PDF-") {
        return Vec::new();
    }
    let pdf_ver = String::from_utf8_lossy(&bytes[5..bytes.len().min(8)])
        .trim()
        .to_string();
    let text = String::from_utf8_lossy(bytes);
    let mut page_num = 0usize;
    let mut out = Vec::new();

    let mut search_from = 0usize;
    while let Some(rel_obj) = text[search_from..].find(" obj") {
        let obj_kw_pos = search_from + rel_obj;
        // Walk back over generation + object number (`N G obj`)
        let line_start = text[..obj_kw_pos].rfind(['\n', '\r']).map_or(0, |p| p + 1);
        let next_from = obj_kw_pos + 4;
        let obj_end = text[next_from..]
            .find("endobj")
            .map_or(text.len(), |e| next_from + e + 6);
        let body = &text[line_start..obj_end];
        let is_page = (body.contains("/Type /Page") || body.contains("/Type/Page"))
            && !body.contains("/Type /Pages")
            && !body.contains("/Type/Pages");
        if is_page && out.len() < max_spans {
            page_num += 1;
            out.push(RawExtractedSpan {
                format: "pdf",
                modality: MorphicModality::Written,
                modality_label: "document_page",
                label: format!("pdf:page_{page_num}"),
                summary_text: format!(
                    "PDF {pdf_ver} page {page_num} object bytes={} in {path}",
                    obj_end.saturating_sub(line_start)
                ),
                byte_start: line_start as u64,
                byte_end: obj_end as u64,
                t_start_ms: 0,
                t_end_ms: 0,
                media_duration_ms: 0,
                spectral: Vec::new(),
                visual: vec![page_num as f32, (obj_end.saturating_sub(line_start)) as f32],
                sensor: Vec::new(),
                spatial_xyz: None,
                matter_tags: vec![
                    "medium:pdf".to_string(),
                    format!("pdf_version:{pdf_ver}"),
                    format!("page:{page_num}"),
                ],
            });
        }
        search_from = obj_end.max(next_from);
    }

    if out.is_empty() {
        out.push(RawExtractedSpan {
            format: "pdf",
            modality: MorphicModality::Written,
            modality_label: "document_page",
            label: "pdf:document".to_string(),
            summary_text: format!("PDF {pdf_ver} document bytes={logical_size} in {path}"),
            byte_start: 0,
            byte_end: logical_size.max(bytes.len() as u64),
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: vec![logical_size as f32],
            sensor: Vec::new(),
            spatial_xyz: None,
            matter_tags: vec!["medium:pdf".to_string(), format!("pdf_version:{pdf_ver}")],
        });
    }
    out
}

// ── 10. `.sqlite` / `.sqlite3` / `.db` Zero-ETL Binary B-Tree Header Indexer ─

fn sqlite_read_varint(buf: &[u8], start: usize) -> Option<(u64, usize)> {
    let mut v = 0u64;
    for i in 0..9 {
        let b = *buf.get(start + i)?;
        if i == 8 {
            v = (v << 8) | u64::from(b);
            return Some((v, 9));
        }
        v = (v << 7) | u64::from(b & 0x7F);
        if (b & 0x80) == 0 {
            return Some((v, i + 1));
        }
    }
    None
}

fn sqlite_serial_len(serial: u64) -> usize {
    match serial {
        0 | 8 | 9 => 0,
        1 => 1,
        2 => 2,
        3 => 3,
        4 => 4,
        5 => 6,
        6 | 7 => 8,
        n if n >= 12 && n % 2 == 0 => ((n - 12) / 2) as usize,
        n if n >= 13 && n % 2 == 1 => ((n - 13) / 2) as usize,
        _ => 0,
    }
}

fn sqlite_read_int_be(buf: &[u8]) -> u64 {
    let mut v = 0u64;
    for &b in buf {
        v = (v << 8) | u64::from(b);
    }
    v
}

fn extract_sqlite3_header_spans(
    world_rt: &WorldRuntime,
    world: &str,
    path: &str,
    max_spans: usize,
) -> Result<Vec<RawExtractedSpan>, QueryErrorResponse> {
    let Some((page1, total_bytes)) = world_rt.read_effective_range(world, path, 0, 65_536)? else {
        return Ok(Vec::new());
    };
    if page1.len() < 108 || !page1.starts_with(b"SQLite format 3\0") {
        return Ok(Vec::new());
    }
    let raw_ps = u16::from_be_bytes([page1[16], page1[17]]);
    let page_size: u64 = if raw_ps == 1 {
        65_536
    } else {
        u64::from(raw_ps)
    };
    if !page_size.is_power_of_two() || !(512..=65_536).contains(&page_size) {
        return Ok(Vec::new());
    }
    let write_ver = page1[18];
    let journal_mode = if write_ver == 2 { "wal" } else { "rollback" };
    let db_pages = u32::from_be_bytes([page1[28], page1[29], page1[30], page1[31]]) as u64;
    let enc_code = u32::from_be_bytes([page1[56], page1[57], page1[58], page1[59]]);
    let encoding = match enc_code {
        2 => "utf16le",
        3 => "utf16be",
        _ => "utf8",
    };

    let mut out = Vec::new();
    let p1_slice = &page1[..(page_size as usize).min(page1.len())];
    // Leaf table B-tree page 1 (`sqlite_schema`) starts at offset 100 with `0x0D`
    if p1_slice.len() >= 108 && p1_slice[100] == 0x0D {
        let cell_count = u16::from_be_bytes([p1_slice[103], p1_slice[104]]) as usize;
        let ptr_base = 108usize;
        for ci in 0..cell_count.min(max_spans) {
            if ptr_base + (ci + 1) * 2 > p1_slice.len() {
                break;
            }
            let cell_off =
                u16::from_be_bytes([p1_slice[ptr_base + ci * 2], p1_slice[ptr_base + ci * 2 + 1]])
                    as usize;
            if cell_off >= p1_slice.len() {
                continue;
            }
            let Some((_payload_sz, n1)) = sqlite_read_varint(p1_slice, cell_off) else {
                continue;
            };
            let Some((_rowid, n2)) = sqlite_read_varint(p1_slice, cell_off + n1) else {
                continue;
            };
            let rec_start = cell_off + n1 + n2;
            let Some((hdr_sz, nh)) = sqlite_read_varint(p1_slice, rec_start) else {
                continue;
            };
            let hdr_end = rec_start.saturating_add(hdr_sz as usize);
            if hdr_end > p1_slice.len() || nh > hdr_sz as usize {
                continue;
            }
            let mut hcur = rec_start + nh;
            let mut serials = Vec::with_capacity(5);
            while hcur < hdr_end && serials.len() < 5 {
                let Some((st, ns)) = sqlite_read_varint(p1_slice, hcur) else {
                    break;
                };
                serials.push(st);
                hcur += ns;
            }
            if serials.len() < 4 {
                continue;
            }
            let mut bcur = hdr_end;
            let l0 = sqlite_serial_len(serials[0]);
            let l1 = sqlite_serial_len(serials[1]);
            let l2 = sqlite_serial_len(serials[2]);
            let l3 = sqlite_serial_len(serials[3]);
            if bcur + l0 + l1 + l2 + l3 > p1_slice.len() {
                continue;
            }
            let obj_type = String::from_utf8_lossy(&p1_slice[bcur..bcur + l0]).to_string();
            bcur += l0;
            let obj_name = String::from_utf8_lossy(&p1_slice[bcur..bcur + l1]).to_string();
            bcur += l1;
            let tbl_name = String::from_utf8_lossy(&p1_slice[bcur..bcur + l2]).to_string();
            bcur += l2;
            let rootpage = if serials[3] == 8 {
                0
            } else if serials[3] == 9 {
                1
            } else {
                sqlite_read_int_be(&p1_slice[bcur..bcur + l3])
            };
            let (b_start, b_end) = if rootpage >= 1 {
                let ps = (rootpage - 1).saturating_mul(page_size);
                let pe = ps.saturating_add(page_size).min(total_bytes.max(page_size));
                if pe > ps {
                    (ps, pe)
                } else {
                    (0, page_size.min(total_bytes))
                }
            } else {
                (0, page_size.min(total_bytes))
            };
            out.push(RawExtractedSpan {
                format: "sqlite3",
                modality: MorphicModality::PhysicalSensor,
                modality_label: "embedded_btree",
                label: format!("sqlite:{obj_type}:{obj_name}"),
                summary_text: format!(
                    "SQLite3 ({journal_mode}, {encoding}, page_size={page_size}, pages={db_pages}) {obj_type} {obj_name} on table {tbl_name} rootpage={rootpage} in {path}"
                ),
                byte_start: b_start,
                byte_end: b_end,
                t_start_ms: 0,
                t_end_ms: 0,
                media_duration_ms: 0,
                spectral: Vec::new(),
                visual: Vec::new(),
                sensor: vec![
                    page_size as f32,
                    db_pages as f32,
                    rootpage as f32,
                    f32::from(write_ver),
                ],
                spatial_xyz: None,
                matter_tags: vec![
                    "medium:sqlite3".to_string(),
                    format!("journal:{journal_mode}"),
                    format!("schema_obj:{obj_type}"),
                ],
            });
        }
    }

    if out.is_empty() {
        out.push(RawExtractedSpan {
            format: "sqlite3",
            modality: MorphicModality::PhysicalSensor,
            modality_label: "embedded_btree",
            label: "sqlite:header".to_string(),
            summary_text: format!(
                "SQLite3 ({journal_mode}, {encoding}, page_size={page_size}, pages={db_pages}) database header in {path}"
            ),
            byte_start: 0,
            byte_end: page_size.min(total_bytes.max(100)),
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: Vec::new(),
            sensor: vec![page_size as f32, db_pages as f32],
            spatial_xyz: None,
            matter_tags: vec![
                "medium:sqlite3".to_string(),
                format!("journal:{journal_mode}"),
            ],
        });
    }
    Ok(out)
}
