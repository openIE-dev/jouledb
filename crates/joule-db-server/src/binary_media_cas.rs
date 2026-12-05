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
        ".flac",
        ".ppm",
        ".bmp",
        ".png",
        ".jpg",
        ".jpeg",
        ".tif",
        ".tiff",
        ".glb",
        ".obj",
        ".safetensors",
        ".gguf",
        ".npy",
        ".fits",
        ".fit",
        ".fts",
        ".nii",
        ".dcm",
        ".dicom",
        ".gds",
        ".gds2",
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
        ".parquet",
        ".arrow",
        ".feather",
        ".ipc",
        ".wasm",
        ".elf",
        ".so",
        ".macho",
        ".dylib",
        ".bundle",
        ".exe",
        ".dll",
        ".sys",
        ".h5",
        ".hdf5",
        ".nc4",
        ".nc",
        ".cdf",
        ".pcap",
        ".pcapng",
        ".exr",
        ".avro",
        ".mid",
        ".midi",
        ".zip",
        ".whl",
        ".jar",
        ".apk",
        ".mcpb",
        ".usdz",
        ".epub",
        ".docx",
        ".tar",
        ".mcap",
        ".las",
        ".ply",
        ".ktx2",
        ".usdc",
        ".bam",
        ".bcf",
        ".vcd",
        ".onnx",
        ".fbx",
        ".blend",
        ".orc",
        ".zst",
        ".zstd",
        ".ogg",
        ".opus",
        ".oga",
        ".webp",
        ".class",
        ".dex",
        ".psd",
        ".psb",
        ".ttf",
        ".otf",
        ".woff2",
        ".mp3",
        ".7z",
        ".xz",
        ".qcow2",
        ".dwg",
        ".bson",
        ".deb",
        ".rpm",
        ".mkv",
        ".webm",
        ".avif",
        ".heic",
        ".heif",
        ".icc",
        ".icm",
        ".vmdk",
        ".vhdx",
        ".sqfs",
        ".squashfs",
        ".snap",
        ".sst",
        ".ldb",
        ".blosc",
        ".b2nd",
        ".cbor",
        ".msgpack",
        ".mpk",
        ".gz",
        ".tgz",
        ".bz2",
        ".lz4",
        ".jxl",
        ".djvu",
        ".djv",
        ".abc",
        ".drc",
        ".aiff",
        ".aif",
        ".avi",
        ".mdb",
        ".bolt",
        ".bbolt",
        ".tflite",
        ".shp",
        ".fgb",
        ".vortex",
        ".lance",
        ".duckdb",
        ".mlmodel",
        ".dpx",
        ".cin",
        ".3mf",
        ".ifc",
        ".capnp",
        ".fb",
        ".binfb",
        ".uf2",
        ".hex",
        ".srec",
        ".rrd",
        ".wsp",
        ".pb",
        ".desc",
        ".fds",
        ".pt",
        ".pth",
        ".ckpt",
        ".npz",
        ".vdb",
        ".bphys",
        ".dng",
        ".cr3",
        ".arw",
        ".nef",
        ".gbr",
        ".gtl",
        ".def",
        ".lef",
        ".btf",
        ".bpf",
        ".rdb",
        ".aof",
        ".grib2",
        ".grb2",
        ".qpy",
        ".stim",
        ".mzml",
        ".imzml",
        ".mgf",
        ".sdf",
        ".mol",
        ".pdb",
        ".mmcif",
        ".s2p",
        ".s4p",
        ".rawspice",
        ".x_b",
        ".x_t",
        ".igs",
        ".iges",
        ".blf",
        ".mf4",
        ".sgy",
        ".segy",
        ".mseed",
        ".pprof",
        ".jfr",
        ".evtx",
        ".journal",
    ]
    .iter()
    .any(|ext| low.ends_with(ext))
}

/// Returns the machine-readable catalog of all `100` zero-tag binary formats indexed by `BinaryMediaCAS`.
pub fn list_supported_binary_formats() -> JsonValue {
    let formats = serde_json::json!([
        { "format": "wav_pcm", "extensions": [".wav"], "domain": "audio_pcm", "magic": "RIFF....WAVE" },
        { "format": "flac", "extensions": [".flac"], "domain": "audio_lossless", "magic": "fLaC" },
        { "format": "ogg_opus_vorbis", "extensions": [".ogg", ".opus", ".oga"], "domain": "audio_opus_vorbis_bitstream", "magic": "OggS (OpusHead | \\x01vorbis)" },
        { "format": "mp3_id3v2", "extensions": [".mp3"], "domain": "audio_mpeg_layer3_id3v2", "magic": "ID3v2 | 0xfffb/0xfff3 MPEG-1/2 L3" },
        { "format": "midi_smf", "extensions": [".mid", ".midi"], "domain": "audio_symbolic_daw", "magic": "MThd....MTrk" },
        { "format": "ppm", "extensions": [".ppm"], "domain": "image_raw", "magic": "P6" },
        { "format": "bmp", "extensions": [".bmp"], "domain": "image_raster", "magic": "BM" },
        { "format": "png", "extensions": [".png"], "domain": "image_lossless", "magic": "\\x89PNG\\r\\n\\x1a\\n" },
        { "format": "webp_riff", "extensions": [".webp"], "domain": "image_web_lossy_lossless_anim", "magic": "RIFF....WEBP (VP8 /VP8L/VP8X)" },
        { "format": "psd_photoshop", "extensions": [".psd", ".psb"], "domain": "creative_layered_compositing_adobe", "magic": "8BPS (v1 PSD / v2 PSB)" },
        { "format": "opentype_woff2", "extensions": [".ttf", ".otf", ".woff2"], "domain": "typography_sfnt_woff2_fonts", "magic": "0x00010000 | OTTO | wOF2" },
        { "format": "jpeg_exif", "extensions": [".jpg", ".jpeg"], "domain": "image_photographic_exif", "magic": "\\xff\\xd8\\xff" },
        { "format": "tiff_geotiff", "extensions": [".tif", ".tiff"], "domain": "geospatial_scientific_raster", "magic": "II*\\x00 | MM\\x00*" },
        { "format": "openexr_hdr", "extensions": [".exr"], "domain": "vfx_cinema_hdr_frame", "magic": "v/1\\x01 (0x762f3101)" },
        { "format": "ktx2_gpu_tex", "extensions": [".ktx2"], "domain": "gpu_webgpu_xr_mipmap_texture", "magic": "\\xabKTX 20\\xbb\\r\\n\\x1a\\n" },
        { "format": "glb_gltf2", "extensions": [".glb"], "domain": "3d_spatial_scene", "magic": "glTF" },
        { "format": "fbx_binary", "extensions": [".fbx"], "domain": "3d_dcc_rig_animation_kaydara", "magic": "Kaydara FBX Binary  \\x00\\x1a\\x00" },
        { "format": "blender_blend", "extensions": [".blend"], "domain": "3d_dcc_blender_sdna_blocks", "magic": "BLENDER-v | BLENDER_v | BLENDER1" },
        { "format": "usdc_openusd", "extensions": [".usdc"], "domain": "openusd_crate_3d_scene_graph", "magic": "PXR-USDC" },
        { "format": "ply_3dgs", "extensions": [".ply"], "domain": "3d_gaussian_splatting_point_mesh", "magic": "ply\\n" },
        { "format": "las_lidar", "extensions": [".las"], "domain": "lidar_3d_point_cloud_asprs", "magic": "LASF" },
        { "format": "obj_mesh", "extensions": [".obj"], "domain": "3d_mesh", "magic": "v / f" },
        { "format": "stl_cad", "extensions": [".stl"], "domain": "cad_manufacturing", "magic": "80B header + u32 tris | solid" },
        { "format": "step_iso10303", "extensions": [".step", ".stp"], "domain": "cad_bim_brep", "magic": "ISO-10303-21;" },
        { "format": "dwg_cad", "extensions": [".dwg"], "domain": "cad_aec_civil_drawing", "magic": "AC1012..AC1032" },
        { "format": "gdsii_vlsi", "extensions": [".gds", ".gds2"], "domain": "semiconductor_vlsi_eda", "magic": "\\x00\\x06\\x00\\x02" },
        { "format": "vcd_waveform", "extensions": [".vcd"], "domain": "rtl_fpga_simulation_waveform", "magic": "$timescale / $var / $enddefinitions" },
        { "format": "mcap_robotics", "extensions": [".mcap"], "domain": "ros2_foxglove_robotics_av_recording", "magic": "\\x89MCAP0\\r\\n" },
        { "format": "mp4_isobmff", "extensions": [".mp4", ".m4a", ".mov"], "domain": "video_container", "magic": "....ftyp" },
        { "format": "pdf", "extensions": [".pdf"], "domain": "document_literature", "magic": "%PDF-" }
    ]);
    let formats_part2 = serde_json::json!([
        { "format": "safetensors", "extensions": [".safetensors"], "domain": "ml_weights", "magic": "u64_le json_len + JSON" },
        { "format": "gguf", "extensions": [".gguf"], "domain": "llm_quantized_weights", "magic": "GGUF" },
        { "format": "onnx_model", "extensions": [".onnx"], "domain": "ml_inference_graph_protobuf", "magic": "Protobuf ModelProto (ir_version + GraphProto)" },
        { "format": "numpy_npy", "extensions": [".npy"], "domain": "scientific_ndarray", "magic": "\\x93NUMPY" },
        { "format": "hdf5", "extensions": [".h5", ".hdf5", ".nc4"], "domain": "scientific_hierarchical_array", "magic": "\\x89HDF\\r\\n\\x1a\\n" },
        { "format": "netcdf_classic", "extensions": [".nc", ".cdf"], "domain": "climate_ocean_ndarray", "magic": "CDF\\x01 | CDF\\x02 | CDF\\x05" },
        { "format": "fits_astro", "extensions": [".fits", ".fit", ".fts"], "domain": "astrophysics_observational_hdu", "magic": "SIMPLE  =" },
        { "format": "nifti1_neuro", "extensions": [".nii"], "domain": "neuroimaging_mri_volume", "magic": "sizeof_hdr=348 + n+1\\x00|ni1\\x00" },
        { "format": "dicom_medical", "extensions": [".dcm", ".dicom"], "domain": "clinical_radiology_imaging", "magic": "128B preamble + DICM" },
        { "format": "bam_genomics", "extensions": [".bam"], "domain": "genomics_dna_rna_alignment_bgzf", "magic": "BAM\\x01 | BGZF(1f8b0804..BC)" },
        { "format": "bcf2_variants", "extensions": [".bcf"], "domain": "genomics_binary_variant_calls", "magic": "BCF\\x02\\x02 | BGZF(1f8b0804..BC)" },
        { "format": "parquet", "extensions": [".parquet"], "domain": "columnar_lakehouse", "magic": "PAR1...PAR1" },
        { "format": "apache_orc", "extensions": [".orc"], "domain": "columnar_lakehouse_orc", "magic": "ORC...PostScript" },
        { "format": "arrow_ipc", "extensions": [".arrow", ".feather", ".ipc"], "domain": "columnar_ipc", "magic": "ARROW1\\x00\\x00" },
        { "format": "avro_container", "extensions": [".avro"], "domain": "streaming_row_container", "magic": "Obj\\x01" },
        { "format": "bson_document", "extensions": [".bson"], "domain": "document_wire_bson", "magic": "i32_le doc_len + typed elements + 0x00" },
        { "format": "sqlite3", "extensions": [".sqlite", ".sqlite3", ".db"], "domain": "embedded_btree_db", "magic": "SQLite format 3\\x00" },
        { "format": "pcap_network", "extensions": [".pcap", ".pcapng"], "domain": "network_forensics_packets", "magic": "0xa1b2c3d4 | 0x0a0d0d0a" },
        { "format": "wasm", "extensions": [".wasm"], "domain": "bytecode_sandbox", "magic": "\\x00asm\\x01\\x00\\x00\\x00" },
        { "format": "jvm_dex_bytecode", "extensions": [".class", ".dex"], "domain": "jvm_android_dalvik_bytecode", "magic": "0xcafebabe (major>=45) | dex\\n03x\\x00" },
        { "format": "elf", "extensions": [".elf", ".so"], "domain": "native_executable_firmware", "magic": "\\x7fELF" },
        { "format": "macho_universal", "extensions": [".macho", ".dylib", ".bundle"], "domain": "apple_native_universal_binary", "magic": "0xfeedfacf | 0xcafebabe (fat)" },
        { "format": "pe_coff", "extensions": [".exe", ".dll", ".sys"], "domain": "windows_pe32_executable", "magic": "MZ...PE\\x00\\x00" },
        { "format": "qcow2_vmdisk", "extensions": [".qcow2"], "domain": "vm_cloud_disk_image_qemu", "magic": "QFI\\xfb (v2/v3)" },
        { "format": "deb_rpm_pkg", "extensions": [".deb", ".rpm"], "domain": "linux_system_package_archive", "magic": "!<arch>\\ndebian-binary | 0xedabeedb" },
        { "format": "sevenz_xz", "extensions": [".7z", ".xz"], "domain": "lzma2_archive_compressed_stream", "magic": "7z\\xbc\\xaf\\x27\\x1c | \\xfd7zXZ\\x00" },
        { "format": "zstd_seekable", "extensions": [".zst", ".zstd"], "domain": "compressed_seekable_frames", "magic": "0xfd2fb528 / 0x8f92eab1" },
        { "format": "zip_archive", "extensions": [".zip", ".whl", ".jar", ".apk", ".mcpb", ".usdz", ".epub", ".docx"], "domain": "package_bundle_spatial_usdz", "magic": "PK\\x03\\x04 / PK\\x05\\x06" },
        { "format": "tar_posix", "extensions": [".tar"], "domain": "oci_layer_webdataset_shard", "magic": "ustar (@257)" },
        { "format": "matroska_webm", "extensions": [".mkv", ".webm"], "domain": "video_ebml_matroska_webm", "magic": "\\x1a\\x45\\xdf\\xa3 (EBML)" },
        { "format": "avif_heic", "extensions": [".avif", ".heic", ".heif"], "domain": "image_hdr_avif_heif_isobmff", "magic": "....ftyp(avif|avis|heic|mif1)" },
        { "format": "icc_color_profile", "extensions": [".icc", ".icm"], "domain": "color_management_icc_lut", "magic": "acsp (@36)" },
        { "format": "vmdk_vhdx", "extensions": [".vmdk", ".vhdx"], "domain": "vm_cloud_disk_vmware_hyperv", "magic": "KDMV | vhdxfile" },
        { "format": "squashfs_image", "extensions": [".sqfs", ".squashfs", ".snap"], "domain": "linux_immutable_rootfs_squashfs", "magic": "hsqs (0x73717368)" },
        { "format": "rocksdb_sstable", "extensions": [".sst", ".ldb"], "domain": "lsm_kv_sstable_rocksdb_leveldb", "magic": "footer 0xdb4775248b80fb57 | 0x88e241b785f4cff7" },
        { "format": "blosc_zarr_chunk", "extensions": [".blosc", ".b2nd"], "domain": "scientific_zarr_blosc_superchunk", "magic": "Blosc1/Blosc2 16B header" },
        { "format": "cbor_msgpack", "extensions": [".cbor", ".msgpack", ".mpk"], "domain": "binary_rpc_iot_cbor_msgpack", "magic": "0xd9d9f7 (CBOR tag 55799) | fixmap/map16" },
        { "format": "gzip_bzip2_lz4", "extensions": [".gz", ".tgz", ".bz2", ".lz4"], "domain": "universal_stream_compression_rfc1952_bwt_lz4", "magic": "0x1f8b08 | BZh1..9 | 0x04224d18" },
        { "format": "jxl_djvu_doc", "extensions": [".jxl", ".djvu", ".djv"], "domain": "archival_hdr_image_scanned_literature", "magic": "0xff0a | JXL \\r\\n\\x87\\n | AT&TFORM..DJVU" },
        { "format": "alembic_draco_3d", "extensions": [".abc", ".drc"], "domain": "vfx_baked_geometry_compressed_xr_mesh", "magic": "Ogawa\\x00\\xff | DRACO" },
        { "format": "aiff_avi_media", "extensions": [".aiff", ".aif", ".avi"], "domain": "studio_pcm_broadcast_riff_video", "magic": "FORM..AIFF/AIFC | RIFF..AVI " },
        { "format": "lmdb_boltdb_kv", "extensions": [".mdb", ".bolt", ".bbolt"], "domain": "embedded_cow_btree_kv_lmdb_boltdb", "magic": "0xbeefc0de | 0xed0cdaed" },
        { "format": "tflite_edge_ml", "extensions": [".tflite"], "domain": "edge_npu_flatbuffers_model", "magic": "....TFL3" },
        { "format": "shapefile_fgb_gis", "extensions": [".shp", ".fgb"], "domain": "vector_gis_spatial_mbr_rtree", "magic": "0x0000270a (9994) | fgb\\x03fgb\\x01" },
        { "format": "vortex_file", "extensions": [".vortex"], "domain": "cascaded_columnar_lakehouse_vortex", "magic": "VTXF...VTXF" }
    ]);
    let formats_part3 = serde_json::json!([
        { "format": "lance_columnar", "extensions": [".lance"], "domain": "multimodal_ai_columnar_lakehouse_lance", "magic": "40B EOF footer ..LANC" },
        { "format": "duckdb_database", "extensions": [".duckdb"], "domain": "embedded_analytical_olap_duckdb", "magic": "8B csum + DUCK + u64_le version" },
        { "format": "coreml_mlmodel", "extensions": [".mlmodel"], "domain": "apple_ane_coreml_protobuf_model", "magic": "0x08 varint specVersion + 0x12 ModelDescription" },
        { "format": "cinema_dpx_cineon", "extensions": [".dpx", ".cin"], "domain": "smpte268m_cinema_film_hdr_frame", "magic": "SDPX | XPDS | 0x802a5fd7" },
        { "format": "threemf_ifc_bim", "extensions": [".3mf", ".ifc"], "domain": "additive_manufacturing_3mf_ifc_bim", "magic": "PK..3D/3dmodel.model | ISO-10303-21 FILE_SCHEMA(('IFC..'))" },
        { "format": "capnp_flatbuf_wire", "extensions": [".capnp", ".fb", ".binfb"], "domain": "zerocopy_ipc_capnproto_flatbuffers", "magic": "Cap'n Proto segment framing | FlatBuffers root+vtable" },
        { "format": "intel_hex_srec_uf2", "extensions": [".uf2", ".hex", ".srec"], "domain": "mcu_bootloader_firmware_uf2_ihex_srec", "magic": "UF2\\n (0x0a324655..0x0ab16f30) | :LLAAAATT | S0..S9" },
        { "format": "rrd_whisper_tsdb", "extensions": [".rrd", ".wsp"], "domain": "ringbuffer_tsdb_rrdtool_whisper", "magic": "RRD\\x00 + 8.642135e130 | Whisper ArchiveInfo[]" },
        { "format": "protobuf_fds_wire", "extensions": [".pb", ".desc", ".fds"], "domain": "protobuf_descriptor_set_wire_rpc", "magic": "0x0a varint FileDescriptorProto (.proto) | length-delimited wire" },
        { "format": "torch_npy_npz_ckpt", "extensions": [".pt", ".pth", ".ckpt", ".npz"], "domain": "pytorch_zip_tensor_npz_bundle", "magic": "PK..archive/data.pkl + data/0..K | PK..*.npy (\\x93NUMPY)" },
        { "format": "blender_bphys_openvdb", "extensions": [".vdb", ".bphys"], "domain": "openvdb_sparse_voxel_vfx_bphysics", "magic": "\\x20BDV\\x00\\x00\\x00\\x00 (0x56424420) | BPHYSICS" },
        { "format": "camera_raw_dng_cr3", "extensions": [".dng", ".cr3", ".arw", ".nef"], "domain": "cinema_camera_cfa_sensor_raw_dng_cr3", "magic": "TIFF DNGVersion 0xc612 | ....ftypcrx " },
        { "format": "eda_gerber_odb_lef", "extensions": [".gbr", ".gtl", ".def", ".lef"], "domain": "pcb_gerber_x2_asic_lef_def_eda", "magic": "%FSLAX..*% %MO..*% | VERSION .. MACRO/DIEAREA/COMPONENTS" },
        { "format": "linux_ebpf_btf", "extensions": [".btf", ".bpf"], "domain": "linux_kernel_ebpf_btf_type_graph", "magic": "0xeb9f / 0x9feb BTF_MAGIC (hdr_len=24)" },
        { "format": "redis_rdb_aof", "extensions": [".rdb", ".aof"], "domain": "inmemory_kv_snapshot_redis_valkey_rdb_aof", "magic": "REDIS0009..0012 (0xfa/0xfe/0xff) | *<argc>\\r\\n$<len>\\r\\n" },
        { "format": "fits_healpix_grib2", "extensions": [".grib2", ".grb2"], "domain": "wmo_grib2_numerical_weather_forecast", "magic": "GRIB....\\x02 + u64_be msg_len .. 7777" },
        { "format": "openqasm_qpy_quantum", "extensions": [".qpy", ".stim"], "domain": "quantum_circuits_qiskit_qpy_stim", "magic": "QISKIT + u8 qpy_ver | # STIM / DETECTOR / CX" },
        { "format": "mass_spec_mzml_mgf", "extensions": [".mzml", ".imzml", ".mgf"], "domain": "tandem_mass_spectrometry_mzml_mgf", "magic": "BEGIN IONS..END IONS | <indexedmzML / <mzML / <indexListOffset>" },
        { "format": "molecular_sdf_pdb_mmcif", "extensions": [".sdf", ".mol", ".pdb", ".mmcif"], "domain": "structural_chemistry_sdf_pdb_mmcif", "magic": "V2000/V3000 $$$$ | HEADER/ATOM/HETATM | _atom_site." },
        { "format": "spice_touchstone_rf", "extensions": [".s2p", ".s4p", ".rawspice"], "domain": "rf_sparam_touchstone_spice_waveform", "magic": "# <freq_unit> <param> <fmt> R <z0> | Title:/No. Points:/Binary:" },
        { "format": "parasolid_iges_brep", "extensions": [".x_b", ".x_t", ".igs", ".iges"], "domain": "mechanical_brep_cad_parasolid_iges", "magic": "**PARASOLID / **END_OF_HEADER** | 80-col S/G/D/P/T IGES" },
        { "format": "can_blf_mdf4_automotive", "extensions": [".blf", ".mf4"], "domain": "automotive_can_flexray_blf_asam_mdf4", "magic": "LOGG + LOBJ | MDF     4.10..4.20 (##HD/##DG/##CG/##DT)" },
        { "format": "seismic_segy_miniseed", "extensions": [".sgy", ".segy", ".mseed"], "domain": "geophysical_seismic_segy_miniseed", "magic": "3200B+400B SEG-Y reel/binary | MS\\x03 miniSEED v3/v2" },
        { "format": "profiler_pprof_jfr", "extensions": [".pprof", ".jfr"], "domain": "continuous_profiling_pprof_jdk_jfr", "magic": "FLR\\x00 + u64_be chunk_size | perftools Profile wire/gzip" },
        { "format": "forensic_evtx_journal", "extensions": [".evtx", ".journal"], "domain": "dfir_siem_windows_evtx_systemd_journal", "magic": "ElfFile\\x00 + ElfChnk\\x00 | LPKSHHRH (systemd journal)" }
    ]);
    let mut all_formats = formats.as_array().cloned().unwrap_or_default();
    if let Some(p2) = formats_part2.as_array() {
        all_formats.extend(p2.iter().cloned());
    }
    if let Some(p3) = formats_part3.as_array() {
        all_formats.extend(p3.iter().cloned());
    }
    serde_json::json!({
        "ok": true,
        "format_count": 100,
        "formats": all_formats,
    })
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
    if low.ends_with(".parquet") {
        return extract_parquet_sparse(world_rt, world, path);
    }
    if low.ends_with(".arrow") || low.ends_with(".feather") || low.ends_with(".ipc") {
        return extract_arrow_ipc_sparse(world_rt, world, path);
    }
    if low.ends_with(".zip")
        || low.ends_with(".whl")
        || low.ends_with(".jar")
        || low.ends_with(".apk")
        || low.ends_with(".mcpb")
        || low.ends_with(".usdz")
        || low.ends_with(".epub")
        || low.ends_with(".docx")
    {
        return extract_zip_archive_sparse(world_rt, world, path, max_spans);
    }
    if low.ends_with(".tar") {
        return extract_tar_posix_sparse(world_rt, world, path, max_spans);
    }
    if low.ends_with(".npy") {
        return extract_numpy_npy_sparse(world_rt, world, path);
    }
    if low.ends_with(".fits") || low.ends_with(".fit") || low.ends_with(".fts") {
        return extract_fits_astro_sparse(world_rt, world, path);
    }
    if low.ends_with(".nii") {
        return extract_nifti1_neuro_sparse(world_rt, world, path);
    }
    if low.ends_with(".dcm") || low.ends_with(".dicom") {
        return extract_dicom_medical_sparse(world_rt, world, path);
    }
    if low.ends_with(".usdc") {
        return extract_usdc_openusd_sparse(world_rt, world, path, max_spans);
    }
    if low.ends_with(".ktx2") {
        return extract_ktx2_gpu_tex_sparse(world_rt, world, path, max_spans);
    }
    if low.ends_with(".las") {
        return extract_las_lidar_sparse(world_rt, world, path);
    }
    if low.ends_with(".orc") {
        return extract_apache_orc_sparse(world_rt, world, path, max_spans);
    }
    if low.ends_with(".zst") || low.ends_with(".zstd") {
        return extract_zstd_seekable_sparse(world_rt, world, path, max_spans);
    }
    if low.ends_with(".7z") || low.ends_with(".xz") {
        return extract_sevenz_xz_sparse(world_rt, world, path, max_spans);
    }
    if low.ends_with(".qcow2") {
        return extract_qcow2_vmdisk_sparse(world_rt, world, path, max_spans);
    }
    if low.ends_with(".vmdk") || low.ends_with(".vhdx") {
        return extract_vmdk_vhdx_sparse(world_rt, world, path, max_spans);
    }
    if low.ends_with(".sqfs") || low.ends_with(".squashfs") || low.ends_with(".snap") {
        return extract_squashfs_sparse(world_rt, world, path, max_spans);
    }
    if low.ends_with(".sst") || low.ends_with(".ldb") {
        return extract_rocksdb_sstable_sparse(world_rt, world, path, max_spans);
    }
    if low.ends_with(".vortex") {
        return extract_vortex_file_sparse(world_rt, world, path, max_spans);
    }
    if low.ends_with(".lance") {
        return extract_lance_columnar_sparse(world_rt, world, path, max_spans);
    }
    if low.ends_with(".duckdb") {
        return extract_duckdb_database_sparse(world_rt, world, path, max_spans);
    }
    if low.ends_with(".abc") {
        return extract_alembic_draco_sparse(world_rt, world, path, max_spans);
    }
    if low.ends_with(".mdb") || low.ends_with(".bolt") || low.ends_with(".bbolt") {
        return extract_lmdb_boltdb_sparse(world_rt, world, path, max_spans);
    }
    if low.ends_with(".gz") || low.ends_with(".tgz") {
        return extract_gzip_bzip2_lz4_sparse(world_rt, world, path, max_spans);
    }

    // Read up to 64 MiB for acoustic/image/CAD/EDA/PDF/Wasm/ELF inspection via sparse range read:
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
    } else if low.ends_with(".flac") {
        Ok(extract_flac_audio_spans(&bytes, logical_size, path))
    } else if low.ends_with(".ppm") {
        Ok(extract_ppm_spans(&bytes, path))
    } else if low.ends_with(".bmp") {
        Ok(extract_bmp_spans(&bytes, path))
    } else if low.ends_with(".png") {
        Ok(extract_png_spans(&bytes, logical_size, path))
    } else if low.ends_with(".jpg") || low.ends_with(".jpeg") || bytes.starts_with(b"\xff\xd8\xff")
    {
        Ok(extract_jpeg_exif_spans(&bytes, logical_size, path))
    } else if low.ends_with(".tif") || low.ends_with(".tiff") {
        Ok(extract_tiff_geotiff_spans(&bytes, logical_size, path))
    } else if low.ends_with(".obj") {
        Ok(extract_obj_mesh_spans(&bytes, path, max_spans))
    } else if low.ends_with(".stl") {
        Ok(extract_stl_cad_spans(&bytes, logical_size, path))
    } else if low.ends_with(".3mf")
        || low.ends_with(".ifc")
        || is_3mf_or_ifc_bim_magic(&bytes)
    {
        Ok(extract_threemf_ifc_bim_spans(
            &bytes,
            logical_size,
            path,
            max_spans,
        ))
    } else if low.ends_with(".step") || low.ends_with(".stp") {
        Ok(extract_step_iso10303_spans(&bytes, path, max_spans))
    } else if low.ends_with(".gds")
        || low.ends_with(".gds2")
        || (bytes.len() >= 4 && bytes[2] == 0x00 && bytes[3] == 0x02)
    {
        Ok(extract_gdsii_vlsi_spans(
            &bytes,
            logical_size,
            path,
            max_spans,
        ))
    } else if low.ends_with(".pdf") {
        Ok(extract_pdf_document_spans(
            &bytes,
            logical_size,
            path,
            max_spans,
        ))
    } else if low.ends_with(".wasm") {
        Ok(extract_wasm_module_spans(&bytes, path, max_spans))
    } else if low.ends_with(".elf") || low.ends_with(".so") || bytes.starts_with(b"\x7fELF") {
        Ok(extract_elf_binary_spans(&bytes, logical_size, path))
    } else if low.ends_with(".macho")
        || low.ends_with(".dylib")
        || low.ends_with(".bundle")
        || is_macho_magic(&bytes)
    {
        Ok(extract_macho_binary_spans(&bytes, logical_size, path, max_spans))
    } else if low.ends_with(".exe")
        || low.ends_with(".dll")
        || low.ends_with(".sys")
        || is_pe_coff_magic(&bytes)
    {
        Ok(extract_pe_coff_spans(&bytes, logical_size, path, max_spans))
    } else if low.ends_with(".h5")
        || low.ends_with(".hdf5")
        || low.ends_with(".nc4")
        || bytes.starts_with(b"\x89HDF\r\n\x1a\n")
    {
        Ok(extract_hdf5_spans(&bytes, logical_size, path))
    } else if low.ends_with(".nc")
        || low.ends_with(".cdf")
        || (bytes.len() >= 4
            && &bytes[0..3] == b"CDF"
            && matches!(bytes[3], 0x01 | 0x02 | 0x05))
    {
        Ok(extract_netcdf_classic_spans(&bytes, logical_size, path, max_spans))
    } else if low.ends_with(".pcap")
        || low.ends_with(".pcapng")
        || is_pcap_or_pcapng_magic(&bytes)
    {
        Ok(extract_pcap_network_spans(&bytes, logical_size, path, max_spans))
    } else if low.ends_with(".exr") || bytes.starts_with(&[0x76, 0x2F, 0x31, 0x01]) {
        Ok(extract_openexr_hdr_spans(&bytes, logical_size, path))
    } else if low.ends_with(".avro") || bytes.starts_with(b"Obj\x01") {
        Ok(extract_avro_container_spans(&bytes, logical_size, path, max_spans))
    } else if low.ends_with(".mid") || low.ends_with(".midi") || bytes.starts_with(b"MThd") {
        Ok(extract_midi_smf_spans(&bytes, logical_size, path, max_spans))
    } else if low.ends_with(".mcap") || bytes.starts_with(b"\x89MCAP0\r\n") {
        Ok(extract_mcap_robotics_spans(
            &bytes,
            logical_size,
            path,
            max_spans,
        ))
    } else if low.ends_with(".ply") || bytes.starts_with(b"ply\n") || bytes.starts_with(b"ply\r\n")
    {
        Ok(extract_ply_3dgs_spans(&bytes, logical_size, path))
    } else if low.ends_with(".bam") || bytes.starts_with(b"BAM\x01") {
        Ok(extract_bam_genomics_spans(
            &bytes,
            logical_size,
            path,
            max_spans,
        ))
    } else if low.ends_with(".bcf")
        || bytes.starts_with(b"BCF\x02\x02")
        || bytes.starts_with(b"BCF\x02\x01")
    {
        Ok(extract_bcf2_variants_spans(
            &bytes,
            logical_size,
            path,
            max_spans,
        ))
    } else if low.ends_with(".vcd") || is_vcd_waveform_magic(&bytes) {
        Ok(extract_vcd_waveform_spans(
            &bytes,
            logical_size,
            path,
            max_spans,
        ))
    } else if low.ends_with(".webp") || is_webp_riff_magic(&bytes) {
        Ok(extract_webp_riff_spans(&bytes, logical_size, path, max_spans))
    } else if low.ends_with(".ogg")
        || low.ends_with(".opus")
        || low.ends_with(".oga")
        || bytes.starts_with(b"OggS")
    {
        Ok(extract_ogg_opus_vorbis_spans(
            &bytes,
            logical_size,
            path,
            window_ms,
            max_spans,
        ))
    } else if low.ends_with(".fbx") || is_fbx_binary_magic(&bytes) {
        Ok(extract_fbx_binary_spans(&bytes, logical_size, path, max_spans))
    } else if low.ends_with(".blend") || bytes.starts_with(b"BLENDER") {
        Ok(extract_blender_blend_spans(
            &bytes,
            logical_size,
            path,
            max_spans,
        ))
    } else if low.ends_with(".class")
        || low.ends_with(".dex")
        || is_jvm_or_dex_magic(&bytes)
    {
        Ok(extract_jvm_dex_bytecode_spans(
            &bytes,
            logical_size,
            path,
            max_spans,
        ))
    } else if low.ends_with(".onnx") {
        Ok(extract_onnx_model_spans(&bytes, logical_size, path, max_spans))
    } else if low.ends_with(".psd")
        || low.ends_with(".psb")
        || is_psd_photoshop_magic(&bytes)
    {
        Ok(extract_psd_photoshop_spans(
            &bytes,
            logical_size,
            path,
            max_spans,
        ))
    } else if low.ends_with(".ttf")
        || low.ends_with(".otf")
        || low.ends_with(".woff2")
        || is_opentype_or_woff2_magic(&bytes)
    {
        Ok(extract_opentype_woff2_spans(
            &bytes,
            logical_size,
            path,
            max_spans,
        ))
    } else if low.ends_with(".mp3") || is_mp3_id3v2_magic(&bytes) {
        Ok(extract_mp3_id3v2_spans(
            &bytes,
            logical_size,
            path,
            window_ms,
            max_spans,
        ))
    } else if low.ends_with(".dwg") || is_dwg_cad_magic(&bytes) {
        Ok(extract_dwg_cad_spans(&bytes, logical_size, path, max_spans))
    } else if low.ends_with(".deb")
        || low.ends_with(".rpm")
        || is_deb_or_rpm_magic(&bytes)
    {
        Ok(extract_deb_rpm_pkg_spans(
            &bytes,
            logical_size,
            path,
            max_spans,
        ))
    } else if low.ends_with(".bson") {
        Ok(extract_bson_document_spans(
            &bytes,
            logical_size,
            path,
            max_spans,
        ))
    } else if low.ends_with(".mkv")
        || low.ends_with(".webm")
        || is_matroska_webm_magic(&bytes)
    {
        Ok(extract_matroska_webm_spans(
            &bytes,
            logical_size,
            path,
            max_spans,
        ))
    } else if low.ends_with(".avif")
        || low.ends_with(".heic")
        || low.ends_with(".heif")
        || is_avif_heic_magic(&bytes)
    {
        Ok(extract_avif_heic_spans(
            &bytes,
            logical_size,
            path,
            max_spans,
        ))
    } else if low.ends_with(".icc")
        || low.ends_with(".icm")
        || is_icc_profile_magic(&bytes)
    {
        Ok(extract_icc_color_profile_spans(
            &bytes,
            logical_size,
            path,
            max_spans,
        ))
    } else if low.ends_with(".blosc")
        || low.ends_with(".b2nd")
        || is_blosc_magic(&bytes, logical_size)
    {
        Ok(extract_blosc_zarr_spans(
            &bytes,
            logical_size,
            path,
            max_spans,
        ))
    } else if low.ends_with(".cbor")
        || low.ends_with(".msgpack")
        || low.ends_with(".mpk")
        || is_cbor_self_describe_magic(&bytes)
    {
        Ok(extract_cbor_msgpack_spans(
            &bytes,
            logical_size,
            path,
            max_spans,
        ))
    } else if low.ends_with(".bz2")
        || low.ends_with(".lz4")
        || (is_gzip_bzip2_lz4_magic(&bytes) && !is_bgzf_magic(&bytes))
    {
        extract_gzip_bzip2_lz4_sparse(world_rt, world, path, max_spans)
    } else if low.ends_with(".jxl")
        || low.ends_with(".djvu")
        || low.ends_with(".djv")
        || is_jxl_or_djvu_magic(&bytes)
    {
        Ok(extract_jxl_djvu_spans(&bytes, logical_size, path, max_spans))
    } else if low.ends_with(".drc") || is_alembic_or_draco_magic(&bytes) {
        extract_alembic_draco_sparse(world_rt, world, path, max_spans)
    } else if low.ends_with(".aiff")
        || low.ends_with(".aif")
        || low.ends_with(".avi")
        || is_aiff_or_avi_magic(&bytes)
    {
        Ok(extract_aiff_avi_spans(
            &bytes,
            logical_size,
            path,
            window_ms,
            max_spans,
        ))
    } else if is_lmdb_or_boltdb_magic(&bytes) {
        extract_lmdb_boltdb_sparse(world_rt, world, path, max_spans)
    } else if low.ends_with(".tflite") || is_tflite_magic(&bytes) {
        Ok(extract_tflite_spans(&bytes, logical_size, path, max_spans))
    } else if low.ends_with(".mlmodel") || is_coreml_mlmodel_magic(&bytes) {
        Ok(extract_coreml_mlmodel_spans(
            &bytes,
            logical_size,
            path,
            max_spans,
        ))
    } else if low.ends_with(".dpx")
        || low.ends_with(".cin")
        || is_dpx_or_cineon_magic(&bytes)
    {
        Ok(extract_cinema_dpx_cineon_spans(&bytes, logical_size, path))
    } else if low.ends_with(".uf2")
        || low.ends_with(".hex")
        || low.ends_with(".srec")
        || is_uf2_ihex_srec_magic(&bytes)
    {
        Ok(extract_intel_hex_srec_uf2_spans(
            &bytes,
            logical_size,
            path,
            max_spans,
        ))
    } else if low.ends_with(".rrd")
        || low.ends_with(".wsp")
        || is_rrd_or_whisper_magic(&bytes, logical_size)
    {
        Ok(extract_rrd_whisper_tsdb_spans(
            &bytes,
            logical_size,
            path,
            max_spans,
        ))
    } else if low.ends_with(".vdb")
        || low.ends_with(".bphys")
        || is_openvdb_or_bphys_magic(&bytes)
    {
        Ok(extract_blender_bphys_openvdb_spans(
            &bytes,
            logical_size,
            path,
            max_spans,
        ))
    } else if low.ends_with(".dng")
        || low.ends_with(".cr3")
        || low.ends_with(".arw")
        || low.ends_with(".nef")
        || is_cr3_or_dng_magic(&bytes)
    {
        Ok(extract_camera_raw_dng_cr3_spans(
            &bytes,
            logical_size,
            path,
            max_spans,
        ))
    } else if low.ends_with(".gbr")
        || low.ends_with(".gtl")
        || low.ends_with(".def")
        || low.ends_with(".lef")
        || is_gerber_or_lef_def_magic(&bytes)
    {
        Ok(extract_eda_gerber_odb_lef_spans(
            &bytes,
            logical_size,
            path,
            max_spans,
        ))
    } else if low.ends_with(".btf")
        || low.ends_with(".bpf")
        || is_linux_btf_magic(&bytes)
    {
        Ok(extract_linux_ebpf_btf_spans(
            &bytes,
            logical_size,
            path,
            max_spans,
        ))
    } else if low.ends_with(".rdb")
        || low.ends_with(".aof")
        || is_redis_rdb_or_aof_magic(&bytes)
    {
        Ok(extract_redis_rdb_aof_spans(
            &bytes,
            logical_size,
            path,
            max_spans,
        ))
    } else if low.ends_with(".grib2")
        || low.ends_with(".grb2")
        || is_grib2_magic(&bytes)
    {
        Ok(extract_fits_healpix_grib2_spans(
            &bytes,
            logical_size,
            path,
            max_spans,
        ))
    } else if low.ends_with(".pt")
        || low.ends_with(".pth")
        || low.ends_with(".ckpt")
        || low.ends_with(".npz")
        || is_torch_or_npz_zip_magic(&bytes)
    {
        Ok(extract_torch_npy_npz_ckpt_spans(
            &bytes,
            logical_size,
            path,
            max_spans,
        ))
    } else if low.ends_with(".qpy")
        || low.ends_with(".stim")
        || is_quantum_qpy_or_stim_magic(&bytes)
    {
        Ok(extract_openqasm_qpy_quantum_spans(
            &bytes,
            logical_size,
            path,
            max_spans,
        ))
    } else if low.ends_with(".mzml")
        || low.ends_with(".imzml")
        || low.ends_with(".mgf")
        || is_mass_spec_mzml_or_mgf_magic(&bytes)
    {
        Ok(extract_mass_spec_mzml_mgf_spans(
            &bytes,
            logical_size,
            path,
            max_spans,
        ))
    } else if low.ends_with(".sdf")
        || low.ends_with(".mol")
        || low.ends_with(".pdb")
        || low.ends_with(".mmcif")
        || is_molecular_sdf_pdb_mmcif_magic(&bytes)
    {
        Ok(extract_molecular_sdf_pdb_mmcif_spans(
            &bytes,
            logical_size,
            path,
            max_spans,
        ))
    } else if low.ends_with(".s2p")
        || low.ends_with(".s4p")
        || low.ends_with(".rawspice")
        || is_spice_or_touchstone_magic(&bytes)
    {
        Ok(extract_spice_touchstone_rf_spans(
            &bytes,
            logical_size,
            path,
            max_spans,
        ))
    } else if low.ends_with(".x_b")
        || low.ends_with(".x_t")
        || low.ends_with(".igs")
        || low.ends_with(".iges")
        || is_parasolid_or_iges_magic(&bytes)
    {
        Ok(extract_parasolid_iges_brep_spans(
            &bytes,
            logical_size,
            path,
            max_spans,
        ))
    } else if low.ends_with(".blf")
        || low.ends_with(".mf4")
        || is_can_blf_or_mdf4_magic(&bytes)
    {
        Ok(extract_can_blf_mdf4_automotive_spans(
            &bytes,
            logical_size,
            path,
            max_spans,
        ))
    } else if low.ends_with(".sgy")
        || low.ends_with(".segy")
        || low.ends_with(".mseed")
        || is_seismic_segy_or_miniseed_magic(&bytes)
    {
        Ok(extract_seismic_segy_miniseed_spans(
            &bytes,
            logical_size,
            path,
            max_spans,
        ))
    } else if low.ends_with(".jfr")
        || low.ends_with(".pprof")
        || is_profiler_jfr_magic(&bytes)
    {
        Ok(extract_profiler_pprof_jfr_spans(
            &bytes,
            logical_size,
            path,
            max_spans,
        ))
    } else if low.ends_with(".evtx")
        || low.ends_with(".journal")
        || is_forensic_evtx_or_journal_magic(&bytes)
    {
        Ok(extract_forensic_evtx_journal_spans(
            &bytes,
            logical_size,
            path,
            max_spans,
        ))
    } else if low.ends_with(".pb")
        || low.ends_with(".desc")
        || low.ends_with(".fds")
        || is_protobuf_fds_magic(&bytes)
    {
        Ok(extract_protobuf_fds_wire_spans(
            &bytes,
            logical_size,
            path,
            max_spans,
        ))
    } else if low.ends_with(".capnp")
        || low.ends_with(".fb")
        || low.ends_with(".binfb")
        || is_capnp_or_flatbuf_magic(&bytes, logical_size)
    {
        Ok(extract_capnp_flatbuf_wire_spans(
            &bytes,
            logical_size,
            path,
            max_spans,
        ))
    } else if is_duckdb_magic(&bytes) {
        extract_duckdb_database_sparse(world_rt, world, path, max_spans)
    } else if is_lance_eof_magic_in_buf(&bytes, logical_size) {
        extract_lance_columnar_sparse(world_rt, world, path, max_spans)
    } else if low.ends_with(".shp")
        || low.ends_with(".fgb")
        || is_shapefile_or_fgb_magic(&bytes)
    {
        Ok(extract_shapefile_fgb_spans(
            &bytes,
            logical_size,
            path,
            max_spans,
        ))
    } else if is_vortex_magic(&bytes) {
        extract_vortex_file_sparse(world_rt, world, path, max_spans)
    } else if is_vmdk_or_vhdx_magic(&bytes) {
        extract_vmdk_vhdx_sparse(world_rt, world, path, max_spans)
    } else if is_squashfs_magic(&bytes) {
        extract_squashfs_sparse(world_rt, world, path, max_spans)
    } else if is_sevenz_or_xz_magic(&bytes) {
        extract_sevenz_xz_sparse(world_rt, world, path, max_spans)
    } else if is_qcow2_magic(&bytes) {
        extract_qcow2_vmdisk_sparse(world_rt, world, path, max_spans)
    } else if bytes.starts_with(b"ORC") {
        extract_apache_orc_sparse(world_rt, world, path, max_spans)
    } else if is_zstd_magic(&bytes) {
        extract_zstd_seekable_sparse(world_rt, world, path, max_spans)
    } else if bytes.starts_with(b"PXR-USDC") {
        extract_usdc_openusd_sparse(world_rt, world, path, max_spans)
    } else if bytes.starts_with(b"\xabKTX 20\xbb\r\n\x1a\n") {
        extract_ktx2_gpu_tex_sparse(world_rt, world, path, max_spans)
    } else if bytes.starts_with(b"LASF") {
        extract_las_lidar_sparse(world_rt, world, path)
    } else if is_bgzf_magic(&bytes) {
        Ok(extract_bam_genomics_spans(
            &bytes,
            logical_size,
            path,
            max_spans,
        ))
    } else if bytes.starts_with(b"\x93NUMPY") {
        extract_numpy_npy_sparse(world_rt, world, path)
    } else if bytes.starts_with(b"SIMPLE  =") {
        extract_fits_astro_sparse(world_rt, world, path)
    } else if bytes.len() >= 348
        && (&bytes[344..348] == b"n+1\0" || &bytes[344..348] == b"ni1\0")
    {
        extract_nifti1_neuro_sparse(world_rt, world, path)
    } else if bytes.len() >= 132 && &bytes[128..132] == b"DICM" {
        extract_dicom_medical_sparse(world_rt, world, path)
    } else if bytes.len() >= 262 && &bytes[257..262] == b"ustar" {
        extract_tar_posix_sparse(world_rt, world, path, max_spans)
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
    let Some((magic_buf, logical_bytes)) = world_rt.read_effective_range(world, &path, 0, 512)?
    else {
        return Err(QueryErrorResponse::execution_error(&format!(
            "path '{path}' not found in world '{world}'"
        )));
    };
    let spans = extract_spans_for_world_file(world_rt, world, &path, 1_000, 64)?;
    let detected_format = spans.first().map(|s| s.format).unwrap_or_else(|| {
        if magic_buf.starts_with(b"GGUF") {
            "gguf"
        } else if magic_buf.starts_with(b"\x93NUMPY") {
            "numpy_npy"
        } else if magic_buf.starts_with(b"SIMPLE  =") {
            "fits_astro"
        } else if magic_buf.len() >= 348
            && (&magic_buf[344..348] == b"n+1\0" || &magic_buf[344..348] == b"ni1\0")
        {
            "nifti1_neuro"
        } else if magic_buf.len() >= 132 && &magic_buf[128..132] == b"DICM" {
            "dicom_medical"
        } else if magic_buf.starts_with(b"\xff\xd8\xff") {
            "jpeg_exif"
        } else if magic_buf.len() >= 4 && magic_buf[0..4] == [0x00, 0x06, 0x00, 0x02] {
            "gdsii_vlsi"
        } else if magic_buf.len() >= 262 && &magic_buf[257..262] == b"ustar" {
            "tar_posix"
        } else if magic_buf.starts_with(b"SQLite format 3\0") {
            "sqlite3"
        } else if magic_buf.starts_with(b"PAR1") {
            "parquet"
        } else if magic_buf.starts_with(b"ARROW1") {
            "arrow_ipc"
        } else if magic_buf.starts_with(b"\0asm") {
            "wasm"
        } else if magic_buf.starts_with(b"\x7fELF") {
            "elf"
        } else if is_macho_magic(&magic_buf) {
            "macho_universal"
        } else if is_pe_coff_magic(&magic_buf) {
            "pe_coff"
        } else if magic_buf.starts_with(b"\x89HDF\r\n\x1a\n") {
            "hdf5"
        } else if magic_buf.len() >= 4
            && &magic_buf[0..3] == b"CDF"
            && matches!(magic_buf[3], 0x01 | 0x02 | 0x05)
        {
            "netcdf_classic"
        } else if is_pcap_or_pcapng_magic(&magic_buf) {
            "pcap_network"
        } else if magic_buf.starts_with(&[0x76, 0x2F, 0x31, 0x01]) {
            "openexr_hdr"
        } else if magic_buf.starts_with(b"Obj\x01") {
            "avro_container"
        } else if magic_buf.starts_with(b"MThd") {
            "midi_smf"
        } else if magic_buf.starts_with(b"\x89MCAP0\r\n") {
            "mcap_robotics"
        } else if magic_buf.starts_with(b"LASF") {
            "las_lidar"
        } else if magic_buf.starts_with(b"ply\n") || magic_buf.starts_with(b"ply\r\n") {
            "ply_3dgs"
        } else if magic_buf.starts_with(b"\xabKTX 20\xbb\r\n\x1a\n") {
            "ktx2_gpu_tex"
        } else if magic_buf.starts_with(b"PXR-USDC") {
            "usdc_openusd"
        } else if magic_buf.starts_with(b"BAM\x01") {
            "bam_genomics"
        } else if magic_buf.starts_with(b"BCF\x02") {
            "bcf2_variants"
        } else if is_bgzf_magic(&magic_buf) {
            if path.to_ascii_lowercase().ends_with(".bcf") {
                "bcf2_variants"
            } else {
                "bam_genomics"
            }
        } else if is_vcd_waveform_magic(&magic_buf) {
            "vcd_waveform"
        } else if is_fbx_binary_magic(&magic_buf) {
            "fbx_binary"
        } else if magic_buf.starts_with(b"BLENDER") {
            "blender_blend"
        } else if magic_buf.starts_with(b"ORC") {
            "apache_orc"
        } else if is_zstd_magic(&magic_buf) {
            "zstd_seekable"
        } else if magic_buf.starts_with(b"OggS") {
            "ogg_opus_vorbis"
        } else if is_webp_riff_magic(&magic_buf) {
            "webp_riff"
        } else if is_jvm_or_dex_magic(&magic_buf) {
            "jvm_dex_bytecode"
        } else if is_psd_photoshop_magic(&magic_buf) {
            "psd_photoshop"
        } else if is_opentype_or_woff2_magic(&magic_buf) {
            "opentype_woff2"
        } else if is_mp3_id3v2_magic(&magic_buf) {
            "mp3_id3v2"
        } else if is_sevenz_or_xz_magic(&magic_buf) {
            "sevenz_xz"
        } else if is_qcow2_magic(&magic_buf) {
            "qcow2_vmdisk"
        } else if is_dwg_cad_magic(&magic_buf) {
            "dwg_cad"
        } else if is_deb_or_rpm_magic(&magic_buf) {
            "deb_rpm_pkg"
        } else if is_matroska_webm_magic(&magic_buf) {
            "matroska_webm"
        } else if is_avif_heic_magic(&magic_buf) {
            "avif_heic"
        } else if is_icc_profile_magic(&magic_buf) {
            "icc_color_profile"
        } else if is_vmdk_or_vhdx_magic(&magic_buf) {
            "vmdk_vhdx"
        } else if is_squashfs_magic(&magic_buf) {
            "squashfs_image"
        } else if is_blosc_magic(&magic_buf, logical_bytes) {
            "blosc_zarr_chunk"
        } else if is_cbor_self_describe_magic(&magic_buf)
            || path.to_ascii_lowercase().ends_with(".cbor")
            || path.to_ascii_lowercase().ends_with(".msgpack")
            || path.to_ascii_lowercase().ends_with(".mpk")
        {
            "cbor_msgpack"
        } else if is_vortex_magic(&magic_buf) || path.to_ascii_lowercase().ends_with(".vortex") {
            "vortex_file"
        } else if is_shapefile_or_fgb_magic(&magic_buf)
            || path.to_ascii_lowercase().ends_with(".shp")
            || path.to_ascii_lowercase().ends_with(".fgb")
        {
            "shapefile_fgb_gis"
        } else if is_tflite_magic(&magic_buf) || path.to_ascii_lowercase().ends_with(".tflite") {
            "tflite_edge_ml"
        } else if is_lmdb_or_boltdb_magic(&magic_buf)
            || path.to_ascii_lowercase().ends_with(".mdb")
            || path.to_ascii_lowercase().ends_with(".bolt")
            || path.to_ascii_lowercase().ends_with(".bbolt")
        {
            "lmdb_boltdb_kv"
        } else if is_aiff_or_avi_magic(&magic_buf)
            || path.to_ascii_lowercase().ends_with(".aiff")
            || path.to_ascii_lowercase().ends_with(".aif")
            || path.to_ascii_lowercase().ends_with(".avi")
        {
            "aiff_avi_media"
        } else if is_alembic_or_draco_magic(&magic_buf)
            || path.to_ascii_lowercase().ends_with(".abc")
            || path.to_ascii_lowercase().ends_with(".drc")
        {
            "alembic_draco_3d"
        } else if is_jxl_or_djvu_magic(&magic_buf)
            || path.to_ascii_lowercase().ends_with(".jxl")
            || path.to_ascii_lowercase().ends_with(".djvu")
            || path.to_ascii_lowercase().ends_with(".djv")
        {
            "jxl_djvu_doc"
        } else if (is_gzip_bzip2_lz4_magic(&magic_buf) && !is_bgzf_magic(&magic_buf))
            || path.to_ascii_lowercase().ends_with(".gz")
            || path.to_ascii_lowercase().ends_with(".tgz")
            || path.to_ascii_lowercase().ends_with(".bz2")
            || path.to_ascii_lowercase().ends_with(".lz4")
        {
            "gzip_bzip2_lz4"
        } else if path.to_ascii_lowercase().ends_with(".sst")
            || path.to_ascii_lowercase().ends_with(".ldb")
        {
            "rocksdb_sstable"
        } else if path.to_ascii_lowercase().ends_with(".bson") {
            "bson_document"
        } else if path.to_ascii_lowercase().ends_with(".onnx") {
            "onnx_model"
        } else if magic_buf.starts_with(b"PK\x03\x04") || magic_buf.starts_with(b"PK\x05\x06") {
            "zip_archive"
        } else if magic_buf.starts_with(b"fLaC") {
            "flac"
        } else if magic_buf.starts_with(b"II*\x00") || magic_buf.starts_with(b"MM\x00*") {
            "tiff_geotiff"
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

// ── 11. Apache Parquet (`PAR1`) Sparse Footer & Row-Group Span Indexer ──────

fn extract_ascii_tokens(buf: &[u8], max_tokens: usize) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = Vec::new();
    for &b in buf {
        if b.is_ascii_alphanumeric() || b == b'_' || b == b'-' || b == b'.' {
            cur.push(b);
        } else {
            if (3..=48).contains(&cur.len())
                && cur.iter().any(|c| c.is_ascii_alphabetic())
                && let Ok(s) = std::str::from_utf8(&cur)
            {
                let st = s.to_string();
                if !out.contains(&st) {
                    out.push(st);
                    if out.len() >= max_tokens {
                        return out;
                    }
                }
            }
            cur.clear();
        }
    }
    if (3..=48).contains(&cur.len())
        && cur.iter().any(|c| c.is_ascii_alphabetic())
        && let Ok(s) = std::str::from_utf8(&cur)
    {
        let st = s.to_string();
        if !out.contains(&st) && out.len() < max_tokens {
            out.push(st);
        }
    }
    out
}

fn extract_parquet_sparse(
    world_rt: &WorldRuntime,
    world: &str,
    path: &str,
) -> Result<Vec<RawExtractedSpan>, QueryErrorResponse> {
    let Some((head, total_bytes)) = world_rt.read_effective_range(world, path, 0, 8)? else {
        return Ok(Vec::new());
    };
    if total_bytes < 12 || !head.starts_with(b"PAR1") {
        return Ok(Vec::new());
    }
    let Some((tail, _)) = world_rt.read_effective_range(world, path, total_bytes - 8, 8)? else {
        return Ok(Vec::new());
    };
    if tail.len() < 8 || &tail[4..8] != b"PAR1" {
        return Ok(Vec::new());
    }
    let footer_len = u32::from_le_bytes([tail[0], tail[1], tail[2], tail[3]]) as u64;
    if footer_len == 0 || footer_len.saturating_add(12) > total_bytes {
        return Ok(Vec::new());
    }
    let footer_start = total_bytes - 8 - footer_len;
    let footer_probe_len = footer_len.min(65_536) as usize;
    let footer_bytes = world_rt
        .read_effective_range(world, path, footer_start, footer_probe_len)?
        .map(|(b, _)| b)
        .unwrap_or_default();
    let schema_tokens = extract_ascii_tokens(&footer_bytes, 12);
    let schema_preview = if schema_tokens.is_empty() {
        "compact_thrift_metadata".to_string()
    } else {
        schema_tokens.join(",")
    };
    let data_len = footer_start.saturating_sub(4);

    Ok(vec![
        RawExtractedSpan {
            format: "parquet",
            modality: MorphicModality::PhysicalSensor,
            modality_label: "columnar_lakehouse",
            label: "parquet:footer_metadata".to_string(),
            summary_text: format!(
                "Apache Parquet footer metadata ({footer_len} B, total={total_bytes} B, tokens=[{schema_preview}]) in {path}"
            ),
            byte_start: footer_start,
            byte_end: total_bytes - 8,
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: Vec::new(),
            sensor: vec![
                total_bytes as f32,
                footer_len as f32,
                schema_tokens.len() as f32,
            ],
            spatial_xyz: None,
            matter_tags: vec![
                "medium:parquet".to_string(),
                format!("footer_bytes:{footer_len}"),
            ],
        },
        RawExtractedSpan {
            format: "parquet",
            modality: MorphicModality::PhysicalSensor,
            modality_label: "columnar_lakehouse",
            label: "parquet:column_chunks".to_string(),
            summary_text: format!(
                "Apache Parquet columnar row-group pages ({data_len} B, schema=[{schema_preview}]) in {path}"
            ),
            byte_start: 4,
            byte_end: footer_start.max(4),
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: Vec::new(),
            sensor: vec![data_len as f32, total_bytes as f32],
            spatial_xyz: None,
            matter_tags: vec!["medium:parquet".to_string()],
        },
    ])
}

// ── 12. Apache Arrow IPC / Feather v2 (`ARROW1`) Sparse Span Indexer ────────

fn extract_arrow_ipc_sparse(
    world_rt: &WorldRuntime,
    world: &str,
    path: &str,
) -> Result<Vec<RawExtractedSpan>, QueryErrorResponse> {
    let Some((head, total_bytes)) = world_rt.read_effective_range(world, path, 0, 4096)? else {
        return Ok(Vec::new());
    };
    if total_bytes < 18 || !head.starts_with(b"ARROW1") {
        return Ok(Vec::new());
    }
    // Padded 8-byte `ARROW1\0\0` magic + optional `[0xFF,0xFF,0xFF,0xFF]` IPC continuation + `i32` schema flatbuf len
    let mut schema_end = 8u64;
    if head.len() >= 16 {
        let first_word = u32::from_le_bytes([head[8], head[9], head[10], head[11]]);
        let meta_len = if first_word == 0xFFFF_FFFF {
            u32::from_le_bytes([head[12], head[13], head[14], head[15]]) as u64 + 8
        } else {
            u64::from(first_word) + 4
        };
        schema_end = (8 + meta_len).min(total_bytes);
    }
    let mut footer_start = total_bytes;
    let mut footer_len = 0u64;
    if total_bytes >= 18
        && let Some((tail, _)) = world_rt.read_effective_range(world, path, total_bytes - 10, 10)?
        && tail.len() == 10
        && &tail[4..10] == b"ARROW1"
    {
        let fl = i32::from_le_bytes([tail[0], tail[1], tail[2], tail[3]]);
        if fl > 0 && (fl as u64 + 18) <= total_bytes {
            footer_len = fl as u64;
            footer_start = total_bytes - 10 - footer_len;
        }
    }
    let tokens = extract_ascii_tokens(&head[8..head.len().min(schema_end as usize)], 10);
    let tok_str = if tokens.is_empty() {
        "flatbuffer_schema".to_string()
    } else {
        tokens.join(",")
    };
    let mut out = vec![RawExtractedSpan {
        format: "arrow_ipc",
        modality: MorphicModality::PhysicalSensor,
        modality_label: "columnar_ipc",
        label: "arrow:schema_header".to_string(),
        summary_text: format!(
            "Apache Arrow IPC / Feather v2 schema ({} B, fields=[{tok_str}]) in {path}",
            schema_end.saturating_sub(8)
        ),
        byte_start: 0,
        byte_end: schema_end,
        t_start_ms: 0,
        t_end_ms: 0,
        media_duration_ms: 0,
        spectral: Vec::new(),
        visual: Vec::new(),
        sensor: vec![total_bytes as f32, schema_end as f32, footer_len as f32],
        spatial_xyz: None,
        matter_tags: vec!["medium:arrow_ipc".to_string()],
    }];
    if footer_start > schema_end {
        out.push(RawExtractedSpan {
            format: "arrow_ipc",
            modality: MorphicModality::PhysicalSensor,
            modality_label: "columnar_ipc",
            label: "arrow:record_batches".to_string(),
            summary_text: format!(
                "Apache Arrow IPC zero-copy record batches ({} B) in {path}",
                footer_start - schema_end
            ),
            byte_start: schema_end,
            byte_end: footer_start,
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: Vec::new(),
            sensor: vec![(footer_start - schema_end) as f32],
            spatial_xyz: None,
            matter_tags: vec!["medium:arrow_ipc".to_string()],
        });
    }
    if footer_len > 0 {
        out.push(RawExtractedSpan {
            format: "arrow_ipc",
            modality: MorphicModality::PhysicalSensor,
            modality_label: "columnar_ipc",
            label: "arrow:footer".to_string(),
            summary_text: format!("Apache Arrow IPC footer ({footer_len} B) in {path}"),
            byte_start: footer_start,
            byte_end: total_bytes - 10,
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: Vec::new(),
            sensor: vec![footer_len as f32],
            spatial_xyz: None,
            matter_tags: vec!["medium:arrow_ipc".to_string()],
        });
    }
    Ok(out)
}

// ── 13. ZIP / Wheel / JAR / APK / MCPB / USDZ Sparse Central Directory ──────

fn extract_zip_archive_sparse(
    world_rt: &WorldRuntime,
    world: &str,
    path: &str,
    max_spans: usize,
) -> Result<Vec<RawExtractedSpan>, QueryErrorResponse> {
    let Some((head, total_bytes)) = world_rt.read_effective_range(world, path, 0, 4)? else {
        return Ok(Vec::new());
    };
    if total_bytes < 22 || (!head.starts_with(b"PK\x03\x04") && !head.starts_with(b"PK\x05\x06")) {
        return Ok(Vec::new());
    }
    let tail_len = total_bytes.min(65_558) as usize;
    let tail_off = total_bytes - tail_len as u64;
    let Some((tail, _)) = world_rt.read_effective_range(world, path, tail_off, tail_len)? else {
        return Ok(Vec::new());
    };
    // Scan backwards for End-of-Central-Directory signature `PK\x05\x06` (`0x06054b50`):
    let mut eocd_pos: Option<usize> = None;
    if tail.len() >= 22 {
        let mut p = tail.len() - 22;
        loop {
            if &tail[p..p + 4] == b"PK\x05\x06" {
                eocd_pos = Some(p);
                break;
            }
            if p == 0 {
                break;
            }
            p -= 1;
        }
    }
    let Some(ep) = eocd_pos else {
        return Ok(Vec::new());
    };
    let eocd = &tail[ep..];
    let total_entries = u16::from_le_bytes([eocd[10], eocd[11]]) as usize;
    let cd_size = u32::from_le_bytes([eocd[12], eocd[13], eocd[14], eocd[15]]) as u64;
    let cd_offset = u32::from_le_bytes([eocd[16], eocd[17], eocd[18], eocd[19]]) as u64;
    if cd_offset >= total_bytes {
        return Ok(Vec::new());
    }
    let cd_read_len = cd_size.min(512 * 1024).min(total_bytes - cd_offset) as usize;
    let Some((cd_buf, _)) = world_rt.read_effective_range(world, path, cd_offset, cd_read_len)?
    else {
        return Ok(Vec::new());
    };
    let is_usdz = path.to_ascii_lowercase().ends_with(".usdz");
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos + 46 <= cd_buf.len() && out.len() < max_spans {
        if &cd_buf[pos..pos + 4] != b"PK\x01\x02" {
            break;
        }
        let method = u16::from_le_bytes([cd_buf[pos + 10], cd_buf[pos + 11]]);
        let comp_sz = u32::from_le_bytes([
            cd_buf[pos + 20],
            cd_buf[pos + 21],
            cd_buf[pos + 22],
            cd_buf[pos + 23],
        ]) as u64;
        let uncomp_sz = u32::from_le_bytes([
            cd_buf[pos + 24],
            cd_buf[pos + 25],
            cd_buf[pos + 26],
            cd_buf[pos + 27],
        ]) as u64;
        let name_len = u16::from_le_bytes([cd_buf[pos + 28], cd_buf[pos + 29]]) as usize;
        let extra_len = u16::from_le_bytes([cd_buf[pos + 30], cd_buf[pos + 31]]) as usize;
        let comment_len = u16::from_le_bytes([cd_buf[pos + 32], cd_buf[pos + 33]]) as usize;
        let local_off = u32::from_le_bytes([
            cd_buf[pos + 42],
            cd_buf[pos + 43],
            cd_buf[pos + 44],
            cd_buf[pos + 45],
        ]) as u64;
        let name_end = pos + 46 + name_len;
        if name_end > cd_buf.len() {
            break;
        }
        let entry_name = String::from_utf8_lossy(&cd_buf[pos + 46..name_end]).to_string();
        let method_name = match method {
            0 => "stored_zero_copy",
            8 => "deflate",
            93 => "zstd",
            _ => "compressed",
        };
        let approx_data_start = (local_off + 30 + name_len as u64).min(total_bytes);
        let approx_end = approx_data_start.saturating_add(comp_sz).min(total_bytes);
        out.push(RawExtractedSpan {
            format: "zip_archive",
            modality: MorphicModality::PhysicalSensor,
            modality_label: if is_usdz {
                "spatial_usdz_package"
            } else {
                "package_archive"
            },
            label: format!("zip:entry:{entry_name}"),
            summary_text: format!(
                "ZIP/Package entry '{entry_name}' ({method_name}, compressed={comp_sz} B, uncompressed={uncomp_sz} B, total_entries={total_entries}) in {path}"
            ),
            byte_start: local_off.min(total_bytes),
            byte_end: approx_end.max(local_off.min(total_bytes)),
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: Vec::new(),
            sensor: vec![
                comp_sz as f32,
                uncomp_sz as f32,
                f32::from(method),
                total_entries as f32,
            ],
            spatial_xyz: if is_usdz { Some([0.0, 0.0, 0.0]) } else { None },
            matter_tags: vec![
                "medium:zip_archive".to_string(),
                format!("compression:{method_name}"),
            ],
        });
        pos = name_end + extra_len + comment_len;
    }
    if out.is_empty() {
        out.push(RawExtractedSpan {
            format: "zip_archive",
            modality: MorphicModality::PhysicalSensor,
            modality_label: "package_archive",
            label: "zip:eocd".to_string(),
            summary_text: format!(
                "ZIP/Package archive empty central directory (entries={total_entries}) in {path}"
            ),
            byte_start: tail_off + ep as u64,
            byte_end: total_bytes,
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: Vec::new(),
            sensor: vec![total_entries as f32],
            spatial_xyz: None,
            matter_tags: vec!["medium:zip_archive".to_string()],
        });
    }
    Ok(out)
}

// ── 14. FLAC Lossless Audio (`fLaC` STREAMINFO + Frame Span) ────────────────

fn extract_flac_audio_spans(bytes: &[u8], logical_size: u64, path: &str) -> Vec<RawExtractedSpan> {
    if bytes.len() < 42 || !bytes.starts_with(b"fLaC") {
        return Vec::new();
    }
    let mut pos = 4usize;
    let mut sample_rate: u32 = 44_100;
    let mut channels: u8 = 2;
    let mut bits_per_sample: u8 = 16;
    let mut total_samples: u64 = 0;

    while pos + 4 <= bytes.len() {
        let hdr = bytes[pos];
        let is_last = (hdr & 0x80) != 0;
        let block_type = hdr & 0x7F;
        let block_len =
            ((bytes[pos + 1] as usize) << 16) | ((bytes[pos + 2] as usize) << 8) | (bytes[pos + 3] as usize);
        let bstart = pos + 4;
        let bend = bstart.saturating_add(block_len);
        if bend > bytes.len() {
            pos = bytes.len();
            break;
        }
        if block_type == 0 && block_len >= 34 {
            let si = &bytes[bstart..bend];
            // Bytes 10..18 pack: 20-bit sample_rate, 3-bit (channels-1), 5-bit (bps-1), 36-bit total_samples
            sample_rate =
                ((si[10] as u32) << 12) | ((si[11] as u32) << 4) | ((si[12] as u32) >> 4);
            channels = ((si[12] >> 1) & 0x07) + 1;
            bits_per_sample = (((si[12] & 0x01) << 4) | (si[13] >> 4)) + 1;
            total_samples = ((u64::from(si[13] & 0x0F)) << 32)
                | (u64::from(si[14]) << 24)
                | (u64::from(si[15]) << 16)
                | (u64::from(si[16]) << 8)
                | u64::from(si[17]);
        }
        pos = bend;
        if is_last {
            break;
        }
    }
    let dur_ms = if sample_rate > 0 {
        total_samples.saturating_mul(1_000) / u64::from(sample_rate)
    } else {
        0
    };
    let frames_start = (pos as u64).min(logical_size);
    vec![RawExtractedSpan {
        format: "flac",
        modality: MorphicModality::Audio,
        modality_label: "audio",
        label: "flac:streaminfo_and_frames".to_string(),
        summary_text: format!(
            "FLAC lossless audio {sample_rate}Hz {channels}ch {bits_per_sample}bit samples={total_samples} ({dur_ms}ms) frames@{frames_start}..{logical_size} in {path}"
        ),
        byte_start: frames_start,
        byte_end: logical_size.max(frames_start),
        t_start_ms: 0,
        t_end_ms: dur_ms,
        media_duration_ms: dur_ms,
        spectral: vec![
            sample_rate as f32,
            f32::from(channels),
            f32::from(bits_per_sample),
            total_samples as f32,
        ],
        visual: Vec::new(),
        sensor: Vec::new(),
        spatial_xyz: None,
        matter_tags: vec![
            "medium:flac".to_string(),
            format!("sr:{sample_rate}"),
            format!("ch:{channels}"),
            format!("bps:{bits_per_sample}"),
        ],
    }]
}

// ── 15. TIFF / GeoTIFF (`II*\0` / `MM\0*`) Scientific & Geospatial Raster ──

fn tiff_u16(b: &[u8], off: usize, le: bool) -> Option<u16> {
    let s = b.get(off..off + 2)?;
    Some(if le {
        u16::from_le_bytes([s[0], s[1]])
    } else {
        u16::from_be_bytes([s[0], s[1]])
    })
}

fn tiff_u32(b: &[u8], off: usize, le: bool) -> Option<u32> {
    let s = b.get(off..off + 4)?;
    Some(if le {
        u32::from_le_bytes([s[0], s[1], s[2], s[3]])
    } else {
        u32::from_be_bytes([s[0], s[1], s[2], s[3]])
    })
}

fn extract_tiff_geotiff_spans(
    bytes: &[u8],
    logical_size: u64,
    path: &str,
) -> Vec<RawExtractedSpan> {
    if bytes.len() < 8 {
        return Vec::new();
    }
    let le = if bytes.starts_with(b"II*\x00") {
        true
    } else if bytes.starts_with(b"MM\x00*") {
        false
    } else {
        return Vec::new();
    };
    let Some(ifd_off_u32) = tiff_u32(bytes, 4, le) else {
        return Vec::new();
    };
    let ifd_off = ifd_off_u32 as usize;
    let Some(num_entries_u16) = tiff_u16(bytes, ifd_off, le) else {
        return Vec::new();
    };
    let num_entries = (num_entries_u16 as usize).min(256);
    let mut width: u32 = 0;
    let mut height: u32 = 0;
    let mut bps: u32 = 8;
    let mut compression: u32 = 1;
    let mut strip_off: u64 = (ifd_off + 2 + num_entries * 12) as u64;
    let mut strip_bytes: u64 = 0;
    let mut is_geotiff = false;

    for ei in 0..num_entries {
        let base = ifd_off + 2 + ei * 12;
        let Some(tag) = tiff_u16(bytes, base, le) else {
            break;
        };
        let Some(field_type) = tiff_u16(bytes, base + 2, le) else {
            break;
        };
        let val: u32 = if field_type == 3 {
            u32::from(tiff_u16(bytes, base + 8, le).unwrap_or(0))
        } else {
            tiff_u32(bytes, base + 8, le).unwrap_or(0)
        };
        match tag {
            256 => width = val,
            257 => height = val,
            258 => bps = val.max(1),
            259 => compression = val,
            273 | 324 => strip_off = u64::from(val).min(logical_size),
            279 | 325 => strip_bytes = u64::from(val),
            33550 | 33922 | 34735 | 34737 => is_geotiff = true,
            _ => {}
        }
    }
    let kind = if is_geotiff { "GeoTIFF" } else { "TIFF" };
    let r_end = if strip_bytes > 0 {
        strip_off.saturating_add(strip_bytes).min(logical_size)
    } else {
        logical_size
    };
    vec![RawExtractedSpan {
        format: "tiff_geotiff",
        modality: MorphicModality::Image,
        modality_label: if is_geotiff {
            "geospatial_raster"
        } else {
            "image"
        },
        label: if is_geotiff {
            "geotiff:ifd0_raster".to_string()
        } else {
            "tiff:ifd0_raster".to_string()
        },
        summary_text: format!(
            "{kind} raster {width}x{height} {bps}bps compression={compression} strips@{strip_off}..{r_end} in {path}"
        ),
        byte_start: strip_off,
        byte_end: r_end.max(strip_off),
        t_start_ms: 0,
        t_end_ms: 0,
        media_duration_ms: 0,
        spectral: Vec::new(),
        visual: vec![
            width as f32,
            height as f32,
            bps as f32,
            if is_geotiff { 1.0 } else { 0.0 },
        ],
        sensor: Vec::new(),
        spatial_xyz: if is_geotiff {
            Some([0.0, 0.0, 0.0])
        } else {
            None
        },
        matter_tags: vec![
            "medium:tiff_geotiff".to_string(),
            format!("geotiff:{is_geotiff}"),
            format!("dims:{width}x{height}"),
        ],
    }]
}

// ── 16. WebAssembly (`.wasm`) LEB128 Section Span Indexer ───────────────────

fn wasm_read_uleb128(buf: &[u8], start: usize) -> Option<(u32, usize)> {
    let mut result = 0u32;
    let mut shift = 0u32;
    for i in 0..5 {
        let byte = *buf.get(start + i)?;
        result |= u32::from(byte & 0x7F) << shift;
        if (byte & 0x80) == 0 {
            return Some((result, i + 1));
        }
        shift += 7;
    }
    None
}

fn extract_wasm_module_spans(
    bytes: &[u8],
    path: &str,
    max_spans: usize,
) -> Vec<RawExtractedSpan> {
    if bytes.len() < 8 || &bytes[0..8] != b"\0asm\x01\x00\x00\x00" {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut pos = 8usize;
    while pos < bytes.len() && out.len() < max_spans {
        let sec_id = bytes[pos];
        let Some((sec_len_u32, n_leb)) = wasm_read_uleb128(bytes, pos + 1) else {
            break;
        };
        let payload_start = pos + 1 + n_leb;
        let payload_end = payload_start.saturating_add(sec_len_u32 as usize);
        if payload_end > bytes.len() {
            break;
        }
        let sec_name = match sec_id {
            0 => {
                if let Some((nlen, nl_bytes)) = wasm_read_uleb128(bytes, payload_start) {
                    let ns = payload_start + nl_bytes;
                    let ne = ns.saturating_add(nlen as usize).min(payload_end);
                    format!("custom:{}", String::from_utf8_lossy(&bytes[ns..ne]))
                } else {
                    "custom".to_string()
                }
            }
            1 => "type".to_string(),
            2 => "import".to_string(),
            3 => "function".to_string(),
            4 => "table".to_string(),
            5 => "memory".to_string(),
            6 => "global".to_string(),
            7 => "export".to_string(),
            8 => "start".to_string(),
            9 => "element".to_string(),
            10 => "code".to_string(),
            11 => "data".to_string(),
            12 => "data_count".to_string(),
            other => format!("section_{other}"),
        };
        out.push(RawExtractedSpan {
            format: "wasm",
            modality: MorphicModality::PhysicalSensor,
            modality_label: "bytecode_module",
            label: format!("wasm:{sec_name}"),
            summary_text: format!(
                "WebAssembly v1 section '{sec_name}' (id={sec_id}, {sec_len_u32} B) in {path}"
            ),
            byte_start: payload_start as u64,
            byte_end: payload_end as u64,
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: Vec::new(),
            sensor: vec![f32::from(sec_id), sec_len_u32 as f32],
            spatial_xyz: None,
            matter_tags: vec![
                "medium:wasm".to_string(),
                format!("wasm_sec:{sec_name}"),
            ],
        });
        pos = payload_end;
    }
    if out.is_empty() {
        out.push(RawExtractedSpan {
            format: "wasm",
            modality: MorphicModality::PhysicalSensor,
            modality_label: "bytecode_module",
            label: "wasm:header".to_string(),
            summary_text: format!("WebAssembly v1 empty module header (8 B) in {path}"),
            byte_start: 0,
            byte_end: 8,
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: Vec::new(),
            sensor: vec![8.0],
            spatial_xyz: None,
            matter_tags: vec!["medium:wasm".to_string()],
        });
    }
    out
}

// ── 17. ELF (`\x7fELF`) Native Executable, Firmware & Shared Object ────────

fn extract_elf_binary_spans(bytes: &[u8], logical_size: u64, path: &str) -> Vec<RawExtractedSpan> {
    if bytes.len() < 52 || !bytes.starts_with(b"\x7fELF") {
        return Vec::new();
    }
    let is_64 = bytes[4] == 2;
    let le = bytes[5] != 2;
    if is_64 && bytes.len() < 64 {
        return Vec::new();
    }
    let rd16 = |off: usize| -> u16 {
        if le {
            u16::from_le_bytes([bytes[off], bytes[off + 1]])
        } else {
            u16::from_be_bytes([bytes[off], bytes[off + 1]])
        }
    };
    let rd32 = |off: usize| -> u32 {
        if le {
            u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
        } else {
            u32::from_be_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
        }
    };
    let rd64 = |off: usize| -> u64 {
        let mut a = [0u8; 8];
        a.copy_from_slice(&bytes[off..off + 8]);
        if le {
            u64::from_le_bytes(a)
        } else {
            u64::from_be_bytes(a)
        }
    };

    let e_type = rd16(16);
    let e_machine = rd16(18);
    let isa = match e_machine {
        0x3E => "x86_64",
        0xB7 => "aarch64",
        0xF3 => "riscv",
        0x28 => "arm",
        0x03 => "x86",
        other => {
            let _ = other;
            "other_isa"
        }
    };
    let elf_kind = match e_type {
        1 => "relocatable",
        2 => "executable",
        3 => "shared_object_pie",
        4 => "core_dump",
        _ => "elf_binary",
    };
    let (phoff, phent, phnum, shoff, shent, shnum, hdr_len) = if is_64 {
        (
            rd64(32),
            u64::from(rd16(54)),
            u64::from(rd16(56)),
            rd64(40),
            u64::from(rd16(58)),
            u64::from(rd16(60)),
            64u64,
        )
    } else {
        (
            u64::from(rd32(28)),
            u64::from(rd16(42)),
            u64::from(rd16(44)),
            u64::from(rd32(32)),
            u64::from(rd16(46)),
            u64::from(rd16(48)),
            52u64,
        )
    };
    let bits = if is_64 { 64 } else { 32 };
    let mut out = vec![RawExtractedSpan {
        format: "elf",
        modality: MorphicModality::PhysicalSensor,
        modality_label: "native_executable",
        label: format!("elf:{isa}:{elf_kind}"),
        summary_text: format!(
            "ELF{bits} ({isa}, {elf_kind}, phnum={phnum}, shnum={shnum}) header in {path}"
        ),
        byte_start: 0,
        byte_end: hdr_len.min(logical_size),
        t_start_ms: 0,
        t_end_ms: 0,
        media_duration_ms: 0,
        spectral: Vec::new(),
        visual: Vec::new(),
        sensor: vec![
            bits as f32,
            f32::from(e_machine),
            phnum as f32,
            shnum as f32,
        ],
        spatial_xyz: None,
        matter_tags: vec![
            "medium:elf".to_string(),
            format!("isa:{isa}"),
            format!("elf_type:{elf_kind}"),
        ],
    }];
    if phoff > 0 && phnum > 0 && phent > 0 && phoff < logical_size {
        let phend = phoff.saturating_add(phnum.saturating_mul(phent)).min(logical_size);
        out.push(RawExtractedSpan {
            format: "elf",
            modality: MorphicModality::PhysicalSensor,
            modality_label: "native_executable",
            label: "elf:program_headers".to_string(),
            summary_text: format!(
                "ELF{bits} ({isa}) program header table ({phnum} segments) in {path}"
            ),
            byte_start: phoff,
            byte_end: phend,
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: Vec::new(),
            sensor: vec![phnum as f32, phent as f32],
            spatial_xyz: None,
            matter_tags: vec!["medium:elf".to_string(), format!("isa:{isa}")],
        });
    }
    if shoff > 0 && shnum > 0 && shent > 0 && shoff < logical_size {
        let shend = shoff.saturating_add(shnum.saturating_mul(shent)).min(logical_size);
        out.push(RawExtractedSpan {
            format: "elf",
            modality: MorphicModality::PhysicalSensor,
            modality_label: "native_executable",
            label: "elf:section_headers".to_string(),
            summary_text: format!(
                "ELF{bits} ({isa}) section header table ({shnum} sections) in {path}"
            ),
            byte_start: shoff,
            byte_end: shend,
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: Vec::new(),
            sensor: vec![shnum as f32, shent as f32],
            spatial_xyz: None,
            matter_tags: vec!["medium:elf".to_string(), format!("isa:{isa}")],
        });
    }
    out
}

// ── 18. NumPy `.npy` (`\x93NUMPY`) Scientific NDArray Tensor ────────────────

fn parse_npy_header_field<'a>(hdr: &'a str, key: &str) -> Option<&'a str> {
    let idx = hdr.find(key)?;
    let rest = hdr[idx + key.len()..].trim_start();
    let rest = rest.strip_prefix(':')?.trim_start();
    Some(rest)
}

fn extract_numpy_npy_sparse(
    world_rt: &WorldRuntime,
    world: &str,
    path: &str,
) -> Result<Vec<RawExtractedSpan>, QueryErrorResponse> {
    let Some((hdr_buf, total_bytes)) = world_rt.read_effective_range(world, path, 0, 65_536)?
    else {
        return Ok(Vec::new());
    };
    if hdr_buf.len() < 10 || &hdr_buf[0..6] != b"\x93NUMPY" {
        return Ok(Vec::new());
    }
    let major = hdr_buf[6];
    let minor = hdr_buf[7];
    let (hdr_len, prefix_len) = match major {
        1 => (u16::from_le_bytes([hdr_buf[8], hdr_buf[9]]) as usize, 10usize),
        2 | 3 if hdr_buf.len() >= 12 => (
            u32::from_le_bytes([hdr_buf[8], hdr_buf[9], hdr_buf[10], hdr_buf[11]]) as usize,
            12usize,
        ),
        _ => return Ok(Vec::new()),
    };
    let data_offset = prefix_len.saturating_add(hdr_len);
    if data_offset > hdr_buf.len() || (data_offset as u64) > total_bytes {
        return Ok(Vec::new());
    }
    let dict_str = String::from_utf8_lossy(&hdr_buf[prefix_len..data_offset]);
    let descr = parse_npy_header_field(&dict_str, "'descr'")
        .or_else(|| parse_npy_header_field(&dict_str, "\"descr\""))
        .and_then(|s| {
            let q = s.chars().next()?;
            if q == '\'' || q == '"' {
                let inner = &s[1..];
                let end = inner.find(q)?;
                Some(&inner[..end])
            } else {
                None
            }
        })
        .unwrap_or("<f4")
        .to_string();
    let fortran_order = parse_npy_header_field(&dict_str, "'fortran_order'")
        .or_else(|| parse_npy_header_field(&dict_str, "\"fortran_order\""))
        .is_some_and(|s| s.starts_with("True"));
    let mut shape: Vec<u64> = Vec::new();
    if let Some(sh_rest) = parse_npy_header_field(&dict_str, "'shape'")
        .or_else(|| parse_npy_header_field(&dict_str, "\"shape\""))
        && let Some(lp) = sh_rest.find('(')
        && let Some(rp) = sh_rest[lp + 1..].find(')')
    {
        for part in sh_rest[lp + 1..lp + 1 + rp].split(',') {
            let trimmed = part.trim();
            if !trimmed.is_empty()
                && let Ok(d) = trimmed.parse::<u64>()
            {
                shape.push(d);
            }
        }
    }
    let numel: u64 = if shape.is_empty() {
        1
    } else {
        shape.iter().copied().fold(1u64, u64::saturating_mul)
    };
    let shape_str = if shape.is_empty() {
        "scalar".to_string()
    } else {
        shape
            .iter()
            .map(u64::to_string)
            .collect::<Vec<_>>()
            .join("x")
    };
    let mut rms = 0.0f32;
    if (descr == "<f4" || descr == "|f4" || descr == "f4")
        && (data_offset as u64) < total_bytes
        && let Ok(Some((probe, _))) =
            world_rt.read_effective_range(world, path, data_offset as u64, 128)
    {
        let mut acc = 0.0f64;
        let mut cnt = 0usize;
        for ch in probe.chunks_exact(4) {
            let v = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
            if v.is_finite() {
                acc += f64::from(v * v);
                cnt += 1;
            }
        }
        if cnt > 0 {
            rms = (acc / (cnt as f64)).sqrt() as f32;
        }
    }

    let mut out = vec![RawExtractedSpan {
        format: "numpy_npy",
        modality: MorphicModality::PhysicalSensor,
        modality_label: "scientific_ndarray",
        label: "npy:header".to_string(),
        summary_text: format!(
            "NumPy v{major}.{minor} header descr={descr} shape=[{shape_str}] fortran_order={fortran_order} ({data_offset} B) in {path}"
        ),
        byte_start: 0,
        byte_end: data_offset as u64,
        t_start_ms: 0,
        t_end_ms: 0,
        media_duration_ms: 0,
        spectral: Vec::new(),
        visual: Vec::new(),
        sensor: vec![major as f32, shape.len() as f32, (numel as f32).ln_1p()],
        spatial_xyz: None,
        matter_tags: vec![
            "medium:numpy_npy".to_string(),
            format!("dtype:{descr}"),
            format!("shape:{shape_str}"),
        ],
    }];
    if (data_offset as u64) < total_bytes {
        let payload_len = total_bytes - data_offset as u64;
        out.push(RawExtractedSpan {
            format: "numpy_npy",
            modality: MorphicModality::PhysicalSensor,
            modality_label: "scientific_ndarray",
            label: format!("npy:ndarray:{shape_str}"),
            summary_text: format!(
                "NumPy NDArray payload descr={descr} shape=[{shape_str}] elems={numel} bytes={payload_len} in {path}"
            ),
            byte_start: data_offset as u64,
            byte_end: total_bytes,
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: Vec::new(),
            sensor: vec![
                (numel as f32).ln_1p(),
                shape.len() as f32,
                (payload_len as f32).ln_1p(),
                rms,
            ],
            spatial_xyz: None,
            matter_tags: vec![
                "medium:numpy_npy".to_string(),
                format!("dtype:{descr}"),
                format!("shape:{shape_str}"),
            ],
        });
    }
    Ok(out)
}

// ── 19. NASA/IAU `.fits` (`SIMPLE  =`) Astrophysics & Observational HDU ─────

fn extract_fits_astro_sparse(
    world_rt: &WorldRuntime,
    world: &str,
    path: &str,
) -> Result<Vec<RawExtractedSpan>, QueryErrorResponse> {
    let Some((hdr, total_bytes)) = world_rt.read_effective_range(world, path, 0, 115_200)? else {
        return Ok(Vec::new());
    };
    if hdr.len() < 80 || !hdr.starts_with(b"SIMPLE  =") {
        return Ok(Vec::new());
    }
    let mut bitpix: i64 = 0;
    let mut naxis: usize = 0;
    let mut axes: Vec<u64> = Vec::new();
    let mut object_name = String::new();
    let mut telescop = String::new();
    let mut end_card_idx: Option<usize> = None;

    for (ci, card) in hdr.chunks_exact(80).enumerate() {
        let line = String::from_utf8_lossy(card);
        let key = line.get(..8).unwrap_or("").trim();
        if key == "END" {
            end_card_idx = Some(ci);
            break;
        }
        if let Some(eq_rest) = line.get(8..).and_then(|s| s.strip_prefix("= ")) {
            let val_part = eq_rest.split('/').next().unwrap_or("").trim();
            if key == "BITPIX" {
                bitpix = val_part.parse::<i64>().unwrap_or(0);
            } else if key == "NAXIS" {
                naxis = val_part.parse::<usize>().unwrap_or(0).min(16);
                axes.resize(naxis, 0);
            } else if let Some(ax_num) = key.strip_prefix("NAXIS")
                && let Ok(idx1) = ax_num.parse::<usize>()
                && idx1 >= 1
                && idx1 <= 16
            {
                if axes.len() < idx1 {
                    axes.resize(idx1, 0);
                }
                axes[idx1 - 1] = val_part.parse::<u64>().unwrap_or(0);
            } else if key == "OBJECT" {
                object_name = val_part.trim_matches('\'').trim().to_string();
            } else if key == "TELESCOP" {
                telescop = val_part.trim_matches('\'').trim().to_string();
            }
        }
    }

    let cards_used = end_card_idx.map_or(36, |i| i + 1);
    let raw_hdr_bytes = (cards_used as u64).saturating_mul(80);
    let hdr_end = raw_hdr_bytes.div_ceil(2880).saturating_mul(2880).min(total_bytes);
    let axes_str = if axes.is_empty() {
        "0".to_string()
    } else {
        axes.iter()
            .map(u64::to_string)
            .collect::<Vec<_>>()
            .join("x")
    };
    let elem_bytes = (bitpix.unsigned_abs() / 8).max(1);
    let numel = if axes.is_empty() {
        0u64
    } else {
        axes.iter().copied().fold(1u64, u64::saturating_mul)
    };
    let raw_data_bytes = numel.saturating_mul(elem_bytes);

    let mut tags = vec![
        "medium:fits_astro".to_string(),
        format!("bitpix:{bitpix}"),
        format!("axes:{axes_str}"),
    ];
    if !telescop.is_empty() {
        tags.push(format!("telescope:{telescop}"));
    }
    let obj_tag = if object_name.is_empty() {
        "primary_hdu"
    } else {
        object_name.as_str()
    };

    let mut out = vec![RawExtractedSpan {
        format: "fits_astro",
        modality: MorphicModality::PhysicalSensor,
        modality_label: "astrophysics_hdu",
        label: format!("fits:hdu0_header:{obj_tag}"),
        summary_text: format!(
            "FITS Primary HDU header BITPIX={bitpix} NAXIS={naxis} axes=[{axes_str}] object='{obj_tag}' ({hdr_end} B) in {path}"
        ),
        byte_start: 0,
        byte_end: hdr_end,
        t_start_ms: 0,
        t_end_ms: 0,
        media_duration_ms: 0,
        spectral: Vec::new(),
        visual: Vec::new(),
        sensor: vec![bitpix as f32, naxis as f32, (numel as f32).ln_1p()],
        spatial_xyz: None,
        matter_tags: tags.clone(),
    }];

    if hdr_end < total_bytes && raw_data_bytes > 0 {
        let data_end = hdr_end.saturating_add(raw_data_bytes).min(total_bytes);
        out.push(RawExtractedSpan {
            format: "fits_astro",
            modality: MorphicModality::PhysicalSensor,
            modality_label: "astrophysics_hdu",
            label: format!("fits:hdu0_data:{axes_str}"),
            summary_text: format!(
                "FITS Primary Array BITPIX={bitpix} axes=[{axes_str}] elems={numel} ({} B) in {path}",
                data_end - hdr_end
            ),
            byte_start: hdr_end,
            byte_end: data_end,
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: Vec::new(),
            sensor: vec![bitpix as f32, (numel as f32).ln_1p(), ((data_end - hdr_end) as f32).ln_1p()],
            spatial_xyz: None,
            matter_tags: tags,
        });
    }
    Ok(out)
}

// ── 20. NIfTI-1 `.nii` (`n+1\0` / `ni1\0`) 3D/4D Neuroimaging MRI Volume ────

fn extract_nifti1_neuro_sparse(
    world_rt: &WorldRuntime,
    world: &str,
    path: &str,
) -> Result<Vec<RawExtractedSpan>, QueryErrorResponse> {
    let Some((hdr, total_bytes)) = world_rt.read_effective_range(world, path, 0, 1024)? else {
        return Ok(Vec::new());
    };
    if hdr.len() < 348 || (&hdr[344..348] != b"n+1\0" && &hdr[344..348] != b"ni1\0") {
        return Ok(Vec::new());
    }
    let sizeof_le = i32::from_le_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]);
    let sizeof_be = i32::from_be_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]);
    let le = if sizeof_le == 348 {
        true
    } else if sizeof_be == 348 {
        false
    } else {
        return Ok(Vec::new());
    };
    let rd16 = |off: usize| -> i16 {
        if le {
            i16::from_le_bytes([hdr[off], hdr[off + 1]])
        } else {
            i16::from_be_bytes([hdr[off], hdr[off + 1]])
        }
    };
    let rdf32 = |off: usize| -> f32 {
        let b = [hdr[off], hdr[off + 1], hdr[off + 2], hdr[off + 3]];
        if le {
            f32::from_le_bytes(b)
        } else {
            f32::from_be_bytes(b)
        }
    };

    let ndim = rd16(40).clamp(1, 7) as usize;
    let mut dims = Vec::with_capacity(ndim);
    let mut voxels = 1u64;
    for i in 1..=ndim {
        let d = rd16(40 + i * 2).max(1) as u64;
        dims.push(d);
        voxels = voxels.saturating_mul(d);
    }
    let datatype = rd16(70);
    let bitpix = rd16(72).max(8) as u64;
    let dx = rdf32(80).abs().max(0.001);
    let dy = rdf32(84).abs().max(0.001);
    let dz = rdf32(88).abs().max(0.001);
    let vox_off_raw = rdf32(108);
    let vox_offset = if vox_off_raw.is_finite() && vox_off_raw >= 348.0 {
        (vox_off_raw as u64).min(total_bytes)
    } else {
        352u64.min(total_bytes)
    };
    let nx = dims.first().copied().unwrap_or(1) as f32;
    let ny = dims.get(1).copied().unwrap_or(1) as f32;
    let nz = dims.get(2).copied().unwrap_or(1) as f32;
    let center_mm = [nx * dx * 0.5, ny * dy * 0.5, nz * dz * 0.5];
    let dims_str = dims
        .iter()
        .map(u64::to_string)
        .collect::<Vec<_>>()
        .join("x");
    let dt_name = match datatype {
        2 => "uint8",
        4 => "int16",
        8 => "int32",
        16 => "float32",
        64 => "float64",
        512 => "uint16",
        _ => "nifti_vox",
    };

    let mut out = vec![RawExtractedSpan {
        format: "nifti1_neuro",
        modality: MorphicModality::PhysicalSensor,
        modality_label: "neuroimaging_volume",
        label: "nifti:header".to_string(),
        summary_text: format!(
            "NIfTI-1 neuroimaging header dims=[{dims_str}] dtype={dt_name} ({bitpix}-bit) pixdim_mm=[{dx:.2},{dy:.2},{dz:.2}] in {path}"
        ),
        byte_start: 0,
        byte_end: 348,
        t_start_ms: 0,
        t_end_ms: 0,
        media_duration_ms: 0,
        spectral: Vec::new(),
        visual: Vec::new(),
        sensor: vec![ndim as f32, bitpix as f32, dx, dy, dz],
        spatial_xyz: Some(center_mm),
        matter_tags: vec![
            "medium:nifti1_neuro".to_string(),
            format!("dtype:{dt_name}"),
            format!("dims:{dims_str}"),
        ],
    }];

    if vox_offset < total_bytes {
        out.push(RawExtractedSpan {
            format: "nifti1_neuro",
            modality: MorphicModality::PhysicalSensor,
            modality_label: "neuroimaging_volume",
            label: format!("nifti:voxels:{dims_str}"),
            summary_text: format!(
                "NIfTI-1 3D/4D voxel volume dims=[{dims_str}] voxels={voxels} dtype={dt_name} ({} B) in {path}",
                total_bytes - vox_offset
            ),
            byte_start: vox_offset,
            byte_end: total_bytes,
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: Vec::new(),
            sensor: vec![(voxels as f32).ln_1p(), dx, dy, dz],
            spatial_xyz: Some(center_mm),
            matter_tags: vec![
                "medium:nifti1_neuro".to_string(),
                format!("dtype:{dt_name}"),
                format!("dims:{dims_str}"),
            ],
        });
    }
    Ok(out)
}

// ── 21. DICOM `.dcm` (`128B` + `DICM`) Clinical Radiology Imaging ───────────

fn is_dicom_long_explicit_vr(vr: &[u8; 2]) -> bool {
    matches!(
        vr,
        b"OB" | b"OD" | b"OF" | b"OL" | b"OV" | b"OW" | b"SQ" | b"SV" | b"UC" | b"UN" | b"UR"
            | b"UT" | b"UV"
    )
}

fn extract_dicom_medical_sparse(
    world_rt: &WorldRuntime,
    world: &str,
    path: &str,
) -> Result<Vec<RawExtractedSpan>, QueryErrorResponse> {
    let Some((buf, total_bytes)) = world_rt.read_effective_range(world, path, 0, 262_144)? else {
        return Ok(Vec::new());
    };
    if buf.len() < 132 || &buf[128..132] != b"DICM" {
        return Ok(Vec::new());
    }
    let mut pos = 132usize;
    let mut modality_code = "OT".to_string();
    let mut rows: u16 = 0;
    let mut cols: u16 = 0;
    let mut bits_alloc: u16 = 16;
    let mut pixel_data_span: Option<(u64, u64)> = None;

    for _ in 0..4096 {
        if pos + 8 > buf.len() {
            break;
        }
        let group = u16::from_le_bytes([buf[pos], buf[pos + 1]]);
        let elem = u16::from_le_bytes([buf[pos + 2], buf[pos + 3]]);
        let vr_cand = [buf[pos + 4], buf[pos + 5]];
        let explicit_vr = vr_cand[0].is_ascii_uppercase() && vr_cand[1].is_ascii_uppercase();
        let (val_off, val_len) = if explicit_vr {
            if is_dicom_long_explicit_vr(&vr_cand) {
                if pos + 12 > buf.len() {
                    break;
                }
                let vl = u32::from_le_bytes([
                    buf[pos + 8],
                    buf[pos + 9],
                    buf[pos + 10],
                    buf[pos + 11],
                ]) as usize;
                (pos + 12, vl)
            } else {
                let vl = u16::from_le_bytes([buf[pos + 6], buf[pos + 7]]) as usize;
                (pos + 8, vl)
            }
        } else {
            let vl =
                u32::from_le_bytes([buf[pos + 4], buf[pos + 5], buf[pos + 6], buf[pos + 7]])
                    as usize;
            (pos + 8, vl)
        };

        if (group, elem) == (0x7FE0, 0x0010) {
            let p_start = val_off as u64;
            let p_end = if val_len == 0xFFFF_FFFF {
                total_bytes
            } else {
                p_start.saturating_add(val_len as u64).min(total_bytes)
            };
            pixel_data_span = Some((p_start, p_end));
            break;
        }
        if val_len == 0xFFFF_FFFF || val_off.saturating_add(val_len) > buf.len() {
            break;
        }
        let vslice = &buf[val_off..val_off + val_len];
        match (group, elem) {
            (0x0008, 0x0060) => {
                let s = String::from_utf8_lossy(vslice)
                    .trim_matches([' ', '\0'])
                    .to_string();
                if !s.is_empty() {
                    modality_code = s;
                }
            }
            (0x0028, 0x0010) if vslice.len() >= 2 => {
                rows = u16::from_le_bytes([vslice[0], vslice[1]]);
            }
            (0x0028, 0x0011) if vslice.len() >= 2 => {
                cols = u16::from_le_bytes([vslice[0], vslice[1]]);
            }
            (0x0028, 0x0100) if vslice.len() >= 2 => {
                bits_alloc = u16::from_le_bytes([vslice[0], vslice[1]]);
            }
            _ => {}
        }
        pos = val_off + val_len;
    }

    let meta_end = pixel_data_span
        .map_or((pos as u64).min(total_bytes), |(ps, _)| ps.min(total_bytes))
        .max(132);
    let mut out = vec![RawExtractedSpan {
        format: "dicom_medical",
        modality: MorphicModality::Image,
        modality_label: "medical_imaging",
        label: format!("dicom:metadata:{modality_code}"),
        summary_text: format!(
            "DICOM Part-10 metadata modality={modality_code} {cols}x{rows} {bits_alloc}-bit ({meta_end} B) in {path}"
        ),
        byte_start: 0,
        byte_end: meta_end,
        t_start_ms: 0,
        t_end_ms: 0,
        media_duration_ms: 0,
        spectral: Vec::new(),
        visual: vec![f32::from(cols), f32::from(rows), f32::from(bits_alloc)],
        sensor: Vec::new(),
        spatial_xyz: None,
        matter_tags: vec![
            "medium:dicom_medical".to_string(),
            format!("dicom_modality:{modality_code}"),
            format!("dims:{cols}x{rows}"),
        ],
    }];
    if let Some((p_start, p_end)) = pixel_data_span
        && p_end > p_start
    {
        out.push(RawExtractedSpan {
            format: "dicom_medical",
            modality: MorphicModality::Image,
            modality_label: "medical_imaging",
            label: format!("dicom:pixel_data:{modality_code}:{cols}x{rows}"),
            summary_text: format!(
                "DICOM (7FE0,0010) PixelData modality={modality_code} {cols}x{rows} {bits_alloc}-bit ({} B) in {path}",
                p_end - p_start
            ),
            byte_start: p_start,
            byte_end: p_end,
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: vec![
                f32::from(cols),
                f32::from(rows),
                ((p_end - p_start) as f32).ln_1p(),
            ],
            sensor: Vec::new(),
            spatial_xyz: None,
            matter_tags: vec![
                "medium:dicom_medical".to_string(),
                format!("dicom_modality:{modality_code}"),
            ],
        });
    }
    Ok(out)
}

// ── 22. Calma `GDSII` `.gds` / `.gds2` Semiconductor VLSI & Photonics EDA ───

fn extract_gdsii_vlsi_spans(
    bytes: &[u8],
    logical_size: u64,
    path: &str,
    max_spans: usize,
) -> Vec<RawExtractedSpan> {
    if bytes.len() < 6 {
        return Vec::new();
    }
    let first_len = u16::from_be_bytes([bytes[0], bytes[1]]) as usize;
    if first_len < 4 || bytes[2] != 0x00 || bytes[3] != 0x02 {
        return Vec::new();
    }
    let mut lib_name = "chip_lib".to_string();
    let mut out = Vec::new();
    let mut pos = 0usize;
    let mut cur_cell_start: Option<usize> = None;
    let mut cur_cell_name = String::new();
    let mut cur_min_x = i32::MAX;
    let mut cur_max_x = i32::MIN;
    let mut cur_min_y = i32::MAX;
    let mut cur_max_y = i32::MIN;
    let mut cur_layer: i16 = 0;
    let mut poly_count = 0usize;

    while pos + 4 <= bytes.len() && out.len() < max_spans {
        let rlen = u16::from_be_bytes([bytes[pos], bytes[pos + 1]]) as usize;
        if rlen < 4 || pos + rlen > bytes.len() {
            break;
        }
        let rtype = bytes[pos + 2];
        let payload = &bytes[pos + 4..pos + rlen];
        match rtype {
            0x02 => {
                let s = String::from_utf8_lossy(payload)
                    .trim_matches('\0')
                    .trim()
                    .to_string();
                if !s.is_empty() {
                    lib_name = s;
                }
            }
            0x05 => {
                cur_cell_start = Some(pos);
                cur_cell_name.clear();
                cur_min_x = i32::MAX;
                cur_max_x = i32::MIN;
                cur_min_y = i32::MAX;
                cur_max_y = i32::MIN;
                cur_layer = 0;
                poly_count = 0;
            }
            0x06 => {
                cur_cell_name = String::from_utf8_lossy(payload)
                    .trim_matches('\0')
                    .trim()
                    .to_string();
            }
            0x08 | 0x09 | 0x0A => {
                poly_count += 1;
            }
            0x0D if payload.len() >= 2 => {
                cur_layer = i16::from_be_bytes([payload[0], payload[1]]);
            }
            0x10 => {
                for xy in payload.chunks_exact(8) {
                    let x = i32::from_be_bytes([xy[0], xy[1], xy[2], xy[3]]);
                    let y = i32::from_be_bytes([xy[4], xy[5], xy[6], xy[7]]);
                    cur_min_x = cur_min_x.min(x);
                    cur_max_x = cur_max_x.max(x);
                    cur_min_y = cur_min_y.min(y);
                    cur_max_y = cur_max_y.max(y);
                }
            }
            0x07 => {
                if let Some(cstart) = cur_cell_start.take() {
                    let cend = (pos + rlen) as u64;
                    let cname = if cur_cell_name.is_empty() {
                        format!("cell_{}", out.len())
                    } else {
                        cur_cell_name.clone()
                    };
                    let xyz = if cur_min_x <= cur_max_x && cur_min_y <= cur_max_y {
                        Some([
                            ((cur_min_x as f64 + cur_max_x as f64) * 0.5e-3) as f32,
                            ((cur_min_y as f64 + cur_max_y as f64) * 0.5e-3) as f32,
                            f32::from(cur_layer),
                        ])
                    } else {
                        None
                    };
                    out.push(RawExtractedSpan {
                        format: "gdsii_vlsi",
                        modality: MorphicModality::PhysicalSensor,
                        modality_label: "vlsi_layout_cell",
                        label: format!("gdsii:{lib_name}:{cname}"),
                        summary_text: format!(
                            "GDSII VLSI layout cell '{cname}' in library '{lib_name}' elements={poly_count} layer={cur_layer} ({} B) in {path}",
                            cend - cstart as u64
                        ),
                        byte_start: cstart as u64,
                        byte_end: cend.min(logical_size),
                        t_start_ms: 0,
                        t_end_ms: 0,
                        media_duration_ms: 0,
                        spectral: Vec::new(),
                        visual: Vec::new(),
                        sensor: vec![poly_count as f32, f32::from(cur_layer), (cend - cstart as u64) as f32],
                        spatial_xyz: xyz,
                        matter_tags: vec![
                            "medium:gdsii_vlsi".to_string(),
                            format!("gds_lib:{lib_name}"),
                            format!("gds_cell:{cname}"),
                        ],
                    });
                }
            }
            0x04 => break, // ENDLIB
            _ => {}
        }
        pos += rlen;
    }

    if out.is_empty() {
        out.push(RawExtractedSpan {
            format: "gdsii_vlsi",
            modality: MorphicModality::PhysicalSensor,
            modality_label: "vlsi_layout_cell",
            label: format!("gdsii:{lib_name}:stream"),
            summary_text: format!(
                "GDSII VLSI stream header library='{lib_name}' ({logical_size} B) in {path}"
            ),
            byte_start: 0,
            byte_end: logical_size,
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: Vec::new(),
            sensor: vec![logical_size as f32],
            spatial_xyz: None,
            matter_tags: vec!["medium:gdsii_vlsi".to_string(), format!("gds_lib:{lib_name}")],
        });
    }
    out
}

// ── 23. ISO/IEC 10918 `.jpg` / `.jpeg` (`\xFF\xD8\xFF`) JFIF / Exif Image ───

fn extract_jpeg_exif_spans(bytes: &[u8], logical_size: u64, path: &str) -> Vec<RawExtractedSpan> {
    if bytes.len() < 4 || !bytes.starts_with(b"\xff\xd8\xff") {
        return Vec::new();
    }
    let mut pos = 2usize;
    let mut width: u16 = 0;
    let mut height: u16 = 0;
    let mut comps: u8 = 0;
    let mut bits: u8 = 8;
    let mut coding = "baseline_dct";
    let mut has_exif = false;
    let mut sos_data_off: Option<usize> = None;

    while pos + 4 <= bytes.len() {
        if bytes[pos] != 0xFF {
            pos += 1;
            continue;
        }
        while pos < bytes.len() && bytes[pos] == 0xFF {
            pos += 1;
        }
        if pos >= bytes.len() {
            break;
        }
        let marker = bytes[pos];
        pos += 1;
        if marker == 0xD9 || marker == 0x00 || (0xD0..=0xD7).contains(&marker) {
            continue;
        }
        if pos + 2 > bytes.len() {
            break;
        }
        let seg_len = u16::from_be_bytes([bytes[pos], bytes[pos + 1]]) as usize;
        if seg_len < 2 || pos + seg_len > bytes.len() {
            break;
        }
        let payload = &bytes[pos + 2..pos + seg_len];
        match marker {
            0xE1 if payload.starts_with(b"Exif\0\0") => {
                has_exif = true;
            }
            0xC0 | 0xC1 | 0xC2 if payload.len() >= 6 => {
                if marker == 0xC2 {
                    coding = "progressive_dct";
                }
                bits = payload[0];
                height = u16::from_be_bytes([payload[1], payload[2]]);
                width = u16::from_be_bytes([payload[3], payload[4]]);
                comps = payload[5];
            }
            0xDA => {
                sos_data_off = Some(pos + seg_len);
                break;
            }
            _ => {}
        }
        pos += seg_len;
    }

    let hdr_end = sos_data_off.map_or(logical_size.min(bytes.len() as u64), |o| o as u64);
    let mut tags = vec![
        "medium:jpeg_exif".to_string(),
        format!("coding:{coding}"),
        format!("dims:{width}x{height}"),
    ];
    if has_exif {
        tags.push("exif:present".to_string());
    }
    let mut out = vec![RawExtractedSpan {
        format: "jpeg_exif",
        modality: MorphicModality::Image,
        modality_label: "image_frame",
        label: format!("jpeg:headers:{width}x{height}"),
        summary_text: format!(
            "JPEG ({coding}, exif={has_exif}) frame header {width}x{height}x{comps} ({bits}-bit, {hdr_end} B) in {path}"
        ),
        byte_start: 0,
        byte_end: hdr_end,
        t_start_ms: 0,
        t_end_ms: 0,
        media_duration_ms: 0,
        spectral: Vec::new(),
        visual: vec![f32::from(width), f32::from(height), f32::from(comps)],
        sensor: Vec::new(),
        spatial_xyz: None,
        matter_tags: tags.clone(),
    }];
    if let Some(scan_off) = sos_data_off
        && (scan_off as u64) < logical_size
    {
        out.push(RawExtractedSpan {
            format: "jpeg_exif",
            modality: MorphicModality::Image,
            modality_label: "image_frame",
            label: format!("jpeg:entropy_scan:{width}x{height}"),
            summary_text: format!(
                "JPEG Huffman/arithmetic entropy scan {width}x{height} ({} B) in {path}",
                logical_size - scan_off as u64
            ),
            byte_start: scan_off as u64,
            byte_end: logical_size,
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: vec![
                f32::from(width),
                f32::from(height),
                ((logical_size - scan_off as u64) as f32).ln_1p(),
            ],
            sensor: Vec::new(),
            spatial_xyz: None,
            matter_tags: tags,
        });
    }
    out
}

// ── 24. POSIX `ustar` `.tar` OCI Container Layer & WebDataset Shard ─────────

fn parse_tar_octal_or_bin(field: &[u8]) -> Option<u64> {
    if field.is_empty() {
        return None;
    }
    if (field[0] & 0x80) != 0 {
        // GNU/STAR base-256 big-endian binary size extension
        let mut acc = 0u64;
        for &b in &field[1..] {
            acc = acc.checked_shl(8)?.saturating_add(u64::from(b));
        }
        return Some(acc);
    }
    let s = String::from_utf8_lossy(field);
    let trimmed = s.trim_matches([' ', '\0']);
    if trimmed.is_empty() {
        return Some(0);
    }
    u64::from_str_radix(trimmed, 8).ok()
}

fn extract_tar_posix_sparse(
    world_rt: &WorldRuntime,
    world: &str,
    path: &str,
    max_spans: usize,
) -> Result<Vec<RawExtractedSpan>, QueryErrorResponse> {
    let mut out = Vec::new();
    let mut off = 0u64;
    for _ in 0..max_spans.saturating_mul(2).max(16) {
        if out.len() >= max_spans {
            break;
        }
        let Some((hdr, total_bytes)) = world_rt.read_effective_range(world, path, off, 512)? else {
            break;
        };
        if hdr.len() < 512 || off >= total_bytes {
            break;
        }
        if hdr.iter().all(|&b| b == 0) {
            break;
        }
        let has_ustar = &hdr[257..262] == b"ustar";
        if !has_ustar {
            // Verify standard 512-byte unsigned header checksum when `ustar` magic is absent (v7 tar)
            let Some(stored_chk) = parse_tar_octal_or_bin(&hdr[148..156]) else {
                break;
            };
            let mut calc_chk = 0u64;
            for (i, &b) in hdr[..512].iter().enumerate() {
                calc_chk += if (148..156).contains(&i) {
                    32
                } else {
                    u64::from(b)
                };
            }
            if calc_chk != stored_chk {
                break;
            }
        }

        let Some(member_size) = parse_tar_octal_or_bin(&hdr[124..136]) else {
            break;
        };
        let name_part = String::from_utf8_lossy(&hdr[0..100])
            .trim_matches('\0')
            .to_string();
        let prefix_part = String::from_utf8_lossy(&hdr[345..500])
            .trim_matches('\0')
            .to_string();
        let full_name = if prefix_part.is_empty() {
            name_part
        } else {
            format!("{prefix_part}/{name_part}")
        };
        let typeflag = hdr[156];
        let data_start = off.saturating_add(512);
        let data_end = data_start.saturating_add(member_size).min(total_bytes);

        if (typeflag == 0 || typeflag == b'0') && !full_name.is_empty() && data_end >= data_start {
            let span_start = if member_size > 0 { data_start } else { off };
            let span_end = if member_size > 0 {
                data_end
            } else {
                data_start.min(total_bytes)
            };
            out.push(RawExtractedSpan {
                format: "tar_posix",
                modality: MorphicModality::PhysicalSensor,
                modality_label: "archive_member",
                label: format!("tar:{full_name}"),
                summary_text: format!(
                    "POSIX tar member '{full_name}' ({member_size} B uncompressed, zero-extract HTTP 206 slice) in {path}"
                ),
                byte_start: span_start,
                byte_end: span_end,
                t_start_ms: 0,
                t_end_ms: 0,
                media_duration_ms: 0,
                spectral: Vec::new(),
                visual: Vec::new(),
                sensor: vec![(member_size as f32).ln_1p()],
                spatial_xyz: None,
                matter_tags: vec![
                    "medium:tar_posix".to_string(),
                    format!("tar_member:{full_name}"),
                ],
            });
        }

        let padded = member_size.div_ceil(512).saturating_mul(512);
        let Some(next_off) = data_start.checked_add(padded) else {
            break;
        };
        if next_off <= off || next_off >= total_bytes {
            break;
        }
        off = next_off;
    }
    Ok(out)
}

// ── 28. Apple Mach-O 64 / 32 & Universal Fat Binary (`.macho`, `.dylib`, `.bundle`) ──

fn is_macho_magic(bytes: &[u8]) -> bool {
    if bytes.len() < 8 {
        return false;
    }
    let m = u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    match m {
        // MH_MAGIC_64 / MH_CIGAM_64 / MH_MAGIC / MH_CIGAM
        0xFEED_FACF | 0xCFFA_EDFE | 0xFEED_FACE | 0xCEFA_EDFE => true,
        // FAT_MAGIC / FAT_CIGAM (distinguish from Java `.class` `0xCAFEBABE` via `nfat_arch <= 16`)
        0xCAFE_BABE => {
            let nfat = u32::from_be_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
            (1..=16).contains(&nfat) && bytes.len() >= 8 + (nfat as usize) * 20
        }
        _ => false,
    }
}

fn macho_cputype_name(cputype: u32) -> &'static str {
    match cputype {
        0x0100_000C => "arm64",
        0x0100_0007 => "x86_64",
        12 => "arm",
        7 => "x86",
        _ => "unknown",
    }
}

fn extract_macho_binary_spans(
    bytes: &[u8],
    logical_size: u64,
    path: &str,
    max_spans: usize,
) -> Vec<RawExtractedSpan> {
    if !is_macho_magic(bytes) {
        return Vec::new();
    }
    let magic_be = u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    let mut out = Vec::new();

    if magic_be == 0xCAFE_BABE {
        let nfat = u32::from_be_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;
        out.push(RawExtractedSpan {
            format: "macho_universal",
            modality: MorphicModality::PhysicalSensor,
            modality_label: "native_executable",
            label: format!("macho:fat_header:{nfat}_archs"),
            summary_text: format!(
                "Apple Universal Fat Mach-O header ({nfat} architecture slices) in {path}"
            ),
            byte_start: 0,
            byte_end: (8 + nfat * 20).min(bytes.len()) as u64,
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: Vec::new(),
            sensor: vec![nfat as f32],
            spatial_xyz: None,
            matter_tags: vec![
                "medium:macho_universal".to_string(),
                "container:fat_binary".to_string(),
            ],
        });
        for i in 0..nfat {
            if out.len() >= max_spans {
                break;
            }
            let base = 8 + i * 20;
            if base + 20 > bytes.len() {
                break;
            }
            let cputype = u32::from_be_bytes([
                bytes[base],
                bytes[base + 1],
                bytes[base + 2],
                bytes[base + 3],
            ]);
            let slice_off = u32::from_be_bytes([
                bytes[base + 8],
                bytes[base + 9],
                bytes[base + 10],
                bytes[base + 11],
            ]) as u64;
            let slice_sz = u32::from_be_bytes([
                bytes[base + 12],
                bytes[base + 13],
                bytes[base + 14],
                bytes[base + 15],
            ]) as u64;
            let arch = macho_cputype_name(cputype);
            let end_b = slice_off.saturating_add(slice_sz).min(logical_size);
            if end_b > slice_off {
                out.push(RawExtractedSpan {
                    format: "macho_universal",
                    modality: MorphicModality::PhysicalSensor,
                    modality_label: "native_executable",
                    label: format!("macho:arch:{arch}"),
                    summary_text: format!(
                        "Mach-O Universal slice '{arch}' ({slice_sz} B at offset {slice_off}) in {path}"
                    ),
                    byte_start: slice_off,
                    byte_end: end_b,
                    t_start_ms: 0,
                    t_end_ms: 0,
                    media_duration_ms: 0,
                    spectral: Vec::new(),
                    visual: Vec::new(),
                    sensor: vec![(slice_sz as f32).ln_1p()],
                    spatial_xyz: None,
                    matter_tags: vec![
                        "medium:macho_universal".to_string(),
                        format!("arch:{arch}"),
                    ],
                });
            }
        }
        return out;
    }

    let is_le = matches!(magic_be, 0xCFFA_EDFE | 0xCEFA_EDFE);
    let is_64 = matches!(magic_be, 0xFEED_FACF | 0xCFFA_EDFE);
    let hdr_sz = if is_64 { 32usize } else { 28usize };
    if bytes.len() < hdr_sz {
        return out;
    }
    let rd_u32 = |off: usize| -> u32 {
        let b = [bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]];
        if is_le {
            u32::from_le_bytes(b)
        } else {
            u32::from_be_bytes(b)
        }
    };
    let rd_u64 = |off: usize| -> u64 {
        let mut b = [0u8; 8];
        b.copy_from_slice(&bytes[off..off + 8]);
        if is_le {
            u64::from_le_bytes(b)
        } else {
            u64::from_be_bytes(b)
        }
    };
    let cputype = rd_u32(4);
    let filetype = rd_u32(12);
    let ncmds = rd_u32(16) as usize;
    let sizeofcmds = rd_u32(20) as usize;
    let arch = macho_cputype_name(cputype);
    let hdr_total = hdr_sz.saturating_add(sizeofcmds).min(bytes.len());

    out.push(RawExtractedSpan {
        format: "macho_universal",
        modality: MorphicModality::PhysicalSensor,
        modality_label: "native_executable",
        label: format!("macho:header:{arch}"),
        summary_text: format!(
            "Mach-O {} header (arch={arch}, filetype={filetype}, {ncmds} load commands, {hdr_total} B) in {path}",
            if is_64 { "64-bit" } else { "32-bit" }
        ),
        byte_start: 0,
        byte_end: hdr_total as u64,
        t_start_ms: 0,
        t_end_ms: 0,
        media_duration_ms: 0,
        spectral: Vec::new(),
        visual: Vec::new(),
        sensor: vec![ncmds as f32, filetype as f32],
        spatial_xyz: None,
        matter_tags: vec![
            "medium:macho_universal".to_string(),
            format!("arch:{arch}"),
        ],
    });

    let mut lc_off = hdr_sz;
    for _ in 0..ncmds.min(128) {
        if out.len() >= max_spans || lc_off + 8 > hdr_total {
            break;
        }
        let cmd = rd_u32(lc_off);
        let cmdsize = rd_u32(lc_off + 4) as usize;
        if cmdsize < 8 || lc_off + cmdsize > hdr_total {
            break;
        }
        // LC_SEGMENT_64 = 0x19, LC_SEGMENT = 0x01
        if cmd == 0x19 && cmdsize >= 72 && lc_off + 72 <= bytes.len() {
            let segname = String::from_utf8_lossy(&bytes[lc_off + 8..lc_off + 24])
                .trim_matches('\0')
                .to_string();
            let fileoff = rd_u64(lc_off + 40);
            let filesize = rd_u64(lc_off + 48);
            let end_b = fileoff.saturating_add(filesize).min(logical_size);
            if filesize > 0 && end_b > fileoff {
                out.push(RawExtractedSpan {
                    format: "macho_universal",
                    modality: MorphicModality::PhysicalSensor,
                    modality_label: "native_executable",
                    label: format!("macho:segment:{segname}"),
                    summary_text: format!(
                        "Mach-O LC_SEGMENT_64 '{segname}' ({filesize} B at offset {fileoff}, arch={arch}) in {path}"
                    ),
                    byte_start: fileoff,
                    byte_end: end_b,
                    t_start_ms: 0,
                    t_end_ms: 0,
                    media_duration_ms: 0,
                    spectral: Vec::new(),
                    visual: Vec::new(),
                    sensor: vec![(filesize as f32).ln_1p()],
                    spatial_xyz: None,
                    matter_tags: vec![
                        "medium:macho_universal".to_string(),
                        format!("segment:{segname}"),
                        format!("arch:{arch}"),
                    ],
                });
            }
        }
        lc_off += cmdsize;
    }
    out
}

// ── 29. Windows PE32 / PE32+ COFF Executable & DLL (`.exe`, `.dll`, `.sys`) ──

fn is_pe_coff_magic(bytes: &[u8]) -> bool {
    if bytes.len() < 0x40 || &bytes[0..2] != b"MZ" {
        return false;
    }
    let pe_off = u32::from_le_bytes([bytes[0x3C], bytes[0x3D], bytes[0x3E], bytes[0x3F]]) as usize;
    pe_off + 24 <= bytes.len() && &bytes[pe_off..pe_off + 4] == b"PE\0\0"
}

fn extract_pe_coff_spans(
    bytes: &[u8],
    logical_size: u64,
    path: &str,
    max_spans: usize,
) -> Vec<RawExtractedSpan> {
    if !is_pe_coff_magic(bytes) {
        return Vec::new();
    }
    let pe_off = u32::from_le_bytes([bytes[0x3C], bytes[0x3D], bytes[0x3E], bytes[0x3F]]) as usize;
    let coff_off = pe_off + 4;
    let machine = u16::from_le_bytes([bytes[coff_off], bytes[coff_off + 1]]);
    let num_sections = u16::from_le_bytes([bytes[coff_off + 2], bytes[coff_off + 3]]) as usize;
    let opt_hdr_sz = u16::from_le_bytes([bytes[coff_off + 16], bytes[coff_off + 17]]) as usize;
    let arch = match machine {
        0x8664 => "x86_64",
        0xAA64 => "arm64",
        0x014C => "x86",
        _ => "coff_unknown",
    };
    let opt_off = coff_off + 20;
    let pe_kind = if opt_hdr_sz >= 2 && opt_off + 2 <= bytes.len() {
        match u16::from_le_bytes([bytes[opt_off], bytes[opt_off + 1]]) {
            0x020B => "PE32+",
            0x010B => "PE32",
            _ => "COFF",
        }
    } else {
        "COFF"
    };
    let sec_table_off = opt_off.saturating_add(opt_hdr_sz);
    let hdr_end = sec_table_off
        .saturating_add(num_sections.saturating_mul(40))
        .min(bytes.len()) as u64;

    let mut out = vec![RawExtractedSpan {
        format: "pe_coff",
        modality: MorphicModality::PhysicalSensor,
        modality_label: "native_executable",
        label: format!("pe:header:{pe_kind}:{arch}"),
        summary_text: format!(
            "Windows {pe_kind} COFF header (arch={arch}, {num_sections} sections, {hdr_end} B) in {path}"
        ),
        byte_start: 0,
        byte_end: hdr_end.max(1),
        t_start_ms: 0,
        t_end_ms: 0,
        media_duration_ms: 0,
        spectral: Vec::new(),
        visual: Vec::new(),
        sensor: vec![num_sections as f32, f32::from(machine)],
        spatial_xyz: None,
        matter_tags: vec![
            "medium:pe_coff".to_string(),
            format!("arch:{arch}"),
            format!("pe_kind:{pe_kind}"),
        ],
    }];

    for si in 0..num_sections.min(64) {
        if out.len() >= max_spans {
            break;
        }
        let sb = sec_table_off + si * 40;
        if sb + 40 > bytes.len() {
            break;
        }
        let sec_name = String::from_utf8_lossy(&bytes[sb..sb + 8])
            .trim_matches('\0')
            .to_string();
        let raw_sz = u32::from_le_bytes([
            bytes[sb + 16],
            bytes[sb + 17],
            bytes[sb + 18],
            bytes[sb + 19],
        ]) as u64;
        let raw_ptr = u32::from_le_bytes([
            bytes[sb + 20],
            bytes[sb + 21],
            bytes[sb + 22],
            bytes[sb + 23],
        ]) as u64;
        let end_b = raw_ptr.saturating_add(raw_sz).min(logical_size);
        if raw_sz > 0 && end_b > raw_ptr {
            out.push(RawExtractedSpan {
                format: "pe_coff",
                modality: MorphicModality::PhysicalSensor,
                modality_label: "native_executable",
                label: format!("pe:section:{sec_name}"),
                summary_text: format!(
                    "PE/COFF section '{sec_name}' ({raw_sz} B at offset {raw_ptr}, arch={arch}) in {path}"
                ),
                byte_start: raw_ptr,
                byte_end: end_b,
                t_start_ms: 0,
                t_end_ms: 0,
                media_duration_ms: 0,
                spectral: Vec::new(),
                visual: Vec::new(),
                sensor: vec![(raw_sz as f32).ln_1p()],
                spatial_xyz: None,
                matter_tags: vec![
                    "medium:pe_coff".to_string(),
                    format!("section:{sec_name}"),
                    format!("arch:{arch}"),
                ],
            });
        }
    }
    out
}

// ── 30. HDF5 Scientific / Climate / Bio Hierarchical Array (`.h5`, `.hdf5`, `.nc4`) ──

fn extract_hdf5_spans(bytes: &[u8], logical_size: u64, path: &str) -> Vec<RawExtractedSpan> {
    const HDF5_SIG: &[u8; 8] = b"\x89HDF\r\n\x1a\n";
    if bytes.len() < 28 || !bytes.starts_with(HDF5_SIG) {
        return Vec::new();
    }
    let sb_ver = bytes[8];
    let (off_sz, len_sz, root_off, sb_end) = if sb_ver <= 1 {
        if bytes.len() < 40 {
            return Vec::new();
        }
        let osz = bytes[13] as usize;
        let lsz = bytes[14] as usize;
        let hdr_end = (24 + osz * 4).min(bytes.len());
        let root_a = if osz == 8 && 24 + 32 <= bytes.len() {
            let mut b = [0u8; 8];
            b.copy_from_slice(&bytes[24 + 24..24 + 32]);
            u64::from_le_bytes(b)
        } else {
            0
        };
        (osz, lsz, root_a, hdr_end as u64)
    } else {
        let osz = bytes[9] as usize;
        let lsz = bytes[10] as usize;
        let hdr_end = (12 + osz * 4 + 4).min(bytes.len());
        let root_a = if osz == 8 && 12 + 32 <= bytes.len() {
            let mut b = [0u8; 8];
            b.copy_from_slice(&bytes[12 + 24..12 + 32]);
            u64::from_le_bytes(b)
        } else {
            0
        };
        (osz, lsz, root_a, hdr_end as u64)
    };

    let mut out = vec![RawExtractedSpan {
        format: "hdf5",
        modality: MorphicModality::PhysicalSensor,
        modality_label: "scientific_tensor",
        label: format!("hdf5:superblock:v{sb_ver}"),
        summary_text: format!(
            "HDF5 v{sb_ver} superblock (offset_size={off_sz} B, length_size={len_sz} B, root_addr=0x{root_off:x}) in {path}"
        ),
        byte_start: 0,
        byte_end: sb_end.max(8),
        t_start_ms: 0,
        t_end_ms: 0,
        media_duration_ms: 0,
        spectral: Vec::new(),
        visual: Vec::new(),
        sensor: vec![f32::from(sb_ver), off_sz as f32, len_sz as f32],
        spatial_xyz: None,
        matter_tags: vec![
            "medium:hdf5".to_string(),
            format!("superblock:v{sb_ver}"),
        ],
    }];

    if logical_size > sb_end {
        let data_start = if root_off >= sb_end && root_off < logical_size {
            root_off
        } else {
            sb_end
        };
        out.push(RawExtractedSpan {
            format: "hdf5",
            modality: MorphicModality::PhysicalSensor,
            modality_label: "scientific_tensor",
            label: "hdf5:root_group_and_datasets".to_string(),
            summary_text: format!(
                "HDF5 root object header & dataset B-tree/heap payload ({} B) in {path}",
                logical_size - data_start
            ),
            byte_start: data_start,
            byte_end: logical_size,
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: Vec::new(),
            sensor: vec![((logical_size - data_start) as f32).ln_1p()],
            spatial_xyz: None,
            matter_tags: vec!["medium:hdf5".to_string(), "section:datasets".to_string()],
        });
    }
    out
}

// ── 31. NetCDF Classic / 64-Bit Offset / CDF-5 Scientific Array (`.nc`, `.cdf`) ──

fn netcdf_read_u32_be(b: &[u8], pos: &mut usize) -> Option<u32> {
    if *pos + 4 > b.len() {
        return None;
    }
    let v = u32::from_be_bytes([b[*pos], b[*pos + 1], b[*pos + 2], b[*pos + 3]]);
    *pos += 4;
    Some(v)
}

fn netcdf_read_u64_be(b: &[u8], pos: &mut usize) -> Option<u64> {
    if *pos + 8 > b.len() {
        return None;
    }
    let mut arr = [0u8; 8];
    arr.copy_from_slice(&b[*pos..*pos + 8]);
    *pos += 8;
    Some(u64::from_be_bytes(arr))
}

fn netcdf_read_count(b: &[u8], pos: &mut usize, is_cdf5: bool) -> Option<u64> {
    if is_cdf5 {
        netcdf_read_u64_be(b, pos)
    } else {
        netcdf_read_u32_be(b, pos).map(u64::from)
    }
}

fn netcdf_read_name(b: &[u8], pos: &mut usize, is_cdf5: bool) -> Option<String> {
    let n = netcdf_read_count(b, pos, is_cdf5)? as usize;
    if n > 4096 || *pos + n > b.len() {
        return None;
    }
    let s = String::from_utf8_lossy(&b[*pos..*pos + n]).to_string();
    let padded = n.div_ceil(4) * 4;
    if *pos + padded > b.len() {
        return None;
    }
    *pos += padded;
    Some(s)
}

fn netcdf_skip_attr_list(b: &[u8], pos: &mut usize, is_cdf5: bool) -> Option<()> {
    let tag = netcdf_read_u32_be(b, pos)?;
    let nelems = netcdf_read_count(b, pos, is_cdf5)? as usize;
    if tag == 0 {
        return Some(());
    }
    if tag != 0x0000_000C {
        return None;
    }
    for _ in 0..nelems.min(512) {
        let _ = netcdf_read_name(b, pos, is_cdf5)?;
        let nc_type = netcdf_read_u32_be(b, pos)?;
        let nvals = netcdf_read_count(b, pos, is_cdf5)? as usize;
        let elem_sz: usize = match nc_type {
            1 | 2 | 7 => 1,
            3 | 8 => 2,
            4 | 5 | 9 => 4,
            6 | 10 | 11 => 8,
            _ => return None,
        };
        let byte_len = nvals.checked_mul(elem_sz)?;
        let padded = byte_len.div_ceil(4) * 4;
        if *pos + padded > b.len() {
            return None;
        }
        *pos += padded;
    }
    Some(())
}

fn extract_netcdf_classic_spans(
    bytes: &[u8],
    logical_size: u64,
    path: &str,
    max_spans: usize,
) -> Vec<RawExtractedSpan> {
    if bytes.len() < 16 || &bytes[0..3] != b"CDF" || !matches!(bytes[3], 0x01 | 0x02 | 0x05) {
        return Vec::new();
    }
    let ver = bytes[3];
    let is_cdf5 = ver == 0x05;
    let is_64off = ver == 0x02 || ver == 0x05;
    let mut pos = 4usize;
    let Some(numrecs) = netcdf_read_count(bytes, &mut pos, is_cdf5) else {
        return Vec::new();
    };

    // Parse `dim_list` (`0x0000000A` or `0`)
    let mut dims: Vec<(String, u64)> = Vec::new();
    if let Some(dtag) = netcdf_read_u32_be(bytes, &mut pos)
        && let Some(ndims) = netcdf_read_count(bytes, &mut pos, is_cdf5)
        && dtag == 0x0000_000A
    {
        for _ in 0..(ndims as usize).min(256) {
            let Some(dname) = netcdf_read_name(bytes, &mut pos, is_cdf5) else {
                break;
            };
            let Some(dlen) = netcdf_read_count(bytes, &mut pos, is_cdf5) else {
                break;
            };
            dims.push((dname, dlen));
        }
    }

    let mut out = Vec::new();
    // Skip global `gatt_list` and parse `var_list` (`0x0000000B`) if valid
    let mut parsed_vars: Vec<(String, usize, u32, u64, u64)> = Vec::new();
    if netcdf_skip_attr_list(bytes, &mut pos, is_cdf5).is_some()
        && let Some(vtag) = netcdf_read_u32_be(bytes, &mut pos)
        && let Some(nvars) = netcdf_read_count(bytes, &mut pos, is_cdf5)
        && vtag == 0x0000_000B
    {
        for _ in 0..(nvars as usize).min(max_spans) {
            let Some(vname) = netcdf_read_name(bytes, &mut pos, is_cdf5) else {
                break;
            };
            let Some(rank) = netcdf_read_count(bytes, &mut pos, is_cdf5) else {
                break;
            };
            let rank_u = rank as usize;
            let dimid_bytes = rank_u.saturating_mul(if is_cdf5 { 8 } else { 4 });
            if pos + dimid_bytes > bytes.len() {
                break;
            }
            pos += dimid_bytes;
            if netcdf_skip_attr_list(bytes, &mut pos, is_cdf5).is_none() {
                break;
            }
            let Some(nc_type) = netcdf_read_u32_be(bytes, &mut pos) else {
                break;
            };
            let Some(vsize) = netcdf_read_count(bytes, &mut pos, is_cdf5) else {
                break;
            };
            let Some(begin) = (if is_64off {
                netcdf_read_u64_be(bytes, &mut pos)
            } else {
                netcdf_read_u32_be(bytes, &mut pos).map(u64::from)
            }) else {
                break;
            };
            parsed_vars.push((vname, rank_u, nc_type, vsize, begin));
        }
    }

    let hdr_end = pos.min(bytes.len()) as u64;
    out.push(RawExtractedSpan {
        format: "netcdf_classic",
        modality: MorphicModality::PhysicalSensor,
        modality_label: "scientific_tensor",
        label: format!("netcdf:cdf{ver}_header:{}dims", dims.len()),
        summary_text: format!(
            "NetCDF CDF-{ver} header (numrecs={numrecs}, dims={}, vars={}) in {path}",
            dims.len(),
            parsed_vars.len()
        ),
        byte_start: 0,
        byte_end: hdr_end.max(16),
        t_start_ms: 0,
        t_end_ms: 0,
        media_duration_ms: 0,
        spectral: Vec::new(),
        visual: Vec::new(),
        sensor: vec![dims.len() as f32, parsed_vars.len() as f32, numrecs as f32],
        spatial_xyz: None,
        matter_tags: vec![
            "medium:netcdf_classic".to_string(),
            format!("cdf_version:{ver}"),
        ],
    });

    for (vname, rank_u, nc_type, vsize, begin) in parsed_vars {
        if out.len() >= max_spans {
            break;
        }
        let end_b = begin.saturating_add(vsize.max(1)).min(logical_size);
        if begin < logical_size && end_b > begin {
            out.push(RawExtractedSpan {
                format: "netcdf_classic",
                modality: MorphicModality::PhysicalSensor,
                modality_label: "scientific_tensor",
                label: format!("netcdf:var:{vname}"),
                summary_text: format!(
                    "NetCDF variable '{vname}' (rank={rank_u}, nc_type={nc_type}, {vsize} B at offset {begin}) in {path}"
                ),
                byte_start: begin,
                byte_end: end_b,
                t_start_ms: 0,
                t_end_ms: 0,
                media_duration_ms: 0,
                spectral: Vec::new(),
                visual: Vec::new(),
                sensor: vec![rank_u as f32, (vsize as f32).ln_1p()],
                spatial_xyz: None,
                matter_tags: vec![
                    "medium:netcdf_classic".to_string(),
                    format!("var:{vname}"),
                ],
            });
        }
    }
    out
}

// ── 32. Libpcap & PCAPNG Network Packet Forensics (`.pcap`, `.pcapng`) ────────

fn is_pcap_or_pcapng_magic(bytes: &[u8]) -> bool {
    if bytes.len() < 16 {
        return false;
    }
    let m = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    matches!(
        m,
        0xA1B2_C3D4 | 0xD4C3_B2A1 | 0xA1B2_3C4D | 0x4D3C_B2A1
    ) || (m == 0x0A0D_0D0A
        && matches!(
            &bytes[8..12],
            [0x4D, 0x3C, 0x2B, 0x1A] | [0x1A, 0x2B, 0x3C, 0x4D]
        ))
}

fn extract_pcap_network_spans(
    bytes: &[u8],
    logical_size: u64,
    path: &str,
    max_spans: usize,
) -> Vec<RawExtractedSpan> {
    if !is_pcap_or_pcapng_magic(bytes) {
        return Vec::new();
    }
    let m_le = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    let mut out = Vec::new();

    // PCAPNG Section Header Block (`0x0A0D0D0A`)
    if m_le == 0x0A0D_0D0A {
        let is_le = bytes[8..12] == [0x4D, 0x3C, 0x2B, 0x1A];
        let rd32 = |off: usize| -> u32 {
            let b = [bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]];
            if is_le {
                u32::from_le_bytes(b)
            } else {
                u32::from_be_bytes(b)
            }
        };
        let mut pos = 0usize;
        let mut pkt_idx = 0usize;
        while pos + 12 <= bytes.len() && out.len() < max_spans {
            let btype = rd32(pos);
            let blen = rd32(pos + 4) as usize;
            if blen < 12 || pos + blen > bytes.len() {
                break;
            }
            let bname = match btype {
                0x0A0D_0D0A => "shb",
                0x0000_0001 => "idb",
                0x0000_0006 => {
                    pkt_idx += 1;
                    "epb"
                }
                _ => "block",
            };
            out.push(RawExtractedSpan {
                format: "pcap_network",
                modality: MorphicModality::PhysicalSensor,
                modality_label: "network_packet",
                label: if btype == 0x0000_0006 {
                    format!("pcapng:epb:{pkt_idx}")
                } else {
                    format!("pcapng:{bname}")
                },
                summary_text: format!(
                    "PCAPNG {bname} block (type=0x{btype:08x}, {blen} B) in {path}"
                ),
                byte_start: pos as u64,
                byte_end: (pos + blen).min(logical_size as usize) as u64,
                t_start_ms: 0,
                t_end_ms: 0,
                media_duration_ms: 0,
                spectral: Vec::new(),
                visual: Vec::new(),
                sensor: vec![blen as f32],
                spatial_xyz: None,
                matter_tags: vec![
                    "medium:pcap_network".to_string(),
                    format!("pcapng_block:{bname}"),
                ],
            });
            pos += blen.div_ceil(4) * 4;
        }
        return out;
    }

    // Classic libpcap (`24`-byte global header + `16`-byte packet record headers)
    if bytes.len() < 24 {
        return out;
    }
    let is_le = matches!(m_le, 0xA1B2_C3D4 | 0xA1B2_3C4D);
    let is_nano = matches!(m_le, 0xA1B2_3C4D | 0x4D3C_B2A1);
    let rd32 = |off: usize| -> u32 {
        let b = [bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]];
        if is_le {
            u32::from_le_bytes(b)
        } else {
            u32::from_be_bytes(b)
        }
    };
    let snaplen = rd32(16);
    let network = rd32(20);
    out.push(RawExtractedSpan {
        format: "pcap_network",
        modality: MorphicModality::PhysicalSensor,
        modality_label: "network_packet",
        label: format!("pcap:global_header:dlt_{network}"),
        summary_text: format!(
            "Libpcap header (linktype={network}, snaplen={snaplen}, ts_res={}) in {path}",
            if is_nano { "ns" } else { "us" }
        ),
        byte_start: 0,
        byte_end: 24,
        t_start_ms: 0,
        t_end_ms: 0,
        media_duration_ms: 0,
        spectral: Vec::new(),
        visual: Vec::new(),
        sensor: vec![network as f32, snaplen as f32],
        spatial_xyz: None,
        matter_tags: vec![
            "medium:pcap_network".to_string(),
            format!("dlt:{network}"),
        ],
    });

    let mut pos = 24usize;
    let mut base_ms: Option<u64> = None;
    let mut pkt_no = 0usize;
    while pos + 16 <= bytes.len() && out.len() < max_spans {
        let ts_sec = u64::from(rd32(pos));
        let ts_sub = u64::from(rd32(pos + 4));
        let incl_len = rd32(pos + 8) as usize;
        let orig_len = rd32(pos + 12);
        if incl_len > 262_144 || pos + 16 + incl_len > bytes.len() {
            break;
        }
        let abs_ms = ts_sec
            .saturating_mul(1_000)
            .saturating_add(if is_nano { ts_sub / 1_000_000 } else { ts_sub / 1_000 });
        let t0 = *base_ms.get_or_insert(abs_ms);
        let rel_ms = abs_ms.saturating_sub(t0);
        pkt_no += 1;
        let pkt_start = pos as u64;
        let pkt_end = (pos + 16 + incl_len) as u64;
        out.push(RawExtractedSpan {
            format: "pcap_network",
            modality: MorphicModality::PhysicalSensor,
            modality_label: "network_packet",
            label: format!("pcap:packet:{pkt_no}"),
            summary_text: format!(
                "Packet #{pkt_no} (captured={incl_len} B, wire={orig_len} B, t={rel_ms} ms) in {path}"
            ),
            byte_start: pkt_start,
            byte_end: pkt_end.min(logical_size),
            t_start_ms: rel_ms,
            t_end_ms: rel_ms.saturating_add(1),
            media_duration_ms: rel_ms.saturating_add(1),
            spectral: Vec::new(),
            visual: Vec::new(),
            sensor: vec![incl_len as f32, orig_len as f32],
            spatial_xyz: None,
            matter_tags: vec![
                "medium:pcap_network".to_string(),
                format!("dlt:{network}"),
            ],
        });
        pos += 16 + incl_len;
    }
    out
}

// ── 33. Academy OpenEXR HDR VFX & Cinema Frame (`.exr`) ──────────────────────

fn read_cstr_slice<'a>(b: &'a [u8], pos: &mut usize) -> Option<&'a str> {
    let rel = b.get(*pos..)?.iter().position(|&c| c == 0)?;
    let s = std::str::from_utf8(&b[*pos..*pos + rel]).ok()?;
    *pos += rel + 1;
    Some(s)
}

fn extract_openexr_hdr_spans(bytes: &[u8], logical_size: u64, path: &str) -> Vec<RawExtractedSpan> {
    if bytes.len() < 10 || bytes[0..4] != [0x76, 0x2F, 0x31, 0x01] {
        return Vec::new();
    }
    let ver_flags = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    let ver = ver_flags & 0xFF;
    let is_tiled = (ver_flags & 0x200) != 0;
    let is_deep = (ver_flags & 0x800) != 0;
    let mut pos = 8usize;
    let mut width: i32 = 0;
    let mut height: i32 = 0;
    let mut chan_count = 0usize;

    while pos < bytes.len() {
        if bytes[pos] == 0 {
            pos += 1;
            break;
        }
        let Some(attr_name) = read_cstr_slice(bytes, &mut pos) else {
            break;
        };
        let Some(attr_type) = read_cstr_slice(bytes, &mut pos) else {
            break;
        };
        if pos + 4 > bytes.len() {
            break;
        }
        let attr_sz =
            u32::from_le_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]])
                as usize;
        pos += 4;
        if pos + attr_sz > bytes.len() {
            break;
        }
        let val = &bytes[pos..pos + attr_sz];
        if (attr_name == "dataWindow" || attr_name == "displayWindow")
            && attr_type == "box2i"
            && val.len() == 16
        {
            let x_min = i32::from_le_bytes([val[0], val[1], val[2], val[3]]);
            let y_min = i32::from_le_bytes([val[4], val[5], val[6], val[7]]);
            let x_max = i32::from_le_bytes([val[8], val[9], val[10], val[11]]);
            let y_max = i32::from_le_bytes([val[12], val[13], val[14], val[15]]);
            width = (x_max - x_min + 1).max(0);
            height = (y_max - y_min + 1).max(0);
        } else if attr_name == "channels" && attr_type == "chlist" {
            let mut cp = 0usize;
            while cp < val.len() && val[cp] != 0 {
                if read_cstr_slice(val, &mut cp).is_none() || cp + 16 > val.len() {
                    break;
                }
                chan_count += 1;
                cp += 16;
            }
        }
        pos += attr_sz;
    }

    let hdr_end = pos.min(bytes.len()) as u64;
    let mut out = vec![RawExtractedSpan {
        format: "openexr_hdr",
        modality: MorphicModality::Image,
        modality_label: "image_frame",
        label: format!("exr:header:{width}x{height}"),
        summary_text: format!(
            "OpenEXR v{ver} HDR header ({width}x{height}, {chan_count} channels, tiled={is_tiled}, deep={is_deep}) in {path}"
        ),
        byte_start: 0,
        byte_end: hdr_end.max(8),
        t_start_ms: 0,
        t_end_ms: 0,
        media_duration_ms: 0,
        spectral: Vec::new(),
        visual: vec![width as f32, height as f32, chan_count as f32],
        sensor: Vec::new(),
        spatial_xyz: None,
        matter_tags: vec![
            "medium:openexr_hdr".to_string(),
            format!("dims:{width}x{height}"),
        ],
    }];

    if logical_size > hdr_end {
        out.push(RawExtractedSpan {
            format: "openexr_hdr",
            modality: MorphicModality::Image,
            modality_label: "image_frame",
            label: format!("exr:pixel_blocks:{width}x{height}"),
            summary_text: format!(
                "OpenEXR HDR scanline/tile offset table & half-float pixel data ({} B) in {path}",
                logical_size - hdr_end
            ),
            byte_start: hdr_end,
            byte_end: logical_size,
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: vec![
                width as f32,
                height as f32,
                ((logical_size - hdr_end) as f32).ln_1p(),
            ],
            sensor: Vec::new(),
            spatial_xyz: None,
            matter_tags: vec!["medium:openexr_hdr".to_string()],
        });
    }
    out
}

// ── 34. Apache Avro Object Container File (`.avro`) ──────────────────────────

fn read_avro_varlong(b: &[u8], pos: &mut usize) -> Option<i64> {
    let mut raw = 0u64;
    let mut shift = 0u32;
    for _ in 0..10 {
        let byte = *b.get(*pos)?;
        *pos += 1;
        raw |= u64::from(byte & 0x7F) << shift;
        if (byte & 0x80) == 0 {
            return Some(((raw >> 1) as i64) ^ (-((raw & 1) as i64)));
        }
        shift += 7;
    }
    None
}

fn extract_avro_container_spans(
    bytes: &[u8],
    logical_size: u64,
    path: &str,
    max_spans: usize,
) -> Vec<RawExtractedSpan> {
    if bytes.len() < 21 || !bytes.starts_with(b"Obj\x01") {
        return Vec::new();
    }
    let mut pos = 4usize;
    let mut codec = "null".to_string();
    let mut schema_len = 0usize;

    loop {
        let Some(mut blk_cnt) = read_avro_varlong(bytes, &mut pos) else {
            return Vec::new();
        };
        if blk_cnt == 0 {
            break;
        }
        if blk_cnt < 0 {
            blk_cnt = blk_cnt.saturating_neg();
            if read_avro_varlong(bytes, &mut pos).is_none() {
                return Vec::new();
            }
        }
        for _ in 0..(blk_cnt as usize).min(256) {
            let Some(kraw) = read_avro_varlong(bytes, &mut pos) else {
                return Vec::new();
            };
            let klen = kraw.max(0) as usize;
            if pos + klen > bytes.len() {
                return Vec::new();
            }
            let key = String::from_utf8_lossy(&bytes[pos..pos + klen]).to_string();
            pos += klen;
            let Some(vraw) = read_avro_varlong(bytes, &mut pos) else {
                return Vec::new();
            };
            let vlen = vraw.max(0) as usize;
            if pos + vlen > bytes.len() {
                return Vec::new();
            }
            if key == "avro.codec" {
                codec = String::from_utf8_lossy(&bytes[pos..pos + vlen]).to_string();
            } else if key == "avro.schema" {
                schema_len = vlen;
            }
            pos += vlen;
        }
    }
    if pos + 16 > bytes.len() {
        return Vec::new();
    }
    let mut sync_marker = [0u8; 16];
    sync_marker.copy_from_slice(&bytes[pos..pos + 16]);
    pos += 16;
    let hdr_end = pos as u64;

    let mut out = vec![RawExtractedSpan {
        format: "avro_container",
        modality: MorphicModality::PhysicalSensor,
        modality_label: "columnar_row_group",
        label: format!("avro:header:codec_{codec}"),
        summary_text: format!(
            "Apache Avro container header (codec={codec}, schema_bytes={schema_len}, {hdr_end} B) in {path}"
        ),
        byte_start: 0,
        byte_end: hdr_end,
        t_start_ms: 0,
        t_end_ms: 0,
        media_duration_ms: 0,
        spectral: Vec::new(),
        visual: Vec::new(),
        sensor: vec![schema_len as f32],
        spatial_xyz: None,
        matter_tags: vec![
            "medium:avro_container".to_string(),
            format!("codec:{codec}"),
        ],
    }];

    let mut blk_idx = 0usize;
    while pos < bytes.len() && out.len() < max_spans {
        let b_start = pos;
        let Some(obj_cnt) = read_avro_varlong(bytes, &mut pos) else {
            break;
        };
        let Some(blk_bytes) = read_avro_varlong(bytes, &mut pos) else {
            break;
        };
        let bsz = blk_bytes.max(0) as usize;
        if pos + bsz + 16 > bytes.len() {
            break;
        }
        if bytes[pos + bsz..pos + bsz + 16] != sync_marker {
            break;
        }
        pos += bsz + 16;
        blk_idx += 1;
        out.push(RawExtractedSpan {
            format: "avro_container",
            modality: MorphicModality::PhysicalSensor,
            modality_label: "columnar_row_group",
            label: format!("avro:block:{blk_idx}"),
            summary_text: format!(
                "Avro data block #{blk_idx} ({obj_cnt} records, {bsz} B payload, codec={codec}) in {path}"
            ),
            byte_start: b_start as u64,
            byte_end: (pos as u64).min(logical_size),
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: Vec::new(),
            sensor: vec![obj_cnt as f32, bsz as f32],
            spatial_xyz: None,
            matter_tags: vec![
                "medium:avro_container".to_string(),
                format!("codec:{codec}"),
            ],
        });
    }
    out
}

// ── 35. Standard MIDI File Symbolic Music & DAW Timeline (`.mid`, `.midi`) ───

fn extract_midi_smf_spans(
    bytes: &[u8],
    logical_size: u64,
    path: &str,
    max_spans: usize,
) -> Vec<RawExtractedSpan> {
    if bytes.len() < 14 || !bytes.starts_with(b"MThd") {
        return Vec::new();
    }
    let hdr_len = u32::from_be_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;
    if hdr_len < 6 || 8 + hdr_len > bytes.len() {
        return Vec::new();
    }
    let smf_fmt = u16::from_be_bytes([bytes[8], bytes[9]]);
    let ntrks = u16::from_be_bytes([bytes[10], bytes[11]]) as usize;
    let division = u16::from_be_bytes([bytes[12], bytes[13]]);
    let mut pos = 8 + hdr_len;

    let mut out = vec![RawExtractedSpan {
        format: "midi_smf",
        modality: MorphicModality::Audio,
        modality_label: "audio",
        label: format!("midi:header:fmt{smf_fmt}:{ntrks}trks"),
        summary_text: format!(
            "Standard MIDI File header (format={smf_fmt}, tracks={ntrks}, division={division} PPQN) in {path}"
        ),
        byte_start: 0,
        byte_end: pos as u64,
        t_start_ms: 0,
        t_end_ms: 0,
        media_duration_ms: 0,
        spectral: vec![f32::from(smf_fmt), ntrks as f32, f32::from(division)],
        visual: Vec::new(),
        sensor: Vec::new(),
        spatial_xyz: None,
        matter_tags: vec![
            "medium:midi_smf".to_string(),
            format!("smf_format:{smf_fmt}"),
        ],
    }];

    let mut trk_idx = 0usize;
    while pos + 8 <= bytes.len() && out.len() < max_spans {
        let tag = &bytes[pos..pos + 4];
        let clen = u32::from_be_bytes([bytes[pos + 4], bytes[pos + 5], bytes[pos + 6], bytes[pos + 7]])
            as usize;
        if pos + 8 + clen > bytes.len() {
            break;
        }
        if tag == b"MTrk" {
            trk_idx += 1;
            out.push(RawExtractedSpan {
                format: "midi_smf",
                modality: MorphicModality::Audio,
                modality_label: "audio",
                label: format!("midi:track:{trk_idx}"),
                summary_text: format!(
                    "MIDI track chunk #{trk_idx} ({clen} B delta-time event stream) in {path}"
                ),
                byte_start: pos as u64,
                byte_end: ((pos + 8 + clen) as u64).min(logical_size),
                t_start_ms: 0,
                t_end_ms: 0,
                media_duration_ms: 0,
                spectral: vec![trk_idx as f32, (clen as f32).ln_1p()],
                visual: Vec::new(),
                sensor: Vec::new(),
                spatial_xyz: None,
                matter_tags: vec![
                    "medium:midi_smf".to_string(),
                    format!("track:{trk_idx}"),
                ],
            });
        }
        pos += 8 + clen;
    }
    out
}

// ── 36. ROS 2 / Foxglove MCAP Robotics & AV Container (`.mcap`) ───────────────

fn extract_mcap_robotics_spans(
    bytes: &[u8],
    logical_size: u64,
    path: &str,
    max_spans: usize,
) -> Vec<RawExtractedSpan> {
    if bytes.len() < 8 || !bytes.starts_with(b"\x89MCAP0\r\n") {
        return Vec::new();
    }
    let mut pos = 8usize;
    let mut profile = String::from("ros2");
    let mut library = String::from("mcap");
    let mut channels: BTreeMap<u16, String> = BTreeMap::new();
    let mut schemas: usize = 0;
    let mut base_ns: Option<u64> = None;
    let mut out = Vec::new();

    let rd_mcap_str = |buf: &[u8], p: &mut usize| -> Option<String> {
        if *p + 4 > buf.len() {
            return None;
        }
        let slen = u32::from_le_bytes([buf[*p], buf[*p + 1], buf[*p + 2], buf[*p + 3]]) as usize;
        *p += 4;
        if *p + slen > buf.len() {
            return None;
        }
        let s = String::from_utf8_lossy(&buf[*p..*p + slen]).into_owned();
        *p += slen;
        Some(s)
    };

    let mut msg_idx = 0usize;
    let mut chunk_idx = 0usize;
    while pos + 9 <= bytes.len() && out.len() < max_spans {
        let op = bytes[pos];
        let mut rlen_arr = [0u8; 8];
        rlen_arr.copy_from_slice(&bytes[pos + 1..pos + 9]);
        let rlen_u64 = u64::from_le_bytes(rlen_arr);
        let Ok(rlen) = usize::try_from(rlen_u64) else {
            break;
        };
        if rlen > 64 * 1024 * 1024 || pos + 9 + rlen > bytes.len() {
            break;
        }
        let rec_start = pos as u64;
        let body = &bytes[pos + 9..pos + 9 + rlen];
        let rec_end = (pos + 9 + rlen) as u64;

        match op {
            0x01 => {
                // Header: profile + library
                let mut bp = 0usize;
                if let Some(pr) = rd_mcap_str(body, &mut bp)
                    && !pr.is_empty()
                {
                    profile = pr;
                }
                if let Some(lb) = rd_mcap_str(body, &mut bp)
                    && !lb.is_empty()
                {
                    library = lb;
                }
                out.push(RawExtractedSpan {
                    format: "mcap_robotics",
                    modality: MorphicModality::PhysicalSensor,
                    modality_label: "robotics_telemetry",
                    label: format!("mcap:header:{profile}"),
                    summary_text: format!(
                        "MCAP v0 robotics container header (profile={profile}, library={library}) in {path}"
                    ),
                    byte_start: 0,
                    byte_end: rec_end.min(logical_size),
                    t_start_ms: 0,
                    t_end_ms: 0,
                    media_duration_ms: 0,
                    spectral: Vec::new(),
                    visual: Vec::new(),
                    sensor: vec![rec_end as f32],
                    spatial_xyz: None,
                    matter_tags: vec![
                        "medium:mcap_robotics".to_string(),
                        format!("profile:{profile}"),
                    ],
                });
            }
            0x03 => {
                schemas += 1;
            }
            0x04 => {
                // Channel: id (u16), schema_id (u16), topic (str), message_encoding (str)
                if body.len() >= 8 {
                    let cid = u16::from_le_bytes([body[0], body[1]]);
                    let mut bp = 4usize;
                    if let Some(topic) = rd_mcap_str(body, &mut bp) {
                        channels.insert(cid, topic);
                    }
                }
            }
            0x05 => {
                // Message: channel_id (u16), sequence (u32), log_time (u64), publish_time (u64), data
                if body.len() >= 22 {
                    let cid = u16::from_le_bytes([body[0], body[1]]);
                    let seq = u32::from_le_bytes([body[2], body[3], body[4], body[5]]);
                    let mut lt_arr = [0u8; 8];
                    lt_arr.copy_from_slice(&body[6..14]);
                    let log_ns = u64::from_le_bytes(lt_arr);
                    let t0 = *base_ns.get_or_insert(log_ns);
                    let rel_ms = log_ns.saturating_sub(t0) / 1_000_000;
                    let topic = channels
                        .get(&cid)
                        .cloned()
                        .unwrap_or_else(|| format!("ch_{cid}"));
                    msg_idx += 1;
                    out.push(RawExtractedSpan {
                        format: "mcap_robotics",
                        modality: MorphicModality::PhysicalSensor,
                        modality_label: "robotics_telemetry",
                        label: format!("mcap:msg:{msg_idx}:{topic}"),
                        summary_text: format!(
                            "MCAP message #{seq} on topic '{topic}' ({} B payload, t={rel_ms} ms) in {path}",
                            body.len() - 22
                        ),
                        byte_start: rec_start,
                        byte_end: rec_end.min(logical_size),
                        t_start_ms: rel_ms,
                        t_end_ms: rel_ms.saturating_add(1),
                        media_duration_ms: rel_ms.saturating_add(1),
                        spectral: Vec::new(),
                        visual: Vec::new(),
                        sensor: vec![(body.len() - 22) as f32, seq as f32, schemas as f32],
                        spatial_xyz: None,
                        matter_tags: vec![
                            "medium:mcap_robotics".to_string(),
                            format!("topic:{topic}"),
                        ],
                    });
                }
            }
            0x06 => {
                // Chunk: message_start_time (u64), message_end_time (u64), uncompressed_size (u64), uncompressed_crc (u32), compression (str), records_len (u64)
                if body.len() >= 32 {
                    let mut st_arr = [0u8; 8];
                    let mut et_arr = [0u8; 8];
                    let mut usz_arr = [0u8; 8];
                    st_arr.copy_from_slice(&body[0..8]);
                    et_arr.copy_from_slice(&body[8..16]);
                    usz_arr.copy_from_slice(&body[16..24]);
                    let st_ns = u64::from_le_bytes(st_arr);
                    let et_ns = u64::from_le_bytes(et_arr);
                    let uncomp_sz = u64::from_le_bytes(usz_arr);
                    let t0 = *base_ns.get_or_insert(st_ns);
                    let t_start = st_ns.saturating_sub(t0) / 1_000_000;
                    let t_end = (et_ns.saturating_sub(t0) / 1_000_000).max(t_start + 1);
                    let mut bp = 28usize;
                    let comp = rd_mcap_str(body, &mut bp).unwrap_or_else(|| "none".to_string());
                    chunk_idx += 1;
                    out.push(RawExtractedSpan {
                        format: "mcap_robotics",
                        modality: MorphicModality::PhysicalSensor,
                        modality_label: "robotics_telemetry",
                        label: format!("mcap:chunk:{chunk_idx}:{comp}"),
                        summary_text: format!(
                            "MCAP sensor chunk #{chunk_idx} (compression={comp}, uncompressed={uncomp_sz} B, t={t_start}..{t_end} ms) in {path}"
                        ),
                        byte_start: rec_start,
                        byte_end: rec_end.min(logical_size),
                        t_start_ms: t_start,
                        t_end_ms: t_end,
                        media_duration_ms: t_end,
                        spectral: Vec::new(),
                        visual: Vec::new(),
                        sensor: vec![(uncomp_sz as f32).ln_1p(), channels.len() as f32],
                        spatial_xyz: None,
                        matter_tags: vec![
                            "medium:mcap_robotics".to_string(),
                            format!("compression:{comp}"),
                        ],
                    });
                }
            }
            0x02 => break, // Footer
            _ => {}
        }
        pos += 9 + rlen;
    }

    if out.is_empty() {
        out.push(RawExtractedSpan {
            format: "mcap_robotics",
            modality: MorphicModality::PhysicalSensor,
            modality_label: "robotics_telemetry",
            label: "mcap:container".to_string(),
            summary_text: format!("MCAP v0 robotics recording ({logical_size} B) in {path}"),
            byte_start: 0,
            byte_end: logical_size.max(8),
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: Vec::new(),
            sensor: vec![logical_size as f32],
            spatial_xyz: None,
            matter_tags: vec!["medium:mcap_robotics".to_string()],
        });
    }
    out
}

// ── 37. ASPRS LAS 1.2–1.4 3D LiDAR Point Cloud (`.las`) ───────────────────────

fn extract_las_lidar_sparse(
    world_rt: &WorldRuntime,
    world: &str,
    path: &str,
) -> Result<Vec<RawExtractedSpan>, QueryErrorResponse> {
    let Some((hdr, logical_size)) = world_rt.read_effective_range(world, path, 0, 384)? else {
        return Ok(Vec::new());
    };
    if hdr.len() < 227 || &hdr[0..4] != b"LASF" {
        return Ok(Vec::new());
    }
    let ver_maj = hdr[24];
    let ver_min = hdr[25];
    let hdr_size = u16::from_le_bytes([hdr[94], hdr[95]]) as u64;
    let pt_offset = u32::from_le_bytes([hdr[96], hdr[97], hdr[98], hdr[99]]) as u64;
    let num_vlrs = u32::from_le_bytes([hdr[100], hdr[101], hdr[102], hdr[103]]);
    let pt_fmt = hdr[104] & 0x3F;
    let pt_rec_len = u16::from_le_bytes([hdr[105], hdr[106]]);
    let legacy_pts = u64::from(u32::from_le_bytes([hdr[107], hdr[108], hdr[109], hdr[110]]));
    let num_pts = if ver_maj == 1 && ver_min >= 4 && hdr.len() >= 255 {
        let mut p8 = [0u8; 8];
        p8.copy_from_slice(&hdr[247..255]);
        let ext_pts = u64::from_le_bytes(p8);
        if ext_pts > 0 { ext_pts } else { legacy_pts }
    } else {
        legacy_pts
    };

    let rd_f64 = |off: usize| -> f64 {
        let mut a = [0u8; 8];
        a.copy_from_slice(&hdr[off..off + 8]);
        let v = f64::from_le_bytes(a);
        if v.is_finite() { v } else { 0.0 }
    };
    let max_x = rd_f64(179);
    let min_x = rd_f64(187);
    let max_y = rd_f64(195);
    let min_y = rd_f64(203);
    let max_z = rd_f64(211);
    let min_z = rd_f64(219);
    let centroid = [
        (0.5 * (min_x + max_x)) as f32,
        (0.5 * (min_y + max_y)) as f32,
        (0.5 * (min_z + max_z)) as f32,
    ];
    let dx = (max_x - min_x).abs() as f32;
    let dy = (max_y - min_y).abs() as f32;
    let dz = (max_z - min_z).abs() as f32;
    let hdr_end = pt_offset.max(hdr_size).max(227).min(logical_size);

    let mut out = vec![RawExtractedSpan {
        format: "las_lidar",
        modality: MorphicModality::PhysicalSensor,
        modality_label: "spatial_3d",
        label: format!("las:header:v{ver_maj}.{ver_min}:fmt{pt_fmt}"),
        summary_text: format!(
            "ASPRS LAS {ver_maj}.{ver_min} LiDAR header (points={num_pts}, format={pt_fmt}, rec_len={pt_rec_len} B, vlrs={num_vlrs}, bbox=[{dx:.2},{dy:.2},{dz:.2}]) in {path}"
        ),
        byte_start: 0,
        byte_end: hdr_end,
        t_start_ms: 0,
        t_end_ms: 0,
        media_duration_ms: 0,
        spectral: Vec::new(),
        visual: Vec::new(),
        sensor: vec![dx, dy, dz, (num_pts as f32).ln_1p()],
        spatial_xyz: Some(centroid),
        matter_tags: vec![
            "medium:las_lidar".to_string(),
            format!("las_version:{ver_maj}.{ver_min}"),
            format!("point_format:{pt_fmt}"),
        ],
    }];

    if logical_size > hdr_end {
        out.push(RawExtractedSpan {
            format: "las_lidar",
            modality: MorphicModality::PhysicalSensor,
            modality_label: "spatial_3d",
            label: format!("las:points:{num_pts}"),
            summary_text: format!(
                "LAS 3D LiDAR point records ({num_pts} points, {} B payload, centroid=({:.2},{:.2},{:.2})) in {path}",
                logical_size - hdr_end,
                centroid[0],
                centroid[1],
                centroid[2]
            ),
            byte_start: hdr_end,
            byte_end: logical_size,
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: Vec::new(),
            sensor: vec![dx, dy, dz, (num_pts as f32).ln_1p()],
            spatial_xyz: Some(centroid),
            matter_tags: vec![
                "medium:las_lidar".to_string(),
                format!("points:{num_pts}"),
            ],
        });
    }
    Ok(out)
}

// ── 38. Stanford PLY & 3D Gaussian Splatting (`3DGS`) Scene (`.ply`) ──────────

fn extract_ply_3dgs_spans(bytes: &[u8], logical_size: u64, path: &str) -> Vec<RawExtractedSpan> {
    if !(bytes.starts_with(b"ply\n") || bytes.starts_with(b"ply\r\n")) {
        return Vec::new();
    }
    let scan_limit = bytes.len().min(65_536);
    let hdr_end_opt = bytes[..scan_limit]
        .windows(11)
        .position(|w| w == b"end_header\n")
        .map(|p| p + 11)
        .or_else(|| {
            bytes[..scan_limit]
                .windows(12)
                .position(|w| w == b"end_header\r\n")
                .map(|p| p + 12)
        });
    let Some(hdr_end) = hdr_end_opt else {
        return Vec::new();
    };
    let hdr_str = String::from_utf8_lossy(&bytes[..hdr_end]);
    let mut fmt_kind = "ascii";
    let mut vertex_count: u64 = 0;
    let mut face_count: u64 = 0;
    let mut vertex_props: Vec<(String, usize)> = Vec::new();
    let mut in_vertex_elem = false;
    let mut is_gaussian_splat = false;

    for line in hdr_str.lines() {
        let toks: Vec<&str> = line.split_whitespace().collect();
        match toks.as_slice() {
            ["format", fk, ..] => {
                fmt_kind = *fk;
            }
            ["element", "vertex", n_str] => {
                vertex_count = n_str.parse::<u64>().unwrap_or(0);
                in_vertex_elem = true;
            }
            ["element", "face", m_str] => {
                face_count = m_str.parse::<u64>().unwrap_or(0);
                in_vertex_elem = false;
            }
            ["element", ..] => {
                in_vertex_elem = false;
            }
            ["property", ptype, pname] if in_vertex_elem => {
                let sz = match *ptype {
                    "char" | "int8" | "uchar" | "uint8" => 1,
                    "short" | "int16" | "ushort" | "uint16" => 2,
                    "int" | "int32" | "uint" | "uint32" | "float" | "float32" => 4,
                    "double" | "float64" => 8,
                    _ => 4,
                };
                if matches!(
                    *pname,
                    "f_dc_0" | "opacity" | "scale_0" | "rot_0" | "f_rest_0"
                ) {
                    is_gaussian_splat = true;
                }
                vertex_props.push(((*pname).to_string(), sz));
            }
            _ => {}
        }
    }

    let vertex_stride: usize = vertex_props.iter().map(|(_, s)| *s).sum();
    let mut centroid: Option<[f32; 3]> = None;

    // Sample up to 256 vertices/splats to compute real 3D bounding-box centroid!
    if vertex_count > 0 {
        let mut mn = [f32::INFINITY; 3];
        let mut mx = [f32::NEG_INFINITY; 3];
        let mut sampled = 0usize;
        if fmt_kind == "binary_little_endian"
            && vertex_stride >= 12
            && vertex_props.len() >= 3
            && vertex_props[0].1 == 4
            && vertex_props[1].1 == 4
            && vertex_props[2].1 == 4
        {
            let max_sample = (vertex_count as usize).min(256);
            for i in 0..max_sample {
                let off = hdr_end + i * vertex_stride;
                if off + 12 > bytes.len() {
                    break;
                }
                let x = f32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]);
                let y = f32::from_le_bytes([
                    bytes[off + 4],
                    bytes[off + 5],
                    bytes[off + 6],
                    bytes[off + 7],
                ]);
                let z = f32::from_le_bytes([
                    bytes[off + 8],
                    bytes[off + 9],
                    bytes[off + 10],
                    bytes[off + 11],
                ]);
                if x.is_finite() && y.is_finite() && z.is_finite() {
                    mn[0] = mn[0].min(x);
                    mn[1] = mn[1].min(y);
                    mn[2] = mn[2].min(z);
                    mx[0] = mx[0].max(x);
                    mx[1] = mx[1].max(y);
                    mx[2] = mx[2].max(z);
                    sampled += 1;
                }
            }
        } else if fmt_kind == "ascii"
            && let Ok(body_txt) = std::str::from_utf8(&bytes[hdr_end..bytes.len().min(hdr_end + 65_536)])
        {
            for line in body_txt.lines().take((vertex_count as usize).min(256)) {
                let mut it = line.split_whitespace();
                if let (Some(xs), Some(ys), Some(zs)) = (it.next(), it.next(), it.next())
                    && let (Ok(x), Ok(y), Ok(z)) =
                        (xs.parse::<f32>(), ys.parse::<f32>(), zs.parse::<f32>())
                    && x.is_finite()
                    && y.is_finite()
                    && z.is_finite()
                {
                    mn[0] = mn[0].min(x);
                    mn[1] = mn[1].min(y);
                    mn[2] = mn[2].min(z);
                    mx[0] = mx[0].max(x);
                    mx[1] = mx[1].max(y);
                    mx[2] = mx[2].max(z);
                    sampled += 1;
                }
            }
        }
        if sampled > 0 {
            centroid = Some([
                0.5 * (mn[0] + mx[0]),
                0.5 * (mn[1] + mx[1]),
                0.5 * (mn[2] + mx[2]),
            ]);
        }
    }

    let scene_tag = if is_gaussian_splat { "3dgs_splats" } else { "mesh" };
    let mut out = vec![RawExtractedSpan {
        format: "ply_3dgs",
        modality: MorphicModality::PhysicalSensor,
        modality_label: "spatial_3d",
        label: format!("ply:header:{scene_tag}:{vertex_count}v"),
        summary_text: format!(
            "PLY {scene_tag} header (format={fmt_kind}, vertices={vertex_count}, faces={face_count}, props={}) in {path}",
            vertex_props.len()
        ),
        byte_start: 0,
        byte_end: hdr_end as u64,
        t_start_ms: 0,
        t_end_ms: 0,
        media_duration_ms: 0,
        spectral: Vec::new(),
        visual: Vec::new(),
        sensor: vec![
            (vertex_count as f32).ln_1p(),
            (face_count as f32).ln_1p(),
            vertex_props.len() as f32,
        ],
        spatial_xyz: centroid,
        matter_tags: vec![
            "medium:ply_3dgs".to_string(),
            format!("ply_kind:{scene_tag}"),
            format!("ply_encoding:{fmt_kind}"),
        ],
    }];

    if logical_size > hdr_end as u64 {
        out.push(RawExtractedSpan {
            format: "ply_3dgs",
            modality: MorphicModality::PhysicalSensor,
            modality_label: "spatial_3d",
            label: format!("ply:{scene_tag}:{vertex_count}"),
            summary_text: format!(
                "PLY {scene_tag} payload ({vertex_count} primitives, {} B) in {path}",
                logical_size - (hdr_end as u64)
            ),
            byte_start: hdr_end as u64,
            byte_end: logical_size,
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: Vec::new(),
            sensor: vec![(vertex_count as f32).ln_1p(), vertex_stride as f32],
            spatial_xyz: centroid,
            matter_tags: vec![
                "medium:ply_3dgs".to_string(),
                format!("ply_kind:{scene_tag}"),
            ],
        });
    }
    out
}

// ── 39. Khronos KTX 2.0 WebGPU / Vulkan / XR Mipmap Texture (`.ktx2`) ─────────

fn extract_ktx2_gpu_tex_sparse(
    world_rt: &WorldRuntime,
    world: &str,
    path: &str,
    max_spans: usize,
) -> Result<Vec<RawExtractedSpan>, QueryErrorResponse> {
    let Some((hdr, logical_size)) = world_rt.read_effective_range(world, path, 0, 4096)? else {
        return Ok(Vec::new());
    };
    if hdr.len() < 80 || !hdr.starts_with(b"\xabKTX 20\xbb\r\n\x1a\n") {
        return Ok(Vec::new());
    }
    let rd32 = |off: usize| -> u32 {
        u32::from_le_bytes([hdr[off], hdr[off + 1], hdr[off + 2], hdr[off + 3]])
    };
    let rd64 = |off: usize| -> u64 {
        let mut a = [0u8; 8];
        a.copy_from_slice(&hdr[off..off + 8]);
        u64::from_le_bytes(a)
    };
    let vk_format = rd32(12);
    let width = rd32(20);
    let height = rd32(24).max(1);
    let depth = rd32(28).max(1);
    let layers = rd32(32).max(1);
    let faces = rd32(36).max(1);
    let levels = rd32(40).max(1) as usize;
    let supercomp = rd32(44);
    let supercomp_name = match supercomp {
        0 => "none",
        1 => "basislz",
        2 => "zstd",
        3 => "zlib",
        _ => "custom",
    };

    let idx_end = (80 + levels.saturating_mul(24)).min(hdr.len());
    let mut out = vec![RawExtractedSpan {
        format: "ktx2_gpu_tex",
        modality: MorphicModality::Image,
        modality_label: "image_frame",
        label: format!("ktx2:header:{width}x{height}:mips{levels}"),
        summary_text: format!(
            "Khronos KTX2 GPU texture ({width}x{height}x{depth}, vkFormat={vk_format}, levels={levels}, faces={faces}, layers={layers}, supercomp={supercomp_name}) in {path}"
        ),
        byte_start: 0,
        byte_end: idx_end as u64,
        t_start_ms: 0,
        t_end_ms: 0,
        media_duration_ms: 0,
        spectral: Vec::new(),
        visual: vec![width as f32, height as f32, levels as f32, vk_format as f32],
        sensor: Vec::new(),
        spatial_xyz: None,
        matter_tags: vec![
            "medium:ktx2_gpu_tex".to_string(),
            format!("supercomp:{supercomp_name}"),
            format!("vk_format:{vk_format}"),
        ],
    }];

    for lvl in 0..levels.min(max_spans.saturating_sub(1)) {
        let base = 80 + lvl * 24;
        if base + 24 > hdr.len() {
            break;
        }
        let b_off = rd64(base);
        let b_len = rd64(base + 8);
        let uncomp_len = rd64(base + 16);
        let b_end = b_off.saturating_add(b_len).min(logical_size);
        if b_off < logical_size && b_end > b_off {
            let lw = (width >> lvl.min(31)).max(1);
            let lh = (height >> lvl.min(31)).max(1);
            out.push(RawExtractedSpan {
                format: "ktx2_gpu_tex",
                modality: MorphicModality::Image,
                modality_label: "image_frame",
                label: format!("ktx2:mip{lvl}:{lw}x{lh}"),
                summary_text: format!(
                    "KTX2 mipmap LOD {lvl} ({lw}x{lh}, {b_len} B compressed, {uncomp_len} B GPU upload) in {path}"
                ),
                byte_start: b_off,
                byte_end: b_end,
                t_start_ms: 0,
                t_end_ms: 0,
                media_duration_ms: 0,
                spectral: Vec::new(),
                visual: vec![lw as f32, lh as f32, (b_len as f32).ln_1p()],
                sensor: Vec::new(),
                spatial_xyz: None,
                matter_tags: vec![
                    "medium:ktx2_gpu_tex".to_string(),
                    format!("mip_level:{lvl}"),
                ],
            });
        }
    }
    Ok(out)
}

// ── 40. Pixar OpenUSD Binary Crate 3D Scene Graph (`.usdc`) ───────────────────

fn extract_usdc_openusd_sparse(
    world_rt: &WorldRuntime,
    world: &str,
    path: &str,
    max_spans: usize,
) -> Result<Vec<RawExtractedSpan>, QueryErrorResponse> {
    let Some((hdr, logical_size)) = world_rt.read_effective_range(world, path, 0, 88)? else {
        return Ok(Vec::new());
    };
    if hdr.len() < 24 || &hdr[0..8] != b"PXR-USDC" {
        return Ok(Vec::new());
    }
    let vmaj = hdr[8];
    let vmin = hdr[9];
    let vpat = hdr[10];
    let mut toc_arr = [0u8; 8];
    toc_arr.copy_from_slice(&hdr[16..24]);
    let toc_off = u64::from_le_bytes(toc_arr);

    let mut out = vec![RawExtractedSpan {
        format: "usdc_openusd",
        modality: MorphicModality::PhysicalSensor,
        modality_label: "spatial_3d",
        label: format!("usdc:bootstrap:v{vmaj}.{vmin}.{vpat}"),
        summary_text: format!(
            "Pixar OpenUSD Crate bootstrap header (v{vmaj}.{vmin}.{vpat}, toc_offset={toc_off}) in {path}"
        ),
        byte_start: 0,
        byte_end: hdr.len().min(88) as u64,
        t_start_ms: 0,
        t_end_ms: 0,
        media_duration_ms: 0,
        spectral: Vec::new(),
        visual: Vec::new(),
        sensor: vec![vmaj as f32, vmin as f32, (logical_size as f32).ln_1p()],
        spatial_xyz: None,
        matter_tags: vec![
            "medium:usdc_openusd".to_string(),
            format!("crate_version:{vmaj}.{vmin}.{vpat}"),
        ],
    }];

    if toc_off >= 24
        && toc_off + 8 <= logical_size
        && let Ok(Some((toc_buf, _))) = world_rt.read_effective_range(world, path, toc_off, 4096)
        && toc_buf.len() >= 8
    {
        let mut sc_arr = [0u8; 8];
        sc_arr.copy_from_slice(&toc_buf[0..8]);
        let sec_cnt = (u64::from_le_bytes(sc_arr) as usize).min(64);
        for si in 0..sec_cnt {
            if out.len() >= max_spans {
                break;
            }
            let base = 8 + si * 32;
            if base + 32 > toc_buf.len() {
                break;
            }
            let raw_name = &toc_buf[base..base + 16];
            let nul_pos = raw_name.iter().position(|&b| b == 0).unwrap_or(16);
            let sname = String::from_utf8_lossy(&raw_name[..nul_pos]).to_string();
            let mut st_a = [0u8; 8];
            let mut sz_a = [0u8; 8];
            st_a.copy_from_slice(&toc_buf[base + 16..base + 24]);
            sz_a.copy_from_slice(&toc_buf[base + 24..base + 32]);
            let s_start = u64::from_le_bytes(st_a);
            let s_size = u64::from_le_bytes(sz_a);
            let s_end = s_start.saturating_add(s_size).min(logical_size);
            if !sname.is_empty() && s_start < logical_size && s_end > s_start {
                out.push(RawExtractedSpan {
                    format: "usdc_openusd",
                    modality: MorphicModality::PhysicalSensor,
                    modality_label: "spatial_3d",
                    label: format!("usdc:section:{sname}"),
                    summary_text: format!(
                        "OpenUSD Crate section '{sname}' ({s_size} B at offset {s_start}) in {path}"
                    ),
                    byte_start: s_start,
                    byte_end: s_end,
                    t_start_ms: 0,
                    t_end_ms: 0,
                    media_duration_ms: 0,
                    spectral: Vec::new(),
                    visual: Vec::new(),
                    sensor: vec![(s_size as f32).ln_1p(), si as f32],
                    spatial_xyz: None,
                    matter_tags: vec![
                        "medium:usdc_openusd".to_string(),
                        format!("usd_section:{sname}"),
                    ],
                });
            }
        }
    }
    Ok(out)
}

// ── 41 & 42. Genomics BAM (`.bam`) & BCF2 Variants (`.bcf`) + BGZF Blocks ─────

fn is_bgzf_magic(b: &[u8]) -> bool {
    b.len() >= 18
        && b[0..4] == [0x1F, 0x8B, 0x08, 0x04]
        && b[12..16] == [b'B', b'C', 0x02, 0x00]
}

fn extract_bgzf_block_spans(
    bytes: &[u8],
    logical_size: u64,
    path: &str,
    fmt: &'static str,
    prefix: &str,
    max_spans: usize,
) -> Vec<RawExtractedSpan> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    let mut blk_no = 0usize;
    while pos + 18 <= bytes.len() && out.len() < max_spans {
        if bytes[pos..pos + 4] != [0x1F, 0x8B, 0x08, 0x04] {
            break;
        }
        let xlen = u16::from_le_bytes([bytes[pos + 10], bytes[pos + 11]]) as usize;
        if pos + 12 + xlen + 8 > bytes.len() {
            break;
        }
        let mut bsize_opt: Option<usize> = None;
        let mut xp = pos + 12;
        let xend = pos + 12 + xlen;
        while xp + 4 <= xend {
            let si1 = bytes[xp];
            let si2 = bytes[xp + 1];
            let slen = u16::from_le_bytes([bytes[xp + 2], bytes[xp + 3]]) as usize;
            if si1 == b'B' && si2 == b'C' && slen == 2 && xp + 6 <= xend {
                let bsize_m1 = u16::from_le_bytes([bytes[xp + 4], bytes[xp + 5]]) as usize;
                bsize_opt = Some(bsize_m1 + 1);
                break;
            }
            xp += 4 + slen;
        }
        let Some(bsize) = bsize_opt else {
            break;
        };
        if bsize < 20 || pos + bsize > bytes.len() {
            break;
        }
        let isize_off = pos + bsize - 4;
        let uncomp_isize = u32::from_le_bytes([
            bytes[isize_off],
            bytes[isize_off + 1],
            bytes[isize_off + 2],
            bytes[isize_off + 3],
        ]);
        blk_no += 1;
        out.push(RawExtractedSpan {
            format: fmt,
            modality: MorphicModality::PhysicalSensor,
            modality_label: "genomic_alignment",
            label: format!("{prefix}:bgzf_block:{blk_no}"),
            summary_text: format!(
                "{prefix} BGZF block #{blk_no} (compressed={bsize} B, uncompressed={uncomp_isize} B) in {path}"
            ),
            byte_start: pos as u64,
            byte_end: ((pos + bsize) as u64).min(logical_size),
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: Vec::new(),
            sensor: vec![bsize as f32, uncomp_isize as f32],
            spatial_xyz: None,
            matter_tags: vec![
                format!("medium:{fmt}"),
                format!("bgzf_block:{blk_no}"),
            ],
        });
        pos += bsize;
    }
    out
}

fn extract_bam_genomics_spans(
    bytes: &[u8],
    logical_size: u64,
    path: &str,
    max_spans: usize,
) -> Vec<RawExtractedSpan> {
    if is_bgzf_magic(bytes) {
        return extract_bgzf_block_spans(bytes, logical_size, path, "bam_genomics", "bam", max_spans);
    }
    if bytes.len() < 12 || !bytes.starts_with(b"BAM\x01") {
        return Vec::new();
    }
    let l_text = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;
    if 8 + l_text + 4 > bytes.len() {
        return Vec::new();
    }
    let mut pos = 8 + l_text;
    let n_ref = u32::from_le_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]])
        as usize;
    pos += 4;
    let mut ref_names: Vec<String> = Vec::new();
    for _ in 0..n_ref.min(256) {
        if pos + 4 > bytes.len() {
            break;
        }
        let l_name =
            u32::from_le_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]])
                as usize;
        pos += 4;
        if l_name == 0 || pos + l_name + 4 > bytes.len() {
            break;
        }
        let rname = String::from_utf8_lossy(&bytes[pos..pos + l_name - 1]).to_string();
        ref_names.push(rname);
        pos += l_name + 4;
    }

    let hdr_end = pos as u64;
    let mut out = vec![RawExtractedSpan {
        format: "bam_genomics",
        modality: MorphicModality::PhysicalSensor,
        modality_label: "genomic_alignment",
        label: format!("bam:header:{n_ref}refs"),
        summary_text: format!(
            "BAM v1 genomics alignment header (references={n_ref}, sam_header_bytes={l_text}) in {path}"
        ),
        byte_start: 0,
        byte_end: hdr_end,
        t_start_ms: 0,
        t_end_ms: 0,
        media_duration_ms: 0,
        spectral: Vec::new(),
        visual: Vec::new(),
        sensor: vec![n_ref as f32, l_text as f32],
        spatial_xyz: None,
        matter_tags: vec![
            "medium:bam_genomics".to_string(),
            format!("n_ref:{n_ref}"),
        ],
    }];

    let mut rec_no = 0usize;
    while pos + 36 <= bytes.len() && out.len() < max_spans {
        let blk_sz =
            u32::from_le_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]])
                as usize;
        if blk_sz < 32 || pos + 4 + blk_sz > bytes.len() {
            break;
        }
        let ref_id = i32::from_le_bytes([
            bytes[pos + 4],
            bytes[pos + 5],
            bytes[pos + 6],
            bytes[pos + 7],
        ]);
        let g_pos = i32::from_le_bytes([
            bytes[pos + 8],
            bytes[pos + 9],
            bytes[pos + 10],
            bytes[pos + 11],
        ]);
        let mapq = bytes[pos + 13];
        let chrom = if ref_id >= 0 {
            ref_names
                .get(ref_id as usize)
                .cloned()
                .unwrap_or_else(|| format!("ref{ref_id}"))
        } else {
            "unmapped".to_string()
        };
        rec_no += 1;
        out.push(RawExtractedSpan {
            format: "bam_genomics",
            modality: MorphicModality::PhysicalSensor,
            modality_label: "genomic_alignment",
            label: format!("bam:aln:{rec_no}:{chrom}:{g_pos}"),
            summary_text: format!(
                "BAM alignment #{rec_no} at {chrom}:{} (MAPQ={mapq}, {blk_sz} B) in {path}",
                g_pos + 1
            ),
            byte_start: pos as u64,
            byte_end: ((pos + 4 + blk_sz) as u64).min(logical_size),
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: Vec::new(),
            sensor: vec![g_pos as f32, f32::from(mapq), blk_sz as f32],
            spatial_xyz: None,
            matter_tags: vec![
                "medium:bam_genomics".to_string(),
                format!("chrom:{chrom}"),
            ],
        });
        pos += 4 + blk_sz;
    }
    out
}

fn extract_bcf2_variants_spans(
    bytes: &[u8],
    logical_size: u64,
    path: &str,
    max_spans: usize,
) -> Vec<RawExtractedSpan> {
    if is_bgzf_magic(bytes) {
        return extract_bgzf_block_spans(
            bytes,
            logical_size,
            path,
            "bcf2_variants",
            "bcf2",
            max_spans,
        );
    }
    if bytes.len() < 9 || !(bytes.starts_with(b"BCF\x02\x02") || bytes.starts_with(b"BCF\x02\x01"))
    {
        return Vec::new();
    }
    let vmaj = bytes[3];
    let vmin = bytes[4];
    let l_text = u32::from_le_bytes([bytes[5], bytes[6], bytes[7], bytes[8]]) as usize;
    if 9 + l_text > bytes.len() {
        return Vec::new();
    }
    let mut pos = 9 + l_text;
    let mut out = vec![RawExtractedSpan {
        format: "bcf2_variants",
        modality: MorphicModality::PhysicalSensor,
        modality_label: "genomic_variant",
        label: format!("bcf:header:v{vmaj}.{vmin}"),
        summary_text: format!(
            "BCF v{vmaj}.{vmin} binary variant header (vcf_header_bytes={l_text}) in {path}"
        ),
        byte_start: 0,
        byte_end: pos as u64,
        t_start_ms: 0,
        t_end_ms: 0,
        media_duration_ms: 0,
        spectral: Vec::new(),
        visual: Vec::new(),
        sensor: vec![l_text as f32],
        spatial_xyz: None,
        matter_tags: vec![
            "medium:bcf2_variants".to_string(),
            format!("bcf_version:{vmaj}.{vmin}"),
        ],
    }];

    let mut var_idx = 0usize;
    while pos + 32 <= bytes.len() && out.len() < max_spans {
        let l_shared =
            u32::from_le_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]])
                as usize;
        let l_indiv =
            u32::from_le_bytes([bytes[pos + 4], bytes[pos + 5], bytes[pos + 6], bytes[pos + 7]])
                as usize;
        let rec_len = 8usize.saturating_add(l_shared).saturating_add(l_indiv);
        if l_shared < 24 || pos + rec_len > bytes.len() {
            break;
        }
        let chrom_id = i32::from_le_bytes([
            bytes[pos + 8],
            bytes[pos + 9],
            bytes[pos + 10],
            bytes[pos + 11],
        ]);
        let g_pos = i32::from_le_bytes([
            bytes[pos + 12],
            bytes[pos + 13],
            bytes[pos + 14],
            bytes[pos + 15],
        ]);
        let rlen = i32::from_le_bytes([
            bytes[pos + 16],
            bytes[pos + 17],
            bytes[pos + 18],
            bytes[pos + 19],
        ]);
        let qual_raw = f32::from_le_bytes([
            bytes[pos + 20],
            bytes[pos + 21],
            bytes[pos + 22],
            bytes[pos + 23],
        ]);
        let qual = if qual_raw.is_finite() { qual_raw } else { 0.0 };
        var_idx += 1;
        out.push(RawExtractedSpan {
            format: "bcf2_variants",
            modality: MorphicModality::PhysicalSensor,
            modality_label: "genomic_variant",
            label: format!("bcf:var:{var_idx}:chr{chrom_id}:{}", g_pos + 1),
            summary_text: format!(
                "BCF2 variant #{var_idx} at contig={chrom_id} pos={} rlen={rlen} QUAL={qual:.1} ({rec_len} B) in {path}",
                g_pos + 1
            ),
            byte_start: pos as u64,
            byte_end: ((pos + rec_len) as u64).min(logical_size),
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: Vec::new(),
            sensor: vec![g_pos as f32, rlen as f32, qual],
            spatial_xyz: None,
            matter_tags: vec![
                "medium:bcf2_variants".to_string(),
                format!("contig:{chrom_id}"),
            ],
        });
        pos += rec_len;
    }
    out
}

// ── 43. IEEE 1364 VCD RTL / Verilog / FPGA Simulation Waveform (`.vcd`) ───────

fn is_vcd_waveform_magic(b: &[u8]) -> bool {
    let head = &b[..b.len().min(1024)];
    let Ok(s) = std::str::from_utf8(head) else {
        return false;
    };
    (s.contains("$timescale") || s.contains("$date") || s.contains("$version"))
        && (s.contains("$var") || s.contains("$scope") || s.contains("$enddefinitions"))
}

fn extract_vcd_waveform_spans(
    bytes: &[u8],
    logical_size: u64,
    path: &str,
    max_spans: usize,
) -> Vec<RawExtractedSpan> {
    let Ok(text) = std::str::from_utf8(bytes) else {
        return Vec::new();
    };
    if !text.contains("$enddefinitions") && !text.contains("$var") {
        return Vec::new();
    }
    let mut var_count = 0usize;
    let mut timescale_label = "1ns".to_string();
    let mut hdr_end_byte = bytes.len();

    if let Some(ed_pos) = text.find("$enddefinitions") {
        let after = &text[ed_pos..];
        let end_rel = after.find("$end").map(|p| p + 4).unwrap_or(15);
        hdr_end_byte = (ed_pos + end_rel).min(bytes.len());
        while hdr_end_byte < bytes.len()
            && matches!(bytes[hdr_end_byte], b'\r' | b'\n' | b' ' | b'\t')
        {
            hdr_end_byte += 1;
        }
    }
    let hdr_txt = &text[..hdr_end_byte];
    let toks: Vec<&str> = hdr_txt.split_whitespace().collect();
    let mut ti = 0usize;
    while ti < toks.len() {
        if toks[ti] == "$timescale" && ti + 1 < toks.len() && toks[ti + 1] != "$end" {
            timescale_label = if ti + 2 < toks.len() && toks[ti + 2] != "$end" {
                format!("{}{}", toks[ti + 1], toks[ti + 2])
            } else {
                toks[ti + 1].to_string()
            };
        } else if toks[ti] == "$var" {
            var_count += 1;
        }
        ti += 1;
    }

    let mut out = vec![RawExtractedSpan {
        format: "vcd_waveform",
        modality: MorphicModality::PhysicalSensor,
        modality_label: "rtl_waveform",
        label: format!("vcd:header:{var_count}signals:{timescale_label}"),
        summary_text: format!(
            "IEEE 1364 VCD RTL simulation header (signals={var_count}, timescale={timescale_label}) in {path}"
        ),
        byte_start: 0,
        byte_end: hdr_end_byte.max(1) as u64,
        t_start_ms: 0,
        t_end_ms: 0,
        media_duration_ms: 0,
        spectral: Vec::new(),
        visual: Vec::new(),
        sensor: vec![var_count as f32],
        spatial_xyz: None,
        matter_tags: vec![
            "medium:vcd_waveform".to_string(),
            format!("timescale:{timescale_label}"),
        ],
    }];

    // Slice value-change body at `#<sim_tick>` timestamp markers
    if hdr_end_byte < bytes.len() && out.len() < max_spans {
        let mut cur_off = hdr_end_byte;
        let mut win_start_off: Option<usize> = None;
        let mut win_start_tick: u64 = 0;
        let mut last_tick: u64 = 0;
        let mut transitions: usize = 0;
        let mut win_idx = 0usize;

        for raw_line in text[hdr_end_byte..].split_inclusive('\n') {
            let trimmed = raw_line.trim();
            if let Some(tick_str) = trimmed.strip_prefix('#')
                && let Ok(tick) = tick_str.parse::<u64>()
            {
                if let Some(ws) = win_start_off
                    && cur_off > ws
                    && transitions >= 4
                    && out.len() < max_spans
                {
                    win_idx += 1;
                    out.push(RawExtractedSpan {
                        format: "vcd_waveform",
                        modality: MorphicModality::PhysicalSensor,
                        modality_label: "rtl_waveform",
                        label: format!("vcd:window:{win_idx}:t{win_start_tick}_{tick}"),
                        summary_text: format!(
                            "VCD waveform window #{win_idx} (#{win_start_tick}..#{tick}, {transitions} signal transitions) in {path}"
                        ),
                        byte_start: ws as u64,
                        byte_end: (cur_off as u64).min(logical_size),
                        t_start_ms: win_start_tick,
                        t_end_ms: tick.max(win_start_tick + 1),
                        media_duration_ms: tick.max(win_start_tick + 1),
                        spectral: Vec::new(),
                        visual: Vec::new(),
                        sensor: vec![transitions as f32, (tick - win_start_tick) as f32],
                        spatial_xyz: None,
                        matter_tags: vec!["medium:vcd_waveform".to_string()],
                    });
                    win_start_off = Some(cur_off);
                    win_start_tick = tick;
                    transitions = 0;
                } else if win_start_off.is_none() {
                    win_start_off = Some(cur_off);
                    win_start_tick = tick;
                }
                last_tick = tick;
            } else if !trimmed.is_empty() && !trimmed.starts_with('$') {
                transitions += 1;
            }
            cur_off += raw_line.len();
        }

        let final_ws = win_start_off.unwrap_or(hdr_end_byte);
        if bytes.len() > final_ws && out.len() < max_spans {
            win_idx += 1;
            let end_t = last_tick.max(win_start_tick + 1);
            out.push(RawExtractedSpan {
                format: "vcd_waveform",
                modality: MorphicModality::PhysicalSensor,
                modality_label: "rtl_waveform",
                label: format!("vcd:window:{win_idx}:t{win_start_tick}_{end_t}"),
                summary_text: format!(
                    "VCD waveform window #{win_idx} (#{win_start_tick}..#{end_t}, {transitions} signal transitions) in {path}"
                ),
                byte_start: final_ws as u64,
                byte_end: logical_size,
                t_start_ms: win_start_tick,
                t_end_ms: end_t,
                media_duration_ms: end_t,
                spectral: Vec::new(),
                visual: Vec::new(),
                sensor: vec![transitions as f32],
                spatial_xyz: None,
                matter_tags: vec!["medium:vcd_waveform".to_string()],
            });
        }
    }
    out
}


// ── 44. ONNX Protobuf ML Inference Graph & Initializer Weights (`.onnx`) ─────

fn pb_read_varint(buf: &[u8], mut pos: usize) -> Option<(u64, usize)> {
    let mut val = 0u64;
    let mut shift = 0u32;
    for _ in 0..10 {
        let b = *buf.get(pos)?;
        pos += 1;
        val |= u64::from(b & 0x7F) << shift;
        if (b & 0x80) == 0 {
            return Some((val, pos));
        }
        shift += 7;
    }
    None
}

fn pb_skip_field(buf: &[u8], wire_type: u64, pos: usize) -> Option<usize> {
    match wire_type {
        0 => pb_read_varint(buf, pos).map(|(_, next)| next),
        1 => pos.checked_add(8).filter(|&e| e <= buf.len()),
        2 => {
            let (len_u64, p2) = pb_read_varint(buf, pos)?;
            let len = usize::try_from(len_u64).ok()?;
            p2.checked_add(len).filter(|&e| e <= buf.len())
        }
        5 => pos.checked_add(4).filter(|&e| e <= buf.len()),
        _ => None,
    }
}

fn extract_onnx_model_spans(
    bytes: &[u8],
    logical_size: u64,
    path: &str,
    max_spans: usize,
) -> Vec<RawExtractedSpan> {
    if bytes.len() < 4 {
        return Vec::new();
    }
    let mut ir_version: u64 = 0;
    let mut producer = String::new();
    let mut graph_range: Option<(usize, usize)> = None;
    let mut opset_ver: u64 = 0;
    let mut pos = 0usize;

    while pos < bytes.len() {
        let Some((tag, p1)) = pb_read_varint(bytes, pos) else {
            break;
        };
        let field_num = tag >> 3;
        let wire_type = tag & 7;
        match (field_num, wire_type) {
            (1, 0) => {
                let Some((v, p2)) = pb_read_varint(bytes, p1) else {
                    break;
                };
                ir_version = v;
                pos = p2;
            }
            (2, 2) => {
                let Some((slen, p2)) = pb_read_varint(bytes, p1) else {
                    break;
                };
                let sl = slen as usize;
                if p2.saturating_add(sl) > bytes.len() {
                    break;
                }
                producer = String::from_utf8_lossy(&bytes[p2..p2 + sl]).to_string();
                pos = p2 + sl;
            }
            (7, 2) => {
                let Some((glen, p2)) = pb_read_varint(bytes, p1) else {
                    break;
                };
                let gl = glen as usize;
                let gend = p2.saturating_add(gl).min(bytes.len());
                graph_range = Some((p2, gend));
                pos = gend;
            }
            (8, 2) => {
                let Some((olen, p2)) = pb_read_varint(bytes, p1) else {
                    break;
                };
                let ol = olen as usize;
                let oend = p2.saturating_add(ol).min(bytes.len());
                let mut op_pos = p2;
                while op_pos < oend {
                    let Some((otag, op1)) = pb_read_varint(bytes, op_pos) else {
                        break;
                    };
                    if (otag >> 3) == 2 && (otag & 7) == 0 {
                        if let Some((ov, op2)) = pb_read_varint(bytes, op1) {
                            opset_ver = ov;
                            op_pos = op2;
                            continue;
                        }
                    }
                    let Some(next_op) = pb_skip_field(bytes, otag & 7, op1) else {
                        break;
                    };
                    op_pos = next_op;
                }
                pos = oend;
            }
            _ => {
                let Some(next_p) = pb_skip_field(bytes, wire_type, p1) else {
                    break;
                };
                pos = next_p;
            }
        }
    }

    if ir_version == 0 && graph_range.is_none() {
        return Vec::new();
    }
    let prod_label = if producer.is_empty() {
        "onnx".to_string()
    } else {
        producer.clone()
    };
    let hdr_end = graph_range.map_or(bytes.len().min(64), |(gs, _)| gs.max(1));
    let mut out = vec![RawExtractedSpan {
        format: "onnx_model",
        modality: MorphicModality::PhysicalSensor,
        modality_label: "neural_graph",
        label: format!("onnx:model:ir{ir_version}:opset{opset_ver}"),
        summary_text: format!(
            "ONNX ModelProto (ir_version={ir_version}, opset={opset_ver}, producer='{prod_label}') in {path}"
        ),
        byte_start: 0,
        byte_end: (hdr_end as u64).min(logical_size),
        t_start_ms: 0,
        t_end_ms: 0,
        media_duration_ms: 0,
        spectral: Vec::new(),
        visual: Vec::new(),
        sensor: vec![ir_version as f32, opset_ver as f32],
        spatial_xyz: None,
        matter_tags: vec![
            "medium:onnx_model".to_string(),
            format!("onnx_ir:{ir_version}"),
            format!("producer:{prod_label}"),
        ],
    }];

    if let Some((gs, ge)) = graph_range {
        let mut gpos = gs;
        let mut node_idx = 0usize;
        let mut init_idx = 0usize;
        while gpos < ge && out.len() < max_spans {
            let field_start = gpos;
            let Some((gtag, gp1)) = pb_read_varint(bytes, gpos) else {
                break;
            };
            let gf = gtag >> 3;
            let gw = gtag & 7;
            if gw == 2 && (gf == 1 || gf == 5) {
                let Some((mlen, gp2)) = pb_read_varint(bytes, gp1) else {
                    break;
                };
                let mend = gp2.saturating_add(mlen as usize).min(ge);
                if gf == 1 {
                    // NodeProto: 3=name, 4=op_type
                    let mut n_name = String::new();
                    let mut op_type = String::from("Op");
                    let mut np = gp2;
                    while np < mend {
                        let Some((ntag, np1)) = pb_read_varint(bytes, np) else {
                            break;
                        };
                        if (ntag & 7) == 2 && matches!(ntag >> 3, 3 | 4) {
                            let Some((sl, np2)) = pb_read_varint(bytes, np1) else {
                                break;
                            };
                            let send = np2.saturating_add(sl as usize).min(mend);
                            let s = String::from_utf8_lossy(&bytes[np2..send]).to_string();
                            if (ntag >> 3) == 3 {
                                n_name = s;
                            } else {
                                op_type = s;
                            }
                            np = send;
                        } else {
                            let Some(nx) = pb_skip_field(bytes, ntag & 7, np1) else {
                                break;
                            };
                            np = nx;
                        }
                    }
                    node_idx += 1;
                    let lbl_name = if n_name.is_empty() {
                        format!("node_{node_idx}")
                    } else {
                        n_name
                    };
                    out.push(RawExtractedSpan {
                        format: "onnx_model",
                        modality: MorphicModality::PhysicalSensor,
                        modality_label: "neural_op",
                        label: format!("onnx:node:{op_type}:{lbl_name}"),
                        summary_text: format!(
                            "ONNX operator '{op_type}' ({lbl_name}, {} B) in {path}",
                            mend - field_start
                        ),
                        byte_start: field_start as u64,
                        byte_end: (mend as u64).min(logical_size),
                        t_start_ms: 0,
                        t_end_ms: 0,
                        media_duration_ms: 0,
                        spectral: Vec::new(),
                        visual: Vec::new(),
                        sensor: vec![node_idx as f32, (mend - field_start) as f32],
                        spatial_xyz: None,
                        matter_tags: vec![
                            "medium:onnx_model".to_string(),
                            format!("onnx_op:{op_type}"),
                        ],
                    });
                } else {
                    // TensorProto initializer: 1=dims, 2=data_type, 8=name
                    let mut t_name = String::new();
                    let mut dtype = 0u64;
                    let mut tp = gp2;
                    while tp < mend {
                        let Some((ttag, tp1)) = pb_read_varint(bytes, tp) else {
                            break;
                        };
                        match (ttag >> 3, ttag & 7) {
                            (2, 0) => {
                                let Some((dt, tp2)) = pb_read_varint(bytes, tp1) else {
                                    break;
                                };
                                dtype = dt;
                                tp = tp2;
                            }
                            (8, 2) => {
                                let Some((sl, tp2)) = pb_read_varint(bytes, tp1) else {
                                    break;
                                };
                                let send = tp2.saturating_add(sl as usize).min(mend);
                                t_name = String::from_utf8_lossy(&bytes[tp2..send]).to_string();
                                tp = send;
                            }
                            _ => {
                                let Some(nx) = pb_skip_field(bytes, ttag & 7, tp1) else {
                                    break;
                                };
                                tp = nx;
                            }
                        }
                    }
                    init_idx += 1;
                    let t_lbl = if t_name.is_empty() {
                        format!("tensor_{init_idx}")
                    } else {
                        t_name
                    };
                    out.push(RawExtractedSpan {
                        format: "onnx_model",
                        modality: MorphicModality::PhysicalSensor,
                        modality_label: "neural_weight",
                        label: format!("onnx:tensor:{t_lbl}"),
                        summary_text: format!(
                            "ONNX initializer tensor '{t_lbl}' (dtype={dtype}, {} B) in {path}",
                            mend - field_start
                        ),
                        byte_start: field_start as u64,
                        byte_end: (mend as u64).min(logical_size),
                        t_start_ms: 0,
                        t_end_ms: 0,
                        media_duration_ms: 0,
                        spectral: Vec::new(),
                        visual: Vec::new(),
                        sensor: vec![dtype as f32, (mend - field_start) as f32],
                        spatial_xyz: None,
                        matter_tags: vec![
                            "medium:onnx_model".to_string(),
                            format!("tensor:{t_lbl}"),
                        ],
                    });
                }
                gpos = mend;
            } else {
                let Some(nx) = pb_skip_field(bytes, gw, gp1) else {
                    break;
                };
                gpos = nx;
            }
        }
    }
    out
}

// ── 45. Autodesk / Kaydara Binary FBX 3D Rigging & Animation (`.fbx`) ────────

fn is_fbx_binary_magic(b: &[u8]) -> bool {
    b.len() >= 27 && &b[0..21] == b"Kaydara FBX Binary  \x00"
}

fn extract_fbx_binary_spans(
    bytes: &[u8],
    logical_size: u64,
    path: &str,
    max_spans: usize,
) -> Vec<RawExtractedSpan> {
    if !is_fbx_binary_magic(bytes) {
        return Vec::new();
    }
    let version = u32::from_le_bytes([bytes[23], bytes[24], bytes[25], bytes[26]]);
    let is_64 = version >= 7500;
    let mut out = vec![RawExtractedSpan {
        format: "fbx_binary",
        modality: MorphicModality::PhysicalSensor,
        modality_label: "3d_rig_animation",
        label: format!("fbx:header:v{version}"),
        summary_text: format!("Kaydara Binary FBX v{version} scene header (27 B) in {path}"),
        byte_start: 0,
        byte_end: 27,
        t_start_ms: 0,
        t_end_ms: 0,
        media_duration_ms: 0,
        spectral: Vec::new(),
        visual: Vec::new(),
        sensor: vec![version as f32],
        spatial_xyz: Some([0.0, 0.0, 0.0]),
        matter_tags: vec![
            "medium:fbx_binary".to_string(),
            format!("fbx_version:{version}"),
        ],
    }];

    let mut pos = 27usize;
    let hdr_bytes = if is_64 { 25usize } else { 13usize };
    while pos.saturating_add(hdr_bytes) <= bytes.len() && out.len() < max_spans {
        let (end_off, num_props, name_len) = if is_64 {
            let mut e = [0u8; 8];
            let mut np = [0u8; 8];
            e.copy_from_slice(&bytes[pos..pos + 8]);
            np.copy_from_slice(&bytes[pos + 8..pos + 16]);
            (u64::from_le_bytes(e), u64::from_le_bytes(np), bytes[pos + 24] as usize)
        } else {
            let e = u32::from_le_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]])
                as u64;
            let np = u32::from_le_bytes([
                bytes[pos + 4],
                bytes[pos + 5],
                bytes[pos + 6],
                bytes[pos + 7],
            ]) as u64;
            (e, np, bytes[pos + 12] as usize)
        };
        if end_off == 0 && name_len == 0 {
            break;
        }
        let name_start = pos + hdr_bytes;
        let name_end = name_start.saturating_add(name_len);
        if name_end > bytes.len() || (end_off as usize) <= pos {
            break;
        }
        let node_name = String::from_utf8_lossy(&bytes[name_start..name_end]).to_string();
        let clamped_end = end_off.min(logical_size);
        out.push(RawExtractedSpan {
            format: "fbx_binary",
            modality: MorphicModality::PhysicalSensor,
            modality_label: "3d_rig_animation",
            label: format!("fbx:node:{node_name}"),
            summary_text: format!(
                "FBX v{version} node '{node_name}' (props={num_props}, {} B) in {path}",
                clamped_end.saturating_sub(pos as u64)
            ),
            byte_start: pos as u64,
            byte_end: clamped_end,
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: Vec::new(),
            sensor: vec![num_props as f32, (clamped_end - pos as u64) as f32],
            spatial_xyz: Some([0.0, 0.0, 0.0]),
            matter_tags: vec![
                "medium:fbx_binary".to_string(),
                format!("fbx_node:{node_name}"),
            ],
        });
        if (end_off as usize) > bytes.len() {
            break;
        }
        pos = end_off as usize;
    }
    out
}

// ── 46. Blender DNA Scene & BHead Block Indexer (`.blend`) ───────────────────

fn extract_blender_blend_spans(
    bytes: &[u8],
    logical_size: u64,
    path: &str,
    max_spans: usize,
) -> Vec<RawExtractedSpan> {
    if bytes.len() < 12 || !bytes.starts_with(b"BLENDER") {
        return Vec::new();
    }
    let ptr_ch = bytes[7];
    let end_ch = bytes[8];
    let is_64 = ptr_ch != b'_';
    let le = end_ch != b'V';
    let ver_str = String::from_utf8_lossy(&bytes[9..12]).trim().to_string();
    let ptr_bits = if is_64 { 64 } else { 32 };

    let mut out = vec![RawExtractedSpan {
        format: "blender_blend",
        modality: MorphicModality::PhysicalSensor,
        modality_label: "3d_dcc_scene",
        label: format!("blend:header:v{ver_str}:{ptr_bits}bit"),
        summary_text: format!(
            "Blender .blend header (version={ver_str}, {ptr_bits}-bit, little_endian={le}) in {path}"
        ),
        byte_start: 0,
        byte_end: 12,
        t_start_ms: 0,
        t_end_ms: 0,
        media_duration_ms: 0,
        spectral: Vec::new(),
        visual: Vec::new(),
        sensor: vec![ptr_bits as f32],
        spatial_xyz: Some([0.0, 0.0, 0.0]),
        matter_tags: vec![
            "medium:blender_blend".to_string(),
            format!("blend_ver:{ver_str}"),
        ],
    }];

    if !matches!(ptr_ch, b'-' | b'_') {
        return out;
    }
    let bhead_len = if is_64 { 24usize } else { 20usize };
    let mut pos = 12usize;
    let mut blk_idx = 0usize;

    while pos.saturating_add(bhead_len) <= bytes.len() && out.len() < max_spans {
        let code_raw = &bytes[pos..pos + 4];
        let code_trim = String::from_utf8_lossy(code_raw)
            .trim_end_matches('\0')
            .trim()
            .to_string();
        let data_len = if le {
            u32::from_le_bytes([
                bytes[pos + 4],
                bytes[pos + 5],
                bytes[pos + 6],
                bytes[pos + 7],
            ]) as usize
        } else {
            u32::from_be_bytes([
                bytes[pos + 4],
                bytes[pos + 5],
                bytes[pos + 6],
                bytes[pos + 7],
            ]) as usize
        };
        let nr_off = if is_64 { pos + 20 } else { pos + 16 };
        let nr = if le {
            u32::from_le_bytes([
                bytes[nr_off],
                bytes[nr_off + 1],
                bytes[nr_off + 2],
                bytes[nr_off + 3],
            ])
        } else {
            u32::from_be_bytes([
                bytes[nr_off],
                bytes[nr_off + 1],
                bytes[nr_off + 2],
                bytes[nr_off + 3],
            ])
        };
        let blk_end = pos.saturating_add(bhead_len).saturating_add(data_len);
        if code_trim == "ENDB" {
            out.push(RawExtractedSpan {
                format: "blender_blend",
                modality: MorphicModality::PhysicalSensor,
                modality_label: "3d_dcc_scene",
                label: "blend:block:ENDB".to_string(),
                summary_text: format!("Blender ENDB sentinel block in {path}"),
                byte_start: pos as u64,
                byte_end: (blk_end as u64).min(logical_size),
                t_start_ms: 0,
                t_end_ms: 0,
                media_duration_ms: 0,
                spectral: Vec::new(),
                visual: Vec::new(),
                sensor: vec![0.0],
                spatial_xyz: None,
                matter_tags: vec!["medium:blender_blend".to_string()],
            });
            break;
        }
        if code_trim.is_empty() || blk_end > bytes.len() {
            break;
        }
        if code_trim != "DATA" || out.len() <= 8 {
            blk_idx += 1;
            out.push(RawExtractedSpan {
                format: "blender_blend",
                modality: MorphicModality::PhysicalSensor,
                modality_label: "3d_dcc_scene",
                label: format!("blend:block:{code_trim}:{blk_idx}"),
                summary_text: format!(
                    "Blender BHead '{code_trim}' (structs={nr}, payload={data_len} B) in {path}"
                ),
                byte_start: pos as u64,
                byte_end: (blk_end as u64).min(logical_size),
                t_start_ms: 0,
                t_end_ms: 0,
                media_duration_ms: 0,
                spectral: Vec::new(),
                visual: Vec::new(),
                sensor: vec![nr as f32, data_len as f32],
                spatial_xyz: Some([0.0, 0.0, 0.0]),
                matter_tags: vec![
                    "medium:blender_blend".to_string(),
                    format!("blend_code:{code_trim}"),
                ],
            });
        }
        pos = blk_end;
    }
    out
}

// ── 47. Apache ORC Columnar Lakehouse PostScript & Stripe Indexer (`.orc`) ───

fn extract_apache_orc_sparse(
    world_rt: &WorldRuntime,
    world: &str,
    path: &str,
    max_spans: usize,
) -> Result<Vec<RawExtractedSpan>, QueryErrorResponse> {
    let Some((head, logical_size)) = world_rt.read_effective_range(world, path, 0, 16)? else {
        return Ok(Vec::new());
    };
    if head.len() < 4 || !head.starts_with(b"ORC") || logical_size < 6 {
        return Ok(Vec::new());
    }
    let tail_read = logical_size.min(65_536);
    let tail_off = logical_size - tail_read;
    let Some((tail, _)) = world_rt.read_effective_range(world, path, tail_off, tail_read as usize)?
    else {
        return Ok(Vec::new());
    };
    if tail.len() < 2 {
        return Ok(Vec::new());
    }
    let ps_len = *tail.last().unwrap_or(&0) as usize;
    if ps_len == 0 || ps_len + 1 > tail.len() {
        return Ok(Vec::new());
    }
    let ps_slice_start = tail.len() - 1 - ps_len;
    let ps_slice = &tail[ps_slice_start..tail.len() - 1];
    let ps_file_start = logical_size - 1 - (ps_len as u64);

    // Parse ORC PostScript Protobuf: 1=footerLength (varint), 2=compression (varint)
    let mut footer_len: u64 = 0;
    let mut comp_kind: u64 = 0;
    let mut p = 0usize;
    while p < ps_slice.len() {
        let Some((tag, p1)) = pb_read_varint(ps_slice, p) else {
            break;
        };
        match (tag >> 3, tag & 7) {
            (1, 0) => {
                let Some((fl, p2)) = pb_read_varint(ps_slice, p1) else {
                    break;
                };
                footer_len = fl;
                p = p2;
            }
            (2, 0) => {
                let Some((ck, p2)) = pb_read_varint(ps_slice, p1) else {
                    break;
                };
                comp_kind = ck;
                p = p2;
            }
            _ => {
                let Some(nx) = pb_skip_field(ps_slice, tag & 7, p1) else {
                    break;
                };
                p = nx;
            }
        }
    }
    let comp_name = match comp_kind {
        0 => "NONE",
        1 => "ZLIB",
        2 => "SNAPPY",
        3 => "LZO",
        4 => "LZ4",
        5 => "ZSTD",
        _ => "CUSTOM",
    };
    let footer_start = ps_file_start.saturating_sub(footer_len).max(3);
    let mut out = Vec::new();
    if footer_start > 3 {
        out.push(RawExtractedSpan {
            format: "apache_orc",
            modality: MorphicModality::PhysicalSensor,
            modality_label: "columnar_lakehouse",
            label: "orc:stripes_body".to_string(),
            summary_text: format!(
                "Apache ORC columnar stripe body (compression={comp_name}, {} B) in {path}",
                footer_start - 3
            ),
            byte_start: 3,
            byte_end: footer_start,
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: Vec::new(),
            sensor: vec![(footer_start - 3) as f32, comp_kind as f32],
            spatial_xyz: None,
            matter_tags: vec![
                "medium:apache_orc".to_string(),
                format!("orc_codec:{comp_name}"),
            ],
        });
    }
    // If uncompressed Footer fits in `tail`, also parse `StripeInformation` (field 3) & `numberOfRows` (field 6)
    if comp_kind == 0
        && footer_len > 0
        && (footer_len as usize) <= ps_slice_start
        && out.len() < max_spans
    {
        let f_slice = &tail[ps_slice_start - (footer_len as usize)..ps_slice_start];
        let mut num_rows: u64 = 0;
        let mut fp = 0usize;
        let mut stripe_idx = 0usize;
        while fp < f_slice.len() && out.len() + 1 < max_spans {
            let Some((ftag, fp1)) = pb_read_varint(f_slice, fp) else {
                break;
            };
            match (ftag >> 3, ftag & 7) {
                (3, 2) => {
                    let Some((slen, fp2)) = pb_read_varint(f_slice, fp1) else {
                        break;
                    };
                    let send = fp2.saturating_add(slen as usize).min(f_slice.len());
                    let (mut s_off, mut i_len, mut d_len, mut sf_len, mut s_rows) =
                        (0u64, 0u64, 0u64, 0u64, 0u64);
                    let mut sp = fp2;
                    while sp < send {
                        let Some((stag, sp1)) = pb_read_varint(f_slice, sp) else {
                            break;
                        };
                        if (stag & 7) == 0 {
                            let Some((sv, sp2)) = pb_read_varint(f_slice, sp1) else {
                                break;
                            };
                            match stag >> 3 {
                                1 => s_off = sv,
                                2 => i_len = sv,
                                3 => d_len = sv,
                                4 => sf_len = sv,
                                5 => s_rows = sv,
                                _ => {}
                            }
                            sp = sp2;
                        } else {
                            let Some(nx) = pb_skip_field(f_slice, stag & 7, sp1) else {
                                break;
                            };
                            sp = nx;
                        }
                    }
                    let s_total = i_len.saturating_add(d_len).saturating_add(sf_len);
                    if s_off >= 3 && s_total > 0 {
                        stripe_idx += 1;
                        out.push(RawExtractedSpan {
                            format: "apache_orc",
                            modality: MorphicModality::PhysicalSensor,
                            modality_label: "columnar_lakehouse",
                            label: format!("orc:stripe:{stripe_idx}"),
                            summary_text: format!(
                                "Apache ORC stripe #{stripe_idx} (rows={s_rows}, {s_total} B) in {path}"
                            ),
                            byte_start: s_off.min(logical_size),
                            byte_end: s_off.saturating_add(s_total).min(logical_size),
                            t_start_ms: 0,
                            t_end_ms: 0,
                            media_duration_ms: 0,
                            spectral: Vec::new(),
                            visual: Vec::new(),
                            sensor: vec![s_rows as f32, s_total as f32],
                            spatial_xyz: None,
                            matter_tags: vec!["medium:apache_orc".to_string()],
                        });
                    }
                    fp = send;
                }
                (6, 0) => {
                    let Some((nr, fp2)) = pb_read_varint(f_slice, fp1) else {
                        break;
                    };
                    num_rows = nr;
                    fp = fp2;
                }
                _ => {
                    let Some(nx) = pb_skip_field(f_slice, ftag & 7, fp1) else {
                        break;
                    };
                    fp = nx;
                }
            }
        }
        let _ = num_rows;
    }
    out.push(RawExtractedSpan {
        format: "apache_orc",
        modality: MorphicModality::PhysicalSensor,
        modality_label: "columnar_lakehouse",
        label: format!("orc:footer_postscript:{comp_name}"),
        summary_text: format!(
            "Apache ORC Footer ({footer_len} B) + PostScript ({ps_len} B, codec={comp_name}) in {path}"
        ),
        byte_start: footer_start,
        byte_end: logical_size,
        t_start_ms: 0,
        t_end_ms: 0,
        media_duration_ms: 0,
        spectral: Vec::new(),
        visual: Vec::new(),
        sensor: vec![footer_len as f32, ps_len as f32],
        spatial_xyz: None,
        matter_tags: vec![
            "medium:apache_orc".to_string(),
            format!("orc_codec:{comp_name}"),
        ],
    });
    Ok(out)
}

// ── 48. RFC 8878 Zstandard Frames & Seekable Frame Table (`.zst`, `.zstd`) ───

fn is_zstd_magic(b: &[u8]) -> bool {
    if b.len() < 4 {
        return false;
    }
    let m = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
    m == 0xFD2F_B528 || (0x184D_2A50..=0x184D_2A5F).contains(&m)
}

fn extract_zstd_seekable_sparse(
    world_rt: &WorldRuntime,
    world: &str,
    path: &str,
    max_spans: usize,
) -> Result<Vec<RawExtractedSpan>, QueryErrorResponse> {
    let Some((head, logical_size)) = world_rt.read_effective_range(world, path, 0, 65_536)? else {
        return Ok(Vec::new());
    };
    if !is_zstd_magic(&head) {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();

    // Check tail for Zstd Seekable Format footer (`0x8F92EAB1` at `logical_size - 4`)
    if logical_size >= 17 {
        let tail_len = logical_size.min(65_536);
        let tail_off = logical_size - tail_len;
        if let Some((tail, _)) =
            world_rt.read_effective_range(world, path, tail_off, tail_len as usize)?
            && tail.len() >= 9
        {
            let tl = tail.len();
            let seek_magic =
                u32::from_le_bytes([tail[tl - 4], tail[tl - 3], tail[tl - 2], tail[tl - 1]]);
            if seek_magic == 0x8F92_EAB1 {
                let sfd = tail[tl - 5];
                let has_checksum = (sfd & 0x80) != 0;
                let entry_size = if has_checksum { 12usize } else { 8usize };
                let num_frames =
                    u32::from_le_bytes([tail[tl - 9], tail[tl - 8], tail[tl - 7], tail[tl - 6]])
                        as usize;
                let table_bytes = num_frames.saturating_mul(entry_size);
                if table_bytes + 9 <= tl {
                    let entries_start = tl - 9 - table_bytes;
                    let mut comp_cursor: u64 = 0;
                    for fi in 0..num_frames.min(max_spans.saturating_sub(1)) {
                        let eo = entries_start + fi * entry_size;
                        let c_size = u32::from_le_bytes([
                            tail[eo],
                            tail[eo + 1],
                            tail[eo + 2],
                            tail[eo + 3],
                        ]) as u64;
                        let d_size = u32::from_le_bytes([
                            tail[eo + 4],
                            tail[eo + 5],
                            tail[eo + 6],
                            tail[eo + 7],
                        ]) as u64;
                        let frame_end = comp_cursor.saturating_add(c_size).min(logical_size);
                        out.push(RawExtractedSpan {
                            format: "zstd_seekable",
                            modality: MorphicModality::PhysicalSensor,
                            modality_label: "compressed_frame",
                            label: format!("zstd:frame:{fi}"),
                            summary_text: format!(
                                "Zstandard seekable frame #{fi} (compressed={c_size} B, decompressed={d_size} B) in {path}"
                            ),
                            byte_start: comp_cursor,
                            byte_end: frame_end,
                            t_start_ms: 0,
                            t_end_ms: 0,
                            media_duration_ms: 0,
                            spectral: Vec::new(),
                            visual: Vec::new(),
                            sensor: vec![c_size as f32, d_size as f32],
                            spatial_xyz: None,
                            matter_tags: vec!["medium:zstd_seekable".to_string()],
                        });
                        comp_cursor = frame_end;
                    }
                    let seek_frame_start =
                        (tail_off + entries_start as u64).saturating_sub(8);
                    out.push(RawExtractedSpan {
                        format: "zstd_seekable",
                        modality: MorphicModality::PhysicalSensor,
                        modality_label: "compressed_frame",
                        label: format!("zstd:seek_table:{num_frames}frames"),
                        summary_text: format!(
                            "Zstandard skippable seek-table index (frames={num_frames}, checksum={has_checksum}) in {path}"
                        ),
                        byte_start: seek_frame_start,
                        byte_end: logical_size,
                        t_start_ms: 0,
                        t_end_ms: 0,
                        media_duration_ms: 0,
                        spectral: Vec::new(),
                        visual: Vec::new(),
                        sensor: vec![num_frames as f32],
                        spatial_xyz: None,
                        matter_tags: vec!["medium:zstd_seekable".to_string()],
                    });
                    return Ok(out);
                }
            }
        }
    }

    // Standard RFC 8878 Zstd frame header inspection at byte 0
    let m0 = u32::from_le_bytes([head[0], head[1], head[2], head[3]]);
    if m0 == 0xFD2F_B528 && head.len() >= 5 {
        let fhd = head[4];
        let fcs_flag = fhd >> 6;
        let single_seg = ((fhd >> 5) & 1) != 0;
        let has_crc = ((fhd >> 2) & 1) != 0;
        let did_flag = fhd & 3;
        let win_bytes = if single_seg { 0usize } else { 1usize };
        let did_bytes = match did_flag {
            0 => 0usize,
            1 => 1,
            2 => 2,
            _ => 4,
        };
        let fcs_bytes = match fcs_flag {
            0 => usize::from(single_seg),
            1 => 2,
            2 => 4,
            _ => 8,
        };
        let fcs_off = 5 + win_bytes + did_bytes;
        let mut content_size: u64 = 0;
        if fcs_bytes > 0 && fcs_off + fcs_bytes <= head.len() {
            content_size = match fcs_bytes {
                1 => u64::from(head[fcs_off]),
                2 => u64::from(u16::from_le_bytes([head[fcs_off], head[fcs_off + 1]])) + 256,
                4 => u64::from(u32::from_le_bytes([
                    head[fcs_off],
                    head[fcs_off + 1],
                    head[fcs_off + 2],
                    head[fcs_off + 3],
                ])),
                8 => {
                    let mut a = [0u8; 8];
                    a.copy_from_slice(&head[fcs_off..fcs_off + 8]);
                    u64::from_le_bytes(a)
                }
                _ => 0,
            };
        }
        out.push(RawExtractedSpan {
            format: "zstd_seekable",
            modality: MorphicModality::PhysicalSensor,
            modality_label: "compressed_frame",
            label: "zstd:rfc8878_frame0".to_string(),
            summary_text: format!(
                "RFC 8878 Zstandard frame (compressed={logical_size} B, content_size={content_size} B, checksum={has_crc}) in {path}"
            ),
            byte_start: 0,
            byte_end: logical_size,
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: Vec::new(),
            sensor: vec![logical_size as f32, content_size as f32],
            spatial_xyz: None,
            matter_tags: vec![
                "medium:zstd_seekable".to_string(),
                format!("zstd_crc:{has_crc}"),
            ],
        });
    } else {
        out.push(RawExtractedSpan {
            format: "zstd_seekable",
            modality: MorphicModality::PhysicalSensor,
            modality_label: "compressed_frame",
            label: "zstd:skippable_frame".to_string(),
            summary_text: format!("Zstandard skippable frame ({logical_size} B) in {path}"),
            byte_start: 0,
            byte_end: logical_size,
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: Vec::new(),
            sensor: vec![logical_size as f32],
            spatial_xyz: None,
            matter_tags: vec!["medium:zstd_seekable".to_string()],
        });
    }
    Ok(out)
}

// ── 49. Ogg Opus / Vorbis Audio Bitstream Pages (`.ogg`, `.opus`, `.oga`) ────

fn extract_ogg_opus_vorbis_spans(
    bytes: &[u8],
    logical_size: u64,
    path: &str,
    window_ms: u64,
    max_spans: usize,
) -> Vec<RawExtractedSpan> {
    if bytes.len() < 27 || !bytes.starts_with(b"OggS") {
        return Vec::new();
    }
    let mut codec = "ogg_bitstream";
    let mut sample_rate: u32 = 48_000;
    let mut channels: u8 = 2;
    let mut pages: Vec<(usize, usize, u64, u32)> = Vec::new();
    let mut pos = 0usize;

    while pos + 27 <= bytes.len() {
        if &bytes[pos..pos + 4] != b"OggS" {
            break;
        }
        let mut gp_arr = [0u8; 8];
        gp_arr.copy_from_slice(&bytes[pos + 6..pos + 14]);
        let granule_pos = u64::from_le_bytes(gp_arr);
        let serial = u32::from_le_bytes([
            bytes[pos + 14],
            bytes[pos + 15],
            bytes[pos + 16],
            bytes[pos + 17],
        ]);
        let n_segs = bytes[pos + 26] as usize;
        let seg_tbl_end = pos + 27 + n_segs;
        if seg_tbl_end > bytes.len() {
            break;
        }
        let body_len: usize = bytes[pos + 27..seg_tbl_end]
            .iter()
            .map(|&b| b as usize)
            .sum();
        let page_end = seg_tbl_end.saturating_add(body_len);
        if page_end > bytes.len() {
            break;
        }
        let body = &bytes[seg_tbl_end..page_end];
        if pages.is_empty() {
            if body.len() >= 16 && body.starts_with(b"OpusHead") {
                codec = "opus";
                channels = body[9].max(1);
                sample_rate = 48_000;
            } else if body.len() >= 16 && body.starts_with(b"\x01vorbis") {
                codec = "vorbis";
                channels = body[11].max(1);
                let sr = u32::from_le_bytes([body[12], body[13], body[14], body[15]]);
                if sr > 0 {
                    sample_rate = sr;
                }
            }
        }
        pages.push((pos, page_end, granule_pos, serial));
        pos = page_end;
    }

    if pages.is_empty() {
        return Vec::new();
    }
    let max_granule = pages
        .iter()
        .filter_map(|&(_, _, gp, _)| (gp != u64::MAX).then_some(gp))
        .max()
        .unwrap_or(0);
    let total_dur_ms = (max_granule.saturating_mul(1_000)) / u64::from(sample_rate.max(1));

    let mut out = vec![RawExtractedSpan {
        format: "ogg_opus_vorbis",
        modality: MorphicModality::Audio,
        modality_label: "audio",
        label: format!("ogg:bos:{codec}:{sample_rate}hz:{channels}ch"),
        summary_text: format!(
            "Ogg {codec} BOS header (rate={sample_rate} Hz, channels={channels}, pages={}) in {path}",
            pages.len()
        ),
        byte_start: 0,
        byte_end: (pages[0].1 as u64).min(logical_size),
        t_start_ms: 0,
        t_end_ms: 0,
        media_duration_ms: total_dur_ms,
        spectral: vec![sample_rate as f32, f32::from(channels)],
        visual: Vec::new(),
        sensor: Vec::new(),
        spatial_xyz: None,
        matter_tags: vec![
            "medium:ogg_opus_vorbis".to_string(),
            format!("audio_codec:{codec}"),
        ],
    }];

    // Coalesce audio packet pages into `>= window_ms` seekable temporal spans
    let mut win_byte_start: Option<usize> = None;
    let mut win_t_start_ms: u64 = 0;
    let mut last_t_ms: u64 = 0;
    let mut win_idx = 0usize;

    for &(p_start, p_end, gp, _) in pages.iter().skip(1) {
        if out.len() >= max_spans {
            break;
        }
        if win_byte_start.is_none() {
            win_byte_start = Some(p_start);
            win_t_start_ms = last_t_ms;
        }
        if gp != u64::MAX && gp > 0 {
            let cur_ms = (gp.saturating_mul(1_000)) / u64::from(sample_rate.max(1));
            last_t_ms = cur_ms.max(last_t_ms);
            if last_t_ms.saturating_sub(win_t_start_ms) >= window_ms {
                if let Some(ws) = win_byte_start.take() {
                    win_idx += 1;
                    out.push(RawExtractedSpan {
                        format: "ogg_opus_vorbis",
                        modality: MorphicModality::Audio,
                        modality_label: "audio",
                        label: format!("ogg:{codec}:win_{win_idx}:{win_t_start_ms}_{last_t_ms}ms"),
                        summary_text: format!(
                            "Ogg {codec} audio window #{win_idx} ({win_t_start_ms}..{last_t_ms} ms, {} B) in {path}",
                            p_end - ws
                        ),
                        byte_start: ws as u64,
                        byte_end: (p_end as u64).min(logical_size),
                        t_start_ms: win_t_start_ms,
                        t_end_ms: last_t_ms.max(win_t_start_ms + 1),
                        media_duration_ms: total_dur_ms.max(last_t_ms),
                        spectral: vec![sample_rate as f32, f32::from(channels)],
                        visual: Vec::new(),
                        sensor: Vec::new(),
                        spatial_xyz: None,
                        matter_tags: vec![
                            "medium:ogg_opus_vorbis".to_string(),
                            format!("audio_codec:{codec}"),
                        ],
                    });
                }
            }
        }
    }
    if let Some(ws) = win_byte_start
        && out.len() < max_spans
    {
        let last_end = pages.last().map_or(bytes.len(), |p| p.1);
        let t_end = last_t_ms.max(win_t_start_ms + 1);
        win_idx += 1;
        out.push(RawExtractedSpan {
            format: "ogg_opus_vorbis",
            modality: MorphicModality::Audio,
            modality_label: "audio",
            label: format!("ogg:{codec}:win_{win_idx}:{win_t_start_ms}_{t_end}ms"),
            summary_text: format!(
                "Ogg {codec} audio window #{win_idx} ({win_t_start_ms}..{t_end} ms, {} B) in {path}",
                last_end - ws
            ),
            byte_start: ws as u64,
            byte_end: (last_end as u64).min(logical_size),
            t_start_ms: win_t_start_ms,
            t_end_ms: t_end,
            media_duration_ms: total_dur_ms.max(t_end),
            spectral: vec![sample_rate as f32, f32::from(channels)],
            visual: Vec::new(),
            sensor: Vec::new(),
            spatial_xyz: None,
            matter_tags: vec![
                "medium:ogg_opus_vorbis".to_string(),
                format!("audio_codec:{codec}"),
            ],
        });
    }
    out
}

// ── 50. RIFF WebP Lossy / Lossless / Animated Raster (`.webp`) ───────────────

fn is_webp_riff_magic(b: &[u8]) -> bool {
    b.len() >= 12 && &b[0..4] == b"RIFF" && &b[8..12] == b"WEBP"
}

fn extract_webp_riff_spans(
    bytes: &[u8],
    logical_size: u64,
    path: &str,
    max_spans: usize,
) -> Vec<RawExtractedSpan> {
    if !is_webp_riff_magic(bytes) {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut pos = 12usize;
    let mut canvas_w: u32 = 0;
    let mut canvas_h: u32 = 0;

    while pos + 8 <= bytes.len() && out.len() < max_spans {
        let fourcc = &bytes[pos..pos + 4];
        let tag = String::from_utf8_lossy(fourcc).trim().to_string();
        let ch_len = u32::from_le_bytes([
            bytes[pos + 4],
            bytes[pos + 5],
            bytes[pos + 6],
            bytes[pos + 7],
        ]) as usize;
        let payload_start = pos + 8;
        let payload_end = payload_start.saturating_add(ch_len).min(bytes.len());
        let payload = &bytes[payload_start..payload_end];

        if fourcc == b"VP8X" && payload.len() >= 10 {
            canvas_w = (u32::from(payload[4])
                | (u32::from(payload[5]) << 8)
                | (u32::from(payload[6]) << 16))
                + 1;
            canvas_h = (u32::from(payload[7])
                | (u32::from(payload[8]) << 8)
                | (u32::from(payload[9]) << 16))
                + 1;
        } else if fourcc == b"VP8 "
            && payload.len() >= 10
            && payload[3] == 0x9D
            && payload[4] == 0x01
            && payload[5] == 0x2A
        {
            canvas_w = u32::from(u16::from_le_bytes([payload[6], payload[7]]) & 0x3FFF);
            canvas_h = u32::from(u16::from_le_bytes([payload[8], payload[9]]) & 0x3FFF);
        } else if fourcc == b"VP8L" && payload.len() >= 5 && payload[0] == 0x2F {
            let bits = u32::from_le_bytes([payload[1], payload[2], payload[3], payload[4]]);
            canvas_w = (bits & 0x3FFF) + 1;
            canvas_h = ((bits >> 14) & 0x3FFF) + 1;
        }

        out.push(RawExtractedSpan {
            format: "webp_riff",
            modality: MorphicModality::Image,
            modality_label: "image",
            label: format!("webp:{tag}"),
            summary_text: format!(
                "WebP '{tag}' chunk ({canvas_w}x{canvas_h}, {ch_len} B) in {path}"
            ),
            byte_start: pos as u64,
            byte_end: (payload_end as u64).min(logical_size),
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: vec![canvas_w as f32, canvas_h as f32, ch_len as f32],
            sensor: Vec::new(),
            spatial_xyz: None,
            matter_tags: vec![
                "medium:webp_riff".to_string(),
                format!("webp_chunk:{tag}"),
                format!("dims:{canvas_w}x{canvas_h}"),
            ],
        });

        let padded = ch_len + (ch_len & 1);
        let next_pos = payload_start.saturating_add(padded);
        if next_pos <= pos {
            break;
        }
        pos = next_pos;
    }
    out
}

// ── 51. JVM Classfile (`0xCAFEBABE`) & Android Dalvik (`.dex`) Bytecode ──────

fn is_jvm_or_dex_magic(b: &[u8]) -> bool {
    if b.len() >= 8 && &b[0..4] == b"dex\n" && b[7] == 0 {
        return true;
    }
    if b.len() >= 10 && b[0..4] == [0xCA, 0xFE, 0xBA, 0xBE] && !is_macho_magic(b) {
        let major = u16::from_be_bytes([b[6], b[7]]);
        return major >= 45;
    }
    false
}

fn extract_jvm_dex_bytecode_spans(
    bytes: &[u8],
    logical_size: u64,
    path: &str,
    max_spans: usize,
) -> Vec<RawExtractedSpan> {
    // Branch A: Android Dalvik Executable (`.dex`, 112-byte header)
    if bytes.len() >= 112 && &bytes[0..4] == b"dex\n" && bytes[7] == 0 {
        let ver = String::from_utf8_lossy(&bytes[4..7]).to_string();
        let rd32 = |o: usize| -> u32 {
            u32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]])
        };
        let str_cnt = rd32(56);
        let str_off = u64::from(rd32(60));
        let method_cnt = rd32(88);
        let method_off = u64::from(rd32(92));
        let class_cnt = rd32(96);
        let class_off = u64::from(rd32(100));
        let data_size = u64::from(rd32(104));
        let data_off = u64::from(rd32(108));

        let mut out = vec![RawExtractedSpan {
            format: "jvm_dex_bytecode",
            modality: MorphicModality::PhysicalSensor,
            modality_label: "bytecode_module",
            label: format!("dex:header:v{ver}:{class_cnt}classes:{method_cnt}methods"),
            summary_text: format!(
                "Android Dalvik DEX v{ver} header (classes={class_cnt}, methods={method_cnt}, strings={str_cnt}) in {path}"
            ),
            byte_start: 0,
            byte_end: 112.min(logical_size),
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: Vec::new(),
            sensor: vec![class_cnt as f32, method_cnt as f32, str_cnt as f32],
            spatial_xyz: None,
            matter_tags: vec![
                "medium:jvm_dex_bytecode".to_string(),
                format!("dex_ver:{ver}"),
            ],
        }];

        let sections = [
            ("string_ids", str_off, u64::from(str_cnt) * 4),
            ("method_ids", method_off, u64::from(method_cnt) * 8),
            ("class_defs", class_off, u64::from(class_cnt) * 32),
            ("bytecode_data", data_off, data_size),
        ];
        for (name, off, blen) in sections {
            if out.len() >= max_spans {
                break;
            }
            if off >= 112 && blen > 0 && off < logical_size {
                out.push(RawExtractedSpan {
                    format: "jvm_dex_bytecode",
                    modality: MorphicModality::PhysicalSensor,
                    modality_label: "bytecode_module",
                    label: format!("dex:{name}"),
                    summary_text: format!("Android DEX section '{name}' ({blen} B) in {path}"),
                    byte_start: off,
                    byte_end: off.saturating_add(blen).min(logical_size),
                    t_start_ms: 0,
                    t_end_ms: 0,
                    media_duration_ms: 0,
                    spectral: Vec::new(),
                    visual: Vec::new(),
                    sensor: vec![blen as f32],
                    spatial_xyz: None,
                    matter_tags: vec![
                        "medium:jvm_dex_bytecode".to_string(),
                        format!("dex_sec:{name}"),
                    ],
                });
            }
        }
        return out;
    }

    // Branch B: JVM Classfile (`0xCAFEBABE`, `major_version >= 45`)
    if bytes.len() < 10 || bytes[0..4] != [0xCA, 0xFE, 0xBA, 0xBE] || is_macho_magic(bytes) {
        return Vec::new();
    }
    let minor = u16::from_be_bytes([bytes[4], bytes[5]]);
    let major = u16::from_be_bytes([bytes[6], bytes[7]]);
    if major < 45 {
        return Vec::new();
    }
    let cp_count = u16::from_be_bytes([bytes[8], bytes[9]]) as usize;
    let java_ver = major.saturating_sub(44);

    // Walk `cp_info[1..cp_count]` to find exact end of JVM constant pool
    let mut pos = 10usize;
    let mut idx = 1usize;
    let mut cp_valid = true;
    while idx < cp_count {
        let Some(&tag) = bytes.get(pos) else {
            cp_valid = false;
            break;
        };
        pos += 1;
        let step = match tag {
            1 => {
                if pos + 2 > bytes.len() {
                    cp_valid = false;
                    break;
                }
                let ulen = u16::from_be_bytes([bytes[pos], bytes[pos + 1]]) as usize;
                2 + ulen
            }
            3 | 4 | 9 | 10 | 11 | 12 | 17 | 18 => 4,
            5 | 6 => {
                idx += 1; // Long / Double occupy two constant-pool slots per JVMS §4.4.5
                8
            }
            7 | 8 | 16 | 19 | 20 => 2,
            15 => 3,
            _ => {
                cp_valid = false;
                break;
            }
        };
        if pos.saturating_add(step) > bytes.len() {
            cp_valid = false;
            break;
        }
        pos += step;
        idx += 1;
    }

    let cp_end = if cp_valid {
        (pos as u64).min(logical_size)
    } else {
        logical_size
    };
    let mut out = vec![RawExtractedSpan {
        format: "jvm_dex_bytecode",
        modality: MorphicModality::PhysicalSensor,
        modality_label: "bytecode_module",
        label: format!("jvm:constant_pool:java{java_ver}"),
        summary_text: format!(
            "JVM Classfile v{major}.{minor} (Java {java_ver}, cp_entries={cp_count}) constant pool in {path}"
        ),
        byte_start: 0,
        byte_end: cp_end.max(10.min(logical_size)),
        t_start_ms: 0,
        t_end_ms: 0,
        media_duration_ms: 0,
        spectral: Vec::new(),
        visual: Vec::new(),
        sensor: vec![major as f32, cp_count as f32],
        spatial_xyz: None,
        matter_tags: vec![
            "medium:jvm_dex_bytecode".to_string(),
            format!("jvm_major:{major}"),
        ],
    }];

    if cp_valid && pos + 8 <= bytes.len() && out.len() < max_spans {
        let access_flags = u16::from_be_bytes([bytes[pos], bytes[pos + 1]]);
        let iface_cnt = u16::from_be_bytes([bytes[pos + 6], bytes[pos + 7]]) as usize;
        let fields_pos = pos + 8 + iface_cnt * 2;
        let fields_cnt = if fields_pos + 2 <= bytes.len() {
            u16::from_be_bytes([bytes[fields_pos], bytes[fields_pos + 1]])
        } else {
            0
        };
        out.push(RawExtractedSpan {
            format: "jvm_dex_bytecode",
            modality: MorphicModality::PhysicalSensor,
            modality_label: "bytecode_module",
            label: "jvm:class_members_bytecode".to_string(),
            summary_text: format!(
                "JVM Classfile body (access=0x{access_flags:04x}, interfaces={iface_cnt}, fields={fields_cnt}) in {path}"
            ),
            byte_start: pos as u64,
            byte_end: logical_size,
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: Vec::new(),
            sensor: vec![f32::from(fields_cnt), f32::from(iface_cnt as u16)],
            spatial_xyz: None,
            matter_tags: vec!["medium:jvm_dex_bytecode".to_string()],
        });
    }
    out
}

// ── 52. Adobe Photoshop / PSB Layered Compositing Document (`.psd`, `.psb`) ──

fn is_psd_photoshop_magic(b: &[u8]) -> bool {
    if b.len() < 26 || &b[0..4] != b"8BPS" {
        return false;
    }
    let ver = u16::from_be_bytes([b[4], b[5]]);
    matches!(ver, 1 | 2)
}

fn extract_psd_photoshop_spans(
    bytes: &[u8],
    logical_size: u64,
    path: &str,
    max_spans: usize,
) -> Vec<RawExtractedSpan> {
    if !is_psd_photoshop_magic(bytes) {
        return Vec::new();
    }
    let ver = u16::from_be_bytes([bytes[4], bytes[5]]);
    let channels = u16::from_be_bytes([bytes[12], bytes[13]]);
    let height = u32::from_be_bytes([bytes[14], bytes[15], bytes[16], bytes[17]]);
    let width = u32::from_be_bytes([bytes[18], bytes[19], bytes[20], bytes[21]]);
    let depth = u16::from_be_bytes([bytes[22], bytes[23]]);
    let color_mode_code = u16::from_be_bytes([bytes[24], bytes[25]]);
    let color_mode = match color_mode_code {
        0 => "bitmap",
        1 => "grayscale",
        2 => "indexed",
        3 => "rgb",
        4 => "cmyk",
        7 => "multichannel",
        8 => "duotone",
        9 => "lab",
        _ => "custom",
    };
    let kind_name = if ver == 2 { "PSB" } else { "PSD" };

    let mut out = vec![RawExtractedSpan {
        format: "psd_photoshop",
        modality: MorphicModality::Image,
        modality_label: "image",
        label: format!("psd:header:v{ver}:{width}x{height}:{channels}ch:{color_mode}"),
        summary_text: format!(
            "Adobe {kind_name} v{ver} header ({width}x{height}, {channels}ch, {depth}-bit {color_mode}) in {path}"
        ),
        byte_start: 0,
        byte_end: 26.min(logical_size),
        t_start_ms: 0,
        t_end_ms: 0,
        media_duration_ms: 0,
        spectral: Vec::new(),
        visual: vec![width as f32, height as f32, f32::from(channels), f32::from(depth)],
        sensor: Vec::new(),
        spatial_xyz: None,
        matter_tags: vec![
            "medium:psd_photoshop".to_string(),
            format!("psd_version:{ver}"),
            format!("color_mode:{color_mode}"),
        ],
    }];

    let mut pos = 26usize;
    // Section 2: Color Mode Data (4-byte BE length)
    if pos + 4 <= bytes.len() {
        let cm_len =
            u32::from_be_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]])
                as usize;
        let sec_end = (pos + 4).saturating_add(cm_len);
        if cm_len > 0 && out.len() < max_spans {
            out.push(RawExtractedSpan {
                format: "psd_photoshop",
                modality: MorphicModality::Image,
                modality_label: "image",
                label: "psd:color_mode_data".to_string(),
                summary_text: format!("Adobe {kind_name} color mode data ({cm_len} B) in {path}"),
                byte_start: pos as u64,
                byte_end: (sec_end as u64).min(logical_size),
                t_start_ms: 0,
                t_end_ms: 0,
                media_duration_ms: 0,
                spectral: Vec::new(),
                visual: vec![cm_len as f32],
                sensor: Vec::new(),
                spatial_xyz: None,
                matter_tags: vec!["medium:psd_photoshop".to_string()],
            });
        }
        pos = sec_end;
    }

    // Section 3: Image Resources (`8BIM` blocks, 4-byte BE length)
    if pos + 4 <= bytes.len() {
        let ir_len =
            u32::from_be_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]])
                as usize;
        let sec_end = (pos + 4).saturating_add(ir_len);
        if ir_len > 0 && out.len() < max_spans {
            out.push(RawExtractedSpan {
                format: "psd_photoshop",
                modality: MorphicModality::Image,
                modality_label: "image",
                label: "psd:image_resources_8bim".to_string(),
                summary_text: format!(
                    "Adobe {kind_name} 8BIM image resources ({ir_len} B) in {path}"
                ),
                byte_start: pos as u64,
                byte_end: (sec_end as u64).min(logical_size),
                t_start_ms: 0,
                t_end_ms: 0,
                media_duration_ms: 0,
                spectral: Vec::new(),
                visual: vec![ir_len as f32],
                sensor: Vec::new(),
                spatial_xyz: None,
                matter_tags: vec!["medium:psd_photoshop".to_string()],
            });
        }
        pos = sec_end;
    }

    // Section 4: Layer & Mask Information (`u32` BE in v1 PSD, `u64` BE in v2 PSB)
    let lm_hdr_bytes = if ver == 2 { 8usize } else { 4usize };
    if pos + lm_hdr_bytes <= bytes.len() {
        let lm_len: u64 = if ver == 2 {
            let mut a = [0u8; 8];
            a.copy_from_slice(&bytes[pos..pos + 8]);
            u64::from_be_bytes(a)
        } else {
            u64::from(u32::from_be_bytes([
                bytes[pos],
                bytes[pos + 1],
                bytes[pos + 2],
                bytes[pos + 3],
            ]))
        };
        let sec_end_u64 = (pos as u64)
            .saturating_add(lm_hdr_bytes as u64)
            .saturating_add(lm_len);
        if lm_len > 0 && out.len() < max_spans {
            out.push(RawExtractedSpan {
                format: "psd_photoshop",
                modality: MorphicModality::Image,
                modality_label: "image",
                label: "psd:layer_and_mask_tree".to_string(),
                summary_text: format!(
                    "Adobe {kind_name} layer & mask tree ({lm_len} B) in {path}"
                ),
                byte_start: pos as u64,
                byte_end: sec_end_u64.min(logical_size),
                t_start_ms: 0,
                t_end_ms: 0,
                media_duration_ms: 0,
                spectral: Vec::new(),
                visual: vec![lm_len as f32],
                sensor: Vec::new(),
                spatial_xyz: None,
                matter_tags: vec!["medium:psd_photoshop".to_string()],
            });
        }
        if sec_end_u64 < logical_size && out.len() < max_spans {
            out.push(RawExtractedSpan {
                format: "psd_photoshop",
                modality: MorphicModality::Image,
                modality_label: "image",
                label: "psd:composite_image_data".to_string(),
                summary_text: format!(
                    "Adobe {kind_name} composite pixel planes ({} B) in {path}",
                    logical_size - sec_end_u64
                ),
                byte_start: sec_end_u64,
                byte_end: logical_size,
                t_start_ms: 0,
                t_end_ms: 0,
                media_duration_ms: 0,
                spectral: Vec::new(),
                visual: vec![width as f32, height as f32],
                sensor: Vec::new(),
                spatial_xyz: None,
                matter_tags: vec!["medium:psd_photoshop".to_string()],
            });
        }
    }
    out
}

// ── 53. OpenType / TrueType `sfnt` & WOFF2 Web Typography (`.ttf`, `.otf`, `.woff2`) ──

fn is_opentype_or_woff2_magic(b: &[u8]) -> bool {
    if b.len() >= 44 && &b[0..4] == b"wOF2" {
        return true;
    }
    if b.len() >= 12
        && (b[0..4] == [0x00, 0x01, 0x00, 0x00] || &b[0..4] == b"OTTO" || &b[0..4] == b"true")
    {
        let n_tables = u16::from_be_bytes([b[4], b[5]]);
        return (1..=256).contains(&n_tables);
    }
    false
}

fn extract_opentype_woff2_spans(
    bytes: &[u8],
    logical_size: u64,
    path: &str,
    max_spans: usize,
) -> Vec<RawExtractedSpan> {
    if bytes.len() >= 48 && &bytes[0..4] == b"wOF2" {
        let flavor_tag = if bytes[4..8] == [0x00, 0x01, 0x00, 0x00] {
            "truetype"
        } else if &bytes[4..8] == b"OTTO" {
            "cff_opentype"
        } else {
            "sfnt"
        };
        let num_tables = u16::from_be_bytes([bytes[12], bytes[13]]);
        let total_sfnt = u32::from_be_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
        let total_comp = u32::from_be_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
        let meta_off = u32::from_be_bytes([bytes[28], bytes[29], bytes[30], bytes[31]]) as u64;
        let meta_len = u32::from_be_bytes([bytes[32], bytes[33], bytes[34], bytes[35]]) as u64;

        let mut out = vec![RawExtractedSpan {
            format: "opentype_woff2",
            modality: MorphicModality::Written,
            modality_label: "typography_font",
            label: format!("woff2:header:{flavor_tag}:{num_tables}tables"),
            summary_text: format!(
                "WOFF2 web font ({flavor_tag}, tables={num_tables}, compressed={total_comp} B, sfnt={total_sfnt} B) in {path}"
            ),
            byte_start: 0,
            byte_end: 48.min(logical_size),
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: vec![f32::from(num_tables), total_comp as f32, total_sfnt as f32],
            sensor: Vec::new(),
            spatial_xyz: None,
            matter_tags: vec![
                "medium:opentype_woff2".to_string(),
                format!("font_flavor:{flavor_tag}"),
            ],
        }];

        let stream_end = if meta_off > 48 && meta_off <= logical_size {
            meta_off
        } else {
            logical_size
        };
        if stream_end > 48 && out.len() < max_spans {
            out.push(RawExtractedSpan {
                format: "opentype_woff2",
                modality: MorphicModality::Written,
                modality_label: "typography_font",
                label: "woff2:brotli_glyph_tables".to_string(),
                summary_text: format!(
                    "WOFF2 table directory & Brotli-compressed glyph stream ({} B) in {path}",
                    stream_end - 48
                ),
                byte_start: 48,
                byte_end: stream_end,
                t_start_ms: 0,
                t_end_ms: 0,
                media_duration_ms: 0,
                spectral: Vec::new(),
                visual: vec![(stream_end - 48) as f32],
                sensor: Vec::new(),
                spatial_xyz: None,
                matter_tags: vec!["medium:opentype_woff2".to_string()],
            });
        }
        if meta_len > 0 && meta_off >= 48 && meta_off < logical_size && out.len() < max_spans {
            out.push(RawExtractedSpan {
                format: "opentype_woff2",
                modality: MorphicModality::Written,
                modality_label: "typography_font",
                label: "woff2:extended_metadata".to_string(),
                summary_text: format!("WOFF2 extended XML metadata ({meta_len} B) in {path}"),
                byte_start: meta_off,
                byte_end: meta_off.saturating_add(meta_len).min(logical_size),
                t_start_ms: 0,
                t_end_ms: 0,
                media_duration_ms: 0,
                spectral: Vec::new(),
                visual: vec![meta_len as f32],
                sensor: Vec::new(),
                spatial_xyz: None,
                matter_tags: vec!["medium:opentype_woff2".to_string()],
            });
        }
        return out;
    }

    if !is_opentype_or_woff2_magic(bytes) {
        return Vec::new();
    }
    let flavor = if &bytes[0..4] == b"OTTO" {
        "cff_otf"
    } else {
        "truetype_ttf"
    };
    let num_tables = u16::from_be_bytes([bytes[4], bytes[5]]) as usize;
    let dir_end = 12usize.saturating_add(num_tables * 16);
    let mut out = vec![RawExtractedSpan {
        format: "opentype_woff2",
        modality: MorphicModality::Written,
        modality_label: "typography_font",
        label: format!("sfnt:directory:{flavor}:{num_tables}tables"),
        summary_text: format!(
            "OpenType/TrueType sfnt directory ({flavor}, tables={num_tables}) in {path}"
        ),
        byte_start: 0,
        byte_end: (dir_end as u64).min(logical_size),
        t_start_ms: 0,
        t_end_ms: 0,
        media_duration_ms: 0,
        spectral: Vec::new(),
        visual: vec![num_tables as f32],
        sensor: Vec::new(),
        spatial_xyz: None,
        matter_tags: vec![
            "medium:opentype_woff2".to_string(),
            format!("font_flavor:{flavor}"),
        ],
    }];

    for ti in 0..num_tables {
        if out.len() >= max_spans {
            break;
        }
        let rec_off = 12 + ti * 16;
        if rec_off + 16 > bytes.len() {
            break;
        }
        let raw_tag = &bytes[rec_off..rec_off + 4];
        if !raw_tag.iter().all(|b| (0x20..=0x7E).contains(b)) {
            continue;
        }
        let tag = String::from_utf8_lossy(raw_tag).trim().to_string();
        let t_off = u32::from_be_bytes([
            bytes[rec_off + 8],
            bytes[rec_off + 9],
            bytes[rec_off + 10],
            bytes[rec_off + 11],
        ]) as u64;
        let t_len = u32::from_be_bytes([
            bytes[rec_off + 12],
            bytes[rec_off + 13],
            bytes[rec_off + 14],
            bytes[rec_off + 15],
        ]) as u64;
        if t_len > 0 && t_off < logical_size {
            out.push(RawExtractedSpan {
                format: "opentype_woff2",
                modality: MorphicModality::Written,
                modality_label: "typography_font",
                label: format!("sfnt:table:{tag}"),
                summary_text: format!(
                    "OpenType '{tag}' table ({t_len} B @ offset {t_off}) in {path}"
                ),
                byte_start: t_off,
                byte_end: t_off.saturating_add(t_len).min(logical_size),
                t_start_ms: 0,
                t_end_ms: 0,
                media_duration_ms: 0,
                spectral: Vec::new(),
                visual: vec![t_len as f32],
                sensor: Vec::new(),
                spatial_xyz: None,
                matter_tags: vec![
                    "medium:opentype_woff2".to_string(),
                    format!("sfnt_table:{tag}"),
                ],
            });
        }
    }
    out
}

// ── 54. MP3 / ID3v2 Audio Frames & Tag Metadata (`.mp3`) ─────────────────────

fn decode_mpeg_layer3_header(hdr: [u8; 4]) -> Option<(u32, u32, usize, u64, u8)> {
    if hdr[0] != 0xFF || (hdr[1] & 0xE0) != 0xE0 {
        return None;
    }
    let ver_bits = (hdr[1] >> 3) & 0x03;
    let layer_bits = (hdr[1] >> 1) & 0x03;
    if ver_bits == 1 || layer_bits != 1 {
        // Require Layer III (`layer_bits == 0b01`)
        return None;
    }
    let br_idx = ((hdr[2] >> 4) & 0x0F) as usize;
    let sr_idx = ((hdr[2] >> 2) & 0x03) as usize;
    if br_idx == 0 || br_idx == 15 || sr_idx == 3 {
        return None;
    }
    let padding = usize::from((hdr[2] >> 1) & 0x01);
    let ch_mode = (hdr[3] >> 6) & 0x03;
    let channels: u8 = if ch_mode == 3 { 1 } else { 2 };

    const BR_V1_L3: [u32; 16] = [
        0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 0,
    ];
    const BR_V2_L3: [u32; 16] = [
        0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160, 0,
    ];
    let (kbps, sample_rate, samples_per_frame, coeff): (u32, u32, u64, usize) = match ver_bits {
        3 => {
            // MPEG-1 Layer III
            let sr = [44_100u32, 48_000, 32_000][sr_idx];
            (BR_V1_L3[br_idx], sr, 1_152, 144)
        }
        2 => {
            // MPEG-2 Layer III
            let sr = [22_050u32, 24_000, 16_000][sr_idx];
            (BR_V2_L3[br_idx], sr, 576, 72)
        }
        _ => {
            // MPEG-2.5 Layer III
            let sr = [11_025u32, 12_000, 8_000][sr_idx];
            (BR_V2_L3[br_idx], sr, 576, 72)
        }
    };
    let frame_len = (coeff * (kbps as usize) * 1_000) / (sample_rate as usize) + padding;
    if frame_len < 24 {
        return None;
    }
    Some((kbps, sample_rate, frame_len, samples_per_frame, channels))
}

fn is_mp3_id3v2_magic(b: &[u8]) -> bool {
    if b.len() >= 10 && &b[0..3] == b"ID3" && b[3] <= 4 && (b[6] | b[7] | b[8] | b[9]) & 0x80 == 0
    {
        return true;
    }
    if b.len() >= 4 {
        if let Some((_, _, flen, _, _)) = decode_mpeg_layer3_header([b[0], b[1], b[2], b[3]]) {
            if b.len() >= flen + 4 {
                return decode_mpeg_layer3_header([
                    b[flen],
                    b[flen + 1],
                    b[flen + 2],
                    b[flen + 3],
                ])
                .is_some();
            }
            return true;
        }
    }
    false
}

fn extract_mp3_id3v2_spans(
    bytes: &[u8],
    logical_size: u64,
    path: &str,
    window_ms: u64,
    max_spans: usize,
) -> Vec<RawExtractedSpan> {
    let mut out = Vec::new();
    let mut audio_off = 0usize;

    if bytes.len() >= 10
        && &bytes[0..3] == b"ID3"
        && bytes[3] <= 4
        && (bytes[6] | bytes[7] | bytes[8] | bytes[9]) & 0x80 == 0
    {
        let ver_maj = bytes[3];
        let ver_rev = bytes[4];
        let flags = bytes[5];
        let synch_sz = ((usize::from(bytes[6]) << 21)
            | (usize::from(bytes[7]) << 14)
            | (usize::from(bytes[8]) << 7)
            | usize::from(bytes[9]))
            + 10
            + if (flags & 0x10) != 0 { 10 } else { 0 };
        let tag_end = synch_sz.min(bytes.len());
        let mut frame_ids: Vec<String> = Vec::new();
        if (ver_maj == 3 || ver_maj == 4) && tag_end >= 20 {
            let mut fp = 10usize;
            while fp + 10 <= tag_end && frame_ids.len() < 8 {
                let fid = &bytes[fp..fp + 4];
                if !fid.iter().all(|c| c.is_ascii_uppercase() || c.is_ascii_digit()) {
                    break;
                }
                let fsz = if ver_maj == 4 {
                    (usize::from(bytes[fp + 4] & 0x7F) << 21)
                        | (usize::from(bytes[fp + 5] & 0x7F) << 14)
                        | (usize::from(bytes[fp + 6] & 0x7F) << 7)
                        | usize::from(bytes[fp + 7] & 0x7F)
                } else {
                    u32::from_be_bytes([
                        bytes[fp + 4],
                        bytes[fp + 5],
                        bytes[fp + 6],
                        bytes[fp + 7],
                    ]) as usize
                };
                if fsz == 0 {
                    break;
                }
                frame_ids.push(String::from_utf8_lossy(fid).to_string());
                fp = fp.saturating_add(10).saturating_add(fsz);
            }
        }
        let frames_str = if frame_ids.is_empty() {
            "raw".to_string()
        } else {
            frame_ids.join(",")
        };
        out.push(RawExtractedSpan {
            format: "mp3_id3v2",
            modality: MorphicModality::Audio,
            modality_label: "audio",
            label: format!("mp3:id3v2.{ver_maj}.{ver_rev}"),
            summary_text: format!(
                "MP3 ID3v2.{ver_maj}.{ver_rev} metadata tag ({tag_end} B, frames=[{frames_str}]) in {path}"
            ),
            byte_start: 0,
            byte_end: (tag_end as u64).min(logical_size),
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: Vec::new(),
            sensor: vec![tag_end as f32],
            spatial_xyz: None,
            matter_tags: vec![
                "medium:mp3_id3v2".to_string(),
                format!("id3_version:2.{ver_maj}.{ver_rev}"),
            ],
        });
        audio_off = tag_end;
    }

    // Scan MPEG Layer III frames into `>= window_ms` seekable temporal windows
    let mut pos = audio_off;
    while pos + 4 <= bytes.len() {
        if decode_mpeg_layer3_header([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]])
            .is_some()
        {
            break;
        }
        pos += 1;
        if pos.saturating_sub(audio_off) > 8_192 {
            break;
        }
    }

    let mut frames: Vec<(usize, usize, u32, u32, u64, u8)> = Vec::new();
    let mut total_samples: u64 = 0;
    let mut main_sr: u32 = 44_100;
    while pos + 4 <= bytes.len() {
        let Some((kbps, sr, flen, spf, ch)) =
            decode_mpeg_layer3_header([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]])
        else {
            break;
        };
        let fend = (pos + flen).min(bytes.len());
        main_sr = sr;
        total_samples = total_samples.saturating_add(spf);
        frames.push((pos, fend, kbps, sr, spf, ch));
        if fend <= pos {
            break;
        }
        pos = fend;
    }

    if !frames.is_empty() {
        let total_dur_ms = ((total_samples * 1_000) / u64::from(main_sr.max(1))).max(1);
        let mut win_start_b = frames[0].0;
        let mut win_start_samples = 0u64;
        let mut cur_samples = 0u64;
        let mut win_kbps = frames[0].2;
        let win_ch = frames[0].5;
        let mut win_idx = 0usize;

        for &(fs, fe, kbps, sr, spf, _) in &frames {
            if out.len() >= max_spans {
                break;
            }
            if cur_samples == win_start_samples {
                win_start_b = fs;
                win_kbps = kbps;
            }
            cur_samples = cur_samples.saturating_add(spf);
            let t0 = (win_start_samples * 1_000) / u64::from(sr.max(1));
            let t1 = (cur_samples * 1_000) / u64::from(sr.max(1));
            if t1.saturating_sub(t0) >= window_ms {
                win_idx += 1;
                out.push(RawExtractedSpan {
                    format: "mp3_id3v2",
                    modality: MorphicModality::Audio,
                    modality_label: "audio",
                    label: format!("mp3:l3_win_{win_idx}:{t0}_{t1}ms"),
                    summary_text: format!(
                        "MPEG Layer III audio window #{win_idx} ({t0}..{t1} ms, {win_kbps} kbps, {sr} Hz, {win_ch}ch) in {path}"
                    ),
                    byte_start: win_start_b as u64,
                    byte_end: (fe as u64).min(logical_size),
                    t_start_ms: t0,
                    t_end_ms: t1.max(t0 + 1),
                    media_duration_ms: total_dur_ms,
                    spectral: vec![sr as f32, win_kbps as f32, f32::from(win_ch)],
                    visual: Vec::new(),
                    sensor: Vec::new(),
                    spatial_xyz: None,
                    matter_tags: vec![
                        "medium:mp3_id3v2".to_string(),
                        format!("bitrate_kbps:{win_kbps}"),
                    ],
                });
                win_start_samples = cur_samples;
            }
        }
        if cur_samples > win_start_samples && out.len() < max_spans {
            let last_fe = frames.last().map_or(bytes.len(), |f| f.1);
            let t0 = (win_start_samples * 1_000) / u64::from(main_sr.max(1));
            let t1 = ((cur_samples * 1_000) / u64::from(main_sr.max(1))).max(t0 + 1);
            win_idx += 1;
            out.push(RawExtractedSpan {
                format: "mp3_id3v2",
                modality: MorphicModality::Audio,
                modality_label: "audio",
                label: format!("mp3:l3_win_{win_idx}:{t0}_{t1}ms"),
                summary_text: format!(
                    "MPEG Layer III audio window #{win_idx} ({t0}..{t1} ms, {win_kbps} kbps, {main_sr} Hz, {win_ch}ch) in {path}"
                ),
                byte_start: win_start_b as u64,
                byte_end: (last_fe as u64).min(logical_size),
                t_start_ms: t0,
                t_end_ms: t1,
                media_duration_ms: total_dur_ms.max(t1),
                spectral: vec![main_sr as f32, win_kbps as f32, f32::from(win_ch)],
                visual: Vec::new(),
                sensor: Vec::new(),
                spatial_xyz: None,
                matter_tags: vec![
                    "medium:mp3_id3v2".to_string(),
                    format!("bitrate_kbps:{win_kbps}"),
                ],
            });
        }
    }
    out
}

// ── 55. 7-Zip (`7z`) & XZ (`\xFD7zXZ\x00`) LZMA2 Archive / Stream Indexer ────

fn is_sevenz_or_xz_magic(b: &[u8]) -> bool {
    (b.len() >= 6 && b[0..6] == [0x37, 0x7A, 0xBC, 0xAF, 0x27, 0x1C])
        || (b.len() >= 6 && b[0..6] == [0xFD, b'7', b'z', b'X', b'Z', 0x00])
}

fn extract_sevenz_xz_sparse(
    world_rt: &WorldRuntime,
    world: &str,
    path: &str,
    max_spans: usize,
) -> Result<Vec<RawExtractedSpan>, QueryErrorResponse> {
    let Some((head, total_bytes)) = world_rt.read_effective_range(world, path, 0, 64)? else {
        return Ok(Vec::new());
    };
    // Branch A: 7z Signature Header (`32` bytes)
    if head.len() >= 32 && head[0..6] == [0x37, 0x7A, 0xBC, 0xAF, 0x27, 0x1C] {
        let ver_maj = head[6];
        let ver_min = head[7];
        let mut nho = [0u8; 8];
        nho.copy_from_slice(&head[12..20]);
        let next_hdr_off = u64::from_le_bytes(nho);
        let mut nhs = [0u8; 8];
        nhs.copy_from_slice(&head[20..28]);
        let next_hdr_sz = u64::from_le_bytes(nhs);

        let mut out = vec![RawExtractedSpan {
            format: "sevenz_xz",
            modality: MorphicModality::PhysicalSensor,
            modality_label: "archive_entry",
            label: format!("7z:signature_header:v{ver_maj}.{ver_min}"),
            summary_text: format!(
                "7-Zip v{ver_maj}.{ver_min} signature header (next_hdr_off={next_hdr_off}, next_hdr_sz={next_hdr_sz} B) in {path}"
            ),
            byte_start: 0,
            byte_end: 32.min(total_bytes),
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: Vec::new(),
            sensor: vec![total_bytes as f32, next_hdr_sz as f32],
            spatial_xyz: None,
            matter_tags: vec![
                "medium:sevenz_xz".to_string(),
                "container:7z".to_string(),
            ],
        }];

        let dir_start = 32u64.saturating_add(next_hdr_off);
        if next_hdr_off > 0 && dir_start <= total_bytes && out.len() < max_spans {
            out.push(RawExtractedSpan {
                format: "sevenz_xz",
                modality: MorphicModality::PhysicalSensor,
                modality_label: "archive_entry",
                label: "7z:packed_lzma_streams".to_string(),
                summary_text: format!(
                    "7-Zip solid packed LZMA/LZMA2 streams ({next_hdr_off} B) in {path}"
                ),
                byte_start: 32,
                byte_end: dir_start,
                t_start_ms: 0,
                t_end_ms: 0,
                media_duration_ms: 0,
                spectral: Vec::new(),
                visual: Vec::new(),
                sensor: vec![next_hdr_off as f32],
                spatial_xyz: None,
                matter_tags: vec!["medium:sevenz_xz".to_string()],
            });
        }
        if next_hdr_sz > 0 && dir_start < total_bytes && out.len() < max_spans {
            out.push(RawExtractedSpan {
                format: "sevenz_xz",
                modality: MorphicModality::PhysicalSensor,
                modality_label: "archive_entry",
                label: "7z:next_header_directory".to_string(),
                summary_text: format!(
                    "7-Zip tail metadata directory ({next_hdr_sz} B @ {dir_start}) in {path}"
                ),
                byte_start: dir_start,
                byte_end: dir_start.saturating_add(next_hdr_sz).min(total_bytes),
                t_start_ms: 0,
                t_end_ms: 0,
                media_duration_ms: 0,
                spectral: Vec::new(),
                visual: Vec::new(),
                sensor: vec![next_hdr_sz as f32],
                spatial_xyz: None,
                matter_tags: vec!["medium:sevenz_xz".to_string()],
            });
        }
        return Ok(out);
    }

    // Branch B: XZ Stream (`\xFD7zXZ\x00`, 12-byte header + 12-byte `YZ` footer)
    if head.len() >= 12 && head[0..6] == [0xFD, b'7', b'z', b'X', b'Z', 0x00] {
        let check_id = head[7] & 0x0F;
        let check_name = match check_id {
            0x00 => "none",
            0x01 => "crc32",
            0x04 => "crc64",
            0x0A => "sha256",
            _ => "other",
        };
        let mut out = vec![RawExtractedSpan {
            format: "sevenz_xz",
            modality: MorphicModality::PhysicalSensor,
            modality_label: "compressed_frame",
            label: format!("xz:stream_header:{check_name}"),
            summary_text: format!(
                "XZ LZMA2 stream header (check={check_name}, total={total_bytes} B) in {path}"
            ),
            byte_start: 0,
            byte_end: 12.min(total_bytes),
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: Vec::new(),
            sensor: vec![total_bytes as f32, f32::from(check_id)],
            spatial_xyz: None,
            matter_tags: vec![
                "medium:sevenz_xz".to_string(),
                "container:xz".to_string(),
                format!("xz_check:{check_name}"),
            ],
        }];

        let mut index_start = total_bytes;
        if total_bytes >= 24
            && let Some((foot, _)) =
                world_rt.read_effective_range(world, path, total_bytes - 12, 12)?
            && foot.len() == 12
            && &foot[10..12] == b"YZ"
        {
            let bw_words = u32::from_le_bytes([foot[4], foot[5], foot[6], foot[7]]) as u64;
            let index_sz = (bw_words + 1) * 4;
            let foot_and_idx = index_sz.saturating_add(12);
            if foot_and_idx + 12 <= total_bytes {
                index_start = total_bytes - foot_and_idx;
            }
        }
        if index_start > 12 && out.len() < max_spans {
            out.push(RawExtractedSpan {
                format: "sevenz_xz",
                modality: MorphicModality::PhysicalSensor,
                modality_label: "compressed_frame",
                label: "xz:lzma2_blocks".to_string(),
                summary_text: format!(
                    "XZ LZMA2 compressed blocks ({} B) in {path}",
                    index_start - 12
                ),
                byte_start: 12,
                byte_end: index_start,
                t_start_ms: 0,
                t_end_ms: 0,
                media_duration_ms: 0,
                spectral: Vec::new(),
                visual: Vec::new(),
                sensor: vec![(index_start - 12) as f32],
                spatial_xyz: None,
                matter_tags: vec!["medium:sevenz_xz".to_string()],
            });
        }
        if index_start < total_bytes && out.len() < max_spans {
            out.push(RawExtractedSpan {
                format: "sevenz_xz",
                modality: MorphicModality::PhysicalSensor,
                modality_label: "compressed_frame",
                label: "xz:index_and_footer".to_string(),
                summary_text: format!(
                    "XZ random-access block index & YZ stream footer ({} B) in {path}",
                    total_bytes - index_start
                ),
                byte_start: index_start,
                byte_end: total_bytes,
                t_start_ms: 0,
                t_end_ms: 0,
                media_duration_ms: 0,
                spectral: Vec::new(),
                visual: Vec::new(),
                sensor: vec![(total_bytes - index_start) as f32],
                spatial_xyz: None,
                matter_tags: vec!["medium:sevenz_xz".to_string()],
            });
        }
        return Ok(out);
    }
    Ok(Vec::new())
}

// ── 56. QEMU `QCOW2` Virtual Machine Disk Image (`.qcow2`) ───────────────────

fn is_qcow2_magic(b: &[u8]) -> bool {
    if b.len() < 8 || b[0..4] != [b'Q', b'F', b'I', 0xFB] {
        return false;
    }
    let ver = u32::from_be_bytes([b[4], b[5], b[6], b[7]]);
    matches!(ver, 2 | 3)
}

fn extract_qcow2_vmdisk_sparse(
    world_rt: &WorldRuntime,
    world: &str,
    path: &str,
    max_spans: usize,
) -> Result<Vec<RawExtractedSpan>, QueryErrorResponse> {
    let Some((head, total_bytes)) = world_rt.read_effective_range(world, path, 0, 512)? else {
        return Ok(Vec::new());
    };
    if head.len() < 72 || !is_qcow2_magic(&head) {
        return Ok(Vec::new());
    }
    let rd32 = |o: usize| -> u32 {
        u32::from_be_bytes([head[o], head[o + 1], head[o + 2], head[o + 3]])
    };
    let rd64 = |o: usize| -> u64 {
        let mut a = [0u8; 8];
        a.copy_from_slice(&head[o..o + 8]);
        u64::from_be_bytes(a)
    };
    let ver = rd32(4);
    let backing_off = rd64(8);
    let backing_sz = u64::from(rd32(16));
    let cluster_bits = rd32(20).clamp(9, 24);
    let cluster_sz = 1u64 << cluster_bits;
    let virtual_size = rd64(24);
    let crypt_method = rd32(32);
    let l1_size = u64::from(rd32(36));
    let l1_off = rd64(40);
    let refcnt_off = rd64(48);
    let refcnt_clusters = u64::from(rd32(56)).max(1);
    let nb_snaps = rd32(60);
    let snaps_off = rd64(64);
    let hdr_len = if ver >= 3 && head.len() >= 104 {
        u64::from(rd32(100)).max(104)
    } else {
        72
    };

    let mut out = vec![RawExtractedSpan {
        format: "qcow2_vmdisk",
        modality: MorphicModality::PhysicalSensor,
        modality_label: "vm_disk_image",
        label: format!("qcow2:header:v{ver}:cluster_{cluster_sz}B"),
        summary_text: format!(
            "QEMU QCOW2 v{ver} disk header (virtual_size={virtual_size} B, cluster={cluster_sz} B, l1_entries={l1_size}, snapshots={nb_snaps}, crypt={crypt_method}) in {path}"
        ),
        byte_start: 0,
        byte_end: hdr_len.min(total_bytes),
        t_start_ms: 0,
        t_end_ms: 0,
        media_duration_ms: 0,
        spectral: Vec::new(),
        visual: Vec::new(),
        sensor: vec![virtual_size as f32, cluster_sz as f32, l1_size as f32],
        spatial_xyz: None,
        matter_tags: vec![
            "medium:qcow2_vmdisk".to_string(),
            format!("qcow2_version:{ver}"),
        ],
    }];

    if backing_off > 0 && backing_sz > 0 && backing_off < total_bytes && out.len() < max_spans {
        out.push(RawExtractedSpan {
            format: "qcow2_vmdisk",
            modality: MorphicModality::PhysicalSensor,
            modality_label: "vm_disk_image",
            label: "qcow2:backing_file_ref".to_string(),
            summary_text: format!("QCOW2 backing-file reference ({backing_sz} B) in {path}"),
            byte_start: backing_off,
            byte_end: backing_off.saturating_add(backing_sz).min(total_bytes),
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: Vec::new(),
            sensor: vec![backing_sz as f32],
            spatial_xyz: None,
            matter_tags: vec!["medium:qcow2_vmdisk".to_string()],
        });
    }
    if l1_off > 0 && l1_size > 0 && l1_off < total_bytes && out.len() < max_spans {
        let l1_bytes = l1_size.saturating_mul(8);
        out.push(RawExtractedSpan {
            format: "qcow2_vmdisk",
            modality: MorphicModality::PhysicalSensor,
            modality_label: "vm_disk_image",
            label: "qcow2:l1_page_table".to_string(),
            summary_text: format!(
                "QCOW2 L1 guest-to-host cluster table ({l1_size} entries, {l1_bytes} B) in {path}"
            ),
            byte_start: l1_off,
            byte_end: l1_off.saturating_add(l1_bytes).min(total_bytes),
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: Vec::new(),
            sensor: vec![l1_bytes as f32],
            spatial_xyz: None,
            matter_tags: vec!["medium:qcow2_vmdisk".to_string()],
        });
    }
    if refcnt_off > 0 && refcnt_off < total_bytes && out.len() < max_spans {
        let rc_bytes = refcnt_clusters.saturating_mul(cluster_sz);
        out.push(RawExtractedSpan {
            format: "qcow2_vmdisk",
            modality: MorphicModality::PhysicalSensor,
            modality_label: "vm_disk_image",
            label: "qcow2:refcount_table".to_string(),
            summary_text: format!(
                "QCOW2 copy-on-write refcount table ({refcnt_clusters} clusters, {rc_bytes} B) in {path}"
            ),
            byte_start: refcnt_off,
            byte_end: refcnt_off.saturating_add(rc_bytes).min(total_bytes),
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: Vec::new(),
            sensor: vec![rc_bytes as f32],
            spatial_xyz: None,
            matter_tags: vec!["medium:qcow2_vmdisk".to_string()],
        });
    }
    if nb_snaps > 0 && snaps_off > 0 && snaps_off < total_bytes && out.len() < max_spans {
        out.push(RawExtractedSpan {
            format: "qcow2_vmdisk",
            modality: MorphicModality::PhysicalSensor,
            modality_label: "vm_disk_image",
            label: format!("qcow2:snapshots:{nb_snaps}"),
            summary_text: format!("QCOW2 internal VM snapshot table ({nb_snaps} snapshots) in {path}"),
            byte_start: snaps_off,
            byte_end: total_bytes,
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: Vec::new(),
            sensor: vec![nb_snaps as f32],
            spatial_xyz: None,
            matter_tags: vec!["medium:qcow2_vmdisk".to_string()],
        });
    }
    Ok(out)
}

// ── 57. AutoCAD / OpenDesign `DWG` AEC & Civil CAD Drawing (`.dwg`) ──────────

fn is_dwg_cad_magic(b: &[u8]) -> bool {
    if b.len() < 12 || &b[0..4] != b"AC10" {
        return false;
    }
    matches!(
        &b[0..6],
        b"AC1012"
            | b"AC1014"
            | b"AC1015"
            | b"AC1018"
            | b"AC1021"
            | b"AC1024"
            | b"AC1027"
            | b"AC1032"
    )
}

fn extract_dwg_cad_spans(
    bytes: &[u8],
    logical_size: u64,
    path: &str,
    max_spans: usize,
) -> Vec<RawExtractedSpan> {
    if bytes.len() < 25 || !is_dwg_cad_magic(bytes) {
        return Vec::new();
    }
    let ver_tag = String::from_utf8_lossy(&bytes[0..6]).to_string();
    let release = match ver_tag.as_str() {
        "AC1012" => "R13",
        "AC1014" => "R14",
        "AC1015" => "R2000",
        "AC1018" => "R2004",
        "AC1021" => "R2007",
        "AC1024" => "R2010",
        "AC1027" => "R2013",
        "AC1032" => "R2018",
        _ => "DWG",
    };
    let preview_addr = u32::from_le_bytes([bytes[13], bytes[14], bytes[15], bytes[16]]) as u64;
    let codepage = u16::from_le_bytes([bytes[19], bytes[20]]);

    let mut out = vec![RawExtractedSpan {
        format: "dwg_cad",
        modality: MorphicModality::PhysicalSensor,
        modality_label: "cad_drawing",
        label: format!("dwg:header:{ver_tag}:{release}"),
        summary_text: format!(
            "AutoCAD DWG {ver_tag} ({release}, codepage={codepage}, preview_offset={preview_addr}) in {path}"
        ),
        byte_start: 0,
        byte_end: 128.min(logical_size),
        t_start_ms: 0,
        t_end_ms: 0,
        media_duration_ms: 0,
        spectral: Vec::new(),
        visual: vec![f32::from(codepage), logical_size as f32],
        sensor: Vec::new(),
        spatial_xyz: Some([0.0, 0.0, 0.0]),
        matter_tags: vec![
            "medium:dwg_cad".to_string(),
            format!("dwg_version:{ver_tag}"),
            format!("dwg_release:{release}"),
        ],
    }];

    // R13/R14/R2000 explicit 9-byte section locator table at byte 21
    if matches!(ver_tag.as_str(), "AC1012" | "AC1014" | "AC1015") {
        let n_recs =
            u32::from_le_bytes([bytes[21], bytes[22], bytes[23], bytes[24]]).min(16) as usize;
        for ri in 0..n_recs {
            if out.len() >= max_spans {
                break;
            }
            let off = 25 + ri * 9;
            if off + 9 > bytes.len() {
                break;
            }
            let rec_id = bytes[off];
            let seeker = u32::from_le_bytes([
                bytes[off + 1],
                bytes[off + 2],
                bytes[off + 3],
                bytes[off + 4],
            ]) as u64;
            let sz = u32::from_le_bytes([
                bytes[off + 5],
                bytes[off + 6],
                bytes[off + 7],
                bytes[off + 8],
            ]) as u64;
            if seeker > 0 && sz > 0 && seeker < logical_size {
                let sec_name = match rec_id {
                    0 => "header_vars",
                    1 => "classes",
                    2 => "object_map",
                    3 => "object_free_space",
                    4 => "template",
                    5 => "aux_header",
                    _ => "section",
                };
                out.push(RawExtractedSpan {
                    format: "dwg_cad",
                    modality: MorphicModality::PhysicalSensor,
                    modality_label: "cad_drawing",
                    label: format!("dwg:section:{sec_name}"),
                    summary_text: format!(
                        "DWG {release} '{sec_name}' section ({sz} B @ {seeker}) in {path}"
                    ),
                    byte_start: seeker,
                    byte_end: seeker.saturating_add(sz).min(logical_size),
                    t_start_ms: 0,
                    t_end_ms: 0,
                    media_duration_ms: 0,
                    spectral: Vec::new(),
                    visual: vec![sz as f32],
                    sensor: Vec::new(),
                    spatial_xyz: None,
                    matter_tags: vec![
                        "medium:dwg_cad".to_string(),
                        format!("dwg_section:{sec_name}"),
                    ],
                });
            }
        }
    } else if logical_size > 128 && out.len() < max_spans {
        let body_end = if preview_addr > 128 && preview_addr < logical_size {
            preview_addr
        } else {
            logical_size
        };
        out.push(RawExtractedSpan {
            format: "dwg_cad",
            modality: MorphicModality::PhysicalSensor,
            modality_label: "cad_drawing",
            label: "dwg:paged_entity_sections".to_string(),
            summary_text: format!(
                "DWG {release} paged entity & AcDbObject streams ({} B) in {path}",
                body_end - 128
            ),
            byte_start: 128,
            byte_end: body_end,
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: vec![(body_end - 128) as f32],
            sensor: Vec::new(),
            spatial_xyz: None,
            matter_tags: vec!["medium:dwg_cad".to_string()],
        });
    }

    if preview_addr >= 25 && preview_addr < logical_size && out.len() < max_spans {
        out.push(RawExtractedSpan {
            format: "dwg_cad",
            modality: MorphicModality::Image,
            modality_label: "image",
            label: "dwg:preview_thumbnail".to_string(),
            summary_text: format!("DWG {release} embedded preview image (@ {preview_addr}) in {path}"),
            byte_start: preview_addr,
            byte_end: logical_size,
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: vec![(logical_size - preview_addr) as f32],
            sensor: Vec::new(),
            spatial_xyz: None,
            matter_tags: vec!["medium:dwg_cad".to_string()],
        });
    }
    out
}

// ── 58. MongoDB / Wire `BSON` Binary Document (`.bson`) ──────────────────────

fn bson_element_value_len(tag: u8, buf: &[u8], val_off: usize, doc_end: usize) -> Option<(&'static str, usize)> {
    let rem = doc_end.checked_sub(val_off)?;
    match tag {
        0x01 => (rem >= 8).then_some(("double", 8)),
        0x02 | 0x0D | 0x0E => {
            if rem < 4 {
                return None;
            }
            let slen = i32::from_le_bytes([
                buf[val_off],
                buf[val_off + 1],
                buf[val_off + 2],
                buf[val_off + 3],
            ]);
            if slen < 1 || (4 + slen as usize) > rem || buf[val_off + 4 + (slen as usize) - 1] != 0
            {
                return None;
            }
            Some(("utf8_string", 4 + slen as usize))
        }
        0x03 | 0x04 => {
            if rem < 5 {
                return None;
            }
            let dlen = i32::from_le_bytes([
                buf[val_off],
                buf[val_off + 1],
                buf[val_off + 2],
                buf[val_off + 3],
            ]);
            if dlen < 5 || (dlen as usize) > rem || buf[val_off + (dlen as usize) - 1] != 0 {
                return None;
            }
            Some((if tag == 0x03 { "document" } else { "array" }, dlen as usize))
        }
        0x05 => {
            if rem < 5 {
                return None;
            }
            let blen = i32::from_le_bytes([
                buf[val_off],
                buf[val_off + 1],
                buf[val_off + 2],
                buf[val_off + 3],
            ]);
            if blen < 0 || (5 + blen as usize) > rem {
                return None;
            }
            Some(("binary", 5 + blen as usize))
        }
        0x06 | 0x0A | 0x7F | 0xFF => Some(("null_or_marker", 0)),
        0x07 => (rem >= 12).then_some(("object_id", 12)),
        0x08 => (rem >= 1).then_some(("bool", 1)),
        0x09 | 0x11 | 0x12 => (rem >= 8).then_some(("int64_or_ts", 8)),
        0x10 => (rem >= 4).then_some(("int32", 4)),
        0x13 => (rem >= 16).then_some(("decimal128", 16)),
        _ => None,
    }
}

fn extract_bson_document_spans(
    bytes: &[u8],
    logical_size: u64,
    path: &str,
    max_spans: usize,
) -> Vec<RawExtractedSpan> {
    if bytes.len() < 5 {
        return Vec::new();
    }
    let raw_len = i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    if raw_len < 5 || (raw_len as usize) > bytes.len() {
        return Vec::new();
    }
    let doc_end = raw_len as usize;
    if bytes[doc_end - 1] != 0x00 {
        return Vec::new();
    }

    let mut out = Vec::new();
    let mut pos = 4usize;
    let mut valid_elems = 0usize;
    while pos < doc_end - 1 {
        let elem_start = pos;
        let tag = bytes[pos];
        pos += 1;
        let Some(nul_rel) = bytes[pos..doc_end - 1].iter().position(|&b| b == 0) else {
            return Vec::new();
        };
        let key_str = String::from_utf8_lossy(&bytes[pos..pos + nul_rel]).to_string();
        let val_off = pos + nul_rel + 1;
        let Some((tname, vlen)) = bson_element_value_len(tag, bytes, val_off, doc_end - 1) else {
            return Vec::new();
        };
        let elem_end = val_off + vlen;
        valid_elems += 1;
        if out.len() < max_spans {
            out.push(RawExtractedSpan {
                format: "bson_document",
                modality: MorphicModality::Written,
                modality_label: "bson_element",
                label: format!("bson:field:{key_str}:{tname}"),
                summary_text: format!(
                    "BSON element '{key_str}' ({tname}, {} B) in {path}",
                    elem_end - elem_start
                ),
                byte_start: elem_start as u64,
                byte_end: (elem_end as u64).min(logical_size),
                t_start_ms: 0,
                t_end_ms: 0,
                media_duration_ms: 0,
                spectral: Vec::new(),
                visual: vec![(elem_end - elem_start) as f32],
                sensor: Vec::new(),
                spatial_xyz: None,
                matter_tags: vec![
                    "medium:bson_document".to_string(),
                    format!("bson_type:{tname}"),
                    format!("bson_key:{key_str}"),
                ],
            });
        }
        pos = elem_end;
    }

    if out.is_empty() && valid_elems == 0 {
        out.push(RawExtractedSpan {
            format: "bson_document",
            modality: MorphicModality::Written,
            modality_label: "bson_element",
            label: "bson:empty_document".to_string(),
            summary_text: format!("Empty BSON document ({doc_end} B) in {path}"),
            byte_start: 0,
            byte_end: (doc_end as u64).min(logical_size),
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: vec![doc_end as f32],
            sensor: Vec::new(),
            spatial_xyz: None,
            matter_tags: vec!["medium:bson_document".to_string()],
        });
    }
    out
}

// ── 59. Debian (`.deb`) & Red Hat (`.rpm`) Linux System Package Archives ─────

fn is_deb_or_rpm_magic(b: &[u8]) -> bool {
    if b.len() >= 96 && b[0..4] == [0xED, 0xAB, 0xEE, 0xDB] {
        return true;
    }
    b.len() >= 68
        && &b[0..8] == b"!<arch>\n"
        && b[8..24].starts_with(b"debian-binary")
        && &b[66..68] == b"`\n"
}

fn extract_deb_rpm_pkg_spans(
    bytes: &[u8],
    logical_size: u64,
    path: &str,
    max_spans: usize,
) -> Vec<RawExtractedSpan> {
    // Branch A: Red Hat Package Manager (`.rpm`, `0xEDABEEDB` 96-byte Lead + Header structures)
    if bytes.len() >= 96 && bytes[0..4] == [0xED, 0xAB, 0xEE, 0xDB] {
        let ver_maj = bytes[4];
        let ver_min = bytes[5];
        let pkg_type = if u16::from_be_bytes([bytes[6], bytes[7]]) == 1 {
            "source"
        } else {
            "binary"
        };
        let name_end = bytes[10..76]
            .iter()
            .position(|&c| c == 0)
            .map_or(76, |p| 10 + p);
        let pkg_name = String::from_utf8_lossy(&bytes[10..name_end]).to_string();

        let mut out = vec![RawExtractedSpan {
            format: "deb_rpm_pkg",
            modality: MorphicModality::PhysicalSensor,
            modality_label: "archive_entry",
            label: format!("rpm:lead:v{ver_maj}.{ver_min}:{pkg_name}"),
            summary_text: format!(
                "RPM v{ver_maj}.{ver_min} {pkg_type} package lead '{pkg_name}' in {path}"
            ),
            byte_start: 0,
            byte_end: 96.min(logical_size),
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: Vec::new(),
            sensor: vec![logical_size as f32],
            spatial_xyz: None,
            matter_tags: vec![
                "medium:deb_rpm_pkg".to_string(),
                "pkg_format:rpm".to_string(),
            ],
        }];

        let mut pos = 96usize;
        for (sec_idx, sec_label) in [(0usize, "signature_header"), (1usize, "metadata_header")] {
            if pos + 16 > bytes.len() || bytes[pos..pos + 4] != [0x8E, 0xAD, 0xE8, 0x01] {
                break;
            }
            let nindex = u32::from_be_bytes([
                bytes[pos + 8],
                bytes[pos + 9],
                bytes[pos + 10],
                bytes[pos + 11],
            ]) as usize;
            let hsize = u32::from_be_bytes([
                bytes[pos + 12],
                bytes[pos + 13],
                bytes[pos + 14],
                bytes[pos + 15],
            ]) as usize;
            let sec_len = 16usize.saturating_add(nindex * 16).saturating_add(hsize);
            let sec_end = pos.saturating_add(sec_len);
            if out.len() < max_spans {
                out.push(RawExtractedSpan {
                    format: "deb_rpm_pkg",
                    modality: MorphicModality::PhysicalSensor,
                    modality_label: "archive_entry",
                    label: format!("rpm:{sec_label}"),
                    summary_text: format!(
                        "RPM {sec_label} (tags={nindex}, store={hsize} B) in {path}"
                    ),
                    byte_start: pos as u64,
                    byte_end: (sec_end as u64).min(logical_size),
                    t_start_ms: 0,
                    t_end_ms: 0,
                    media_duration_ms: 0,
                    spectral: Vec::new(),
                    visual: Vec::new(),
                    sensor: vec![nindex as f32, hsize as f32],
                    spatial_xyz: None,
                    matter_tags: vec!["medium:deb_rpm_pkg".to_string()],
                });
            }
            // Signature header is 8-byte aligned; main metadata header is immediately followed by payload
            pos = if sec_idx == 0 {
                (sec_end + 7) & !7
            } else {
                sec_end
            };
        }
        if (pos as u64) < logical_size && out.len() < max_spans {
            out.push(RawExtractedSpan {
                format: "deb_rpm_pkg",
                modality: MorphicModality::PhysicalSensor,
                modality_label: "archive_entry",
                label: "rpm:cpio_payload".to_string(),
                summary_text: format!(
                    "RPM compressed CPIO payload ({} B) in {path}",
                    logical_size - (pos as u64)
                ),
                byte_start: pos as u64,
                byte_end: logical_size,
                t_start_ms: 0,
                t_end_ms: 0,
                media_duration_ms: 0,
                spectral: Vec::new(),
                visual: Vec::new(),
                sensor: vec![(logical_size - (pos as u64)) as f32],
                spatial_xyz: None,
                matter_tags: vec!["medium:deb_rpm_pkg".to_string()],
            });
        }
        return out;
    }

    // Branch B: Debian `.deb` `!<arch>\n` archive
    if bytes.len() < 68 || &bytes[0..8] != b"!<arch>\n" {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut pos = 8usize;
    while pos + 60 <= bytes.len() && out.len() < max_spans {
        if &bytes[pos + 58..pos + 60] != b"`\n" {
            break;
        }
        let raw_name = String::from_utf8_lossy(&bytes[pos..pos + 16])
            .trim()
            .trim_end_matches('/')
            .to_string();
        let sz_str = String::from_utf8_lossy(&bytes[pos + 48..pos + 58])
            .trim()
            .to_string();
        let Ok(mem_sz) = sz_str.parse::<usize>() else {
            break;
        };
        let data_start = pos + 60;
        let data_end = data_start.saturating_add(mem_sz).min(bytes.len());
        out.push(RawExtractedSpan {
            format: "deb_rpm_pkg",
            modality: MorphicModality::PhysicalSensor,
            modality_label: "archive_entry",
            label: format!("deb:member:{raw_name}"),
            summary_text: format!("Debian package member '{raw_name}' ({mem_sz} B) in {path}"),
            byte_start: data_start as u64,
            byte_end: (data_end as u64).min(logical_size),
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: Vec::new(),
            sensor: vec![mem_sz as f32],
            spatial_xyz: None,
            matter_tags: vec![
                "medium:deb_rpm_pkg".to_string(),
                "pkg_format:deb".to_string(),
                format!("deb_member:{raw_name}"),
            ],
        });
        let padded = mem_sz + (mem_sz & 1);
        let next = data_start.saturating_add(padded);
        if next <= pos {
            break;
        }
        pos = next;
    }
    out
}

// ── 60. Matroska / WebM EBML Streaming Video Container (`.mkv`, `.webm`) ──────

fn is_matroska_webm_magic(bytes: &[u8]) -> bool {
    bytes.len() >= 4 && bytes[0..4] == [0x1A, 0x45, 0xDF, 0xA3]
}

fn read_ebml_vint(bytes: &[u8], pos: usize, keep_marker: bool) -> Option<(u64, usize)> {
    let b0 = *bytes.get(pos)?;
    if b0 == 0 {
        return None;
    }
    let width = b0.leading_zeros() as usize + 1;
    if width > 8 || pos + width > bytes.len() {
        return None;
    }
    let mask = if keep_marker {
        0xFFu8
    } else {
        0xFFu8 >> width
    };
    let mut val = u64::from(b0 & mask);
    for &b in &bytes[pos + 1..pos + width] {
        val = (val << 8) | u64::from(b);
    }
    Some((val, width))
}

fn extract_matroska_webm_spans(
    bytes: &[u8],
    logical_size: u64,
    path: &str,
    max_spans: usize,
) -> Vec<RawExtractedSpan> {
    if !is_matroska_webm_magic(bytes) || max_spans == 0 {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut pos = 0usize;
    let mut cluster_idx = 0usize;
    while pos < bytes.len() && out.len() < max_spans {
        let Some((elem_id, id_w)) = read_ebml_vint(bytes, pos, true) else {
            break;
        };
        let Some((elem_sz, sz_w)) = read_ebml_vint(bytes, pos + id_w, false) else {
            break;
        };
        let hdr_len = id_w + sz_w;
        let data_start = pos + hdr_len;
        let unknown_sz = elem_sz == ((1u64 << (7 * sz_w)) - 1);
        let elem_end = if unknown_sz {
            bytes.len()
        } else {
            data_start.saturating_add(elem_sz as usize).min(bytes.len())
        };

        match elem_id {
            0x1A45DFA3 => {
                let doctype = if bytes[data_start..elem_end]
                    .windows(4)
                    .any(|w| w == b"webm")
                {
                    "webm"
                } else {
                    "matroska"
                };
                out.push(RawExtractedSpan {
                    format: "matroska_webm",
                    modality: MorphicModality::Video,
                    modality_label: "video_ebml_header",
                    label: format!("ebml:header:{doctype}"),
                    summary_text: format!(
                        "EBML {doctype} header ({} B) in {path}",
                        elem_end - pos
                    ),
                    byte_start: pos as u64,
                    byte_end: (elem_end as u64).min(logical_size),
                    t_start_ms: 0,
                    t_end_ms: 0,
                    media_duration_ms: 0,
                    spectral: Vec::new(),
                    visual: vec![(elem_end - pos) as f32],
                    sensor: Vec::new(),
                    spatial_xyz: None,
                    matter_tags: vec![
                        "medium:matroska_webm".to_string(),
                        format!("doctype:{doctype}"),
                    ],
                });
                pos = elem_end;
            }
            0x18538067 => {
                // Segment master element: step inside children (`Info`, `Tracks`, `Cluster`, `Cues`)!
                out.push(RawExtractedSpan {
                    format: "matroska_webm",
                    modality: MorphicModality::Video,
                    modality_label: "video_segment",
                    label: "ebml:segment".to_string(),
                    summary_text: format!("Matroska/WebM root Segment ({logical_size} B) in {path}"),
                    byte_start: pos as u64,
                    byte_end: logical_size,
                    t_start_ms: 0,
                    t_end_ms: 0,
                    media_duration_ms: 0,
                    spectral: Vec::new(),
                    visual: vec![logical_size as f32],
                    sensor: Vec::new(),
                    spatial_xyz: None,
                    matter_tags: vec!["medium:matroska_webm".to_string()],
                });
                pos = data_start;
            }
            0x1654AE6B => {
                out.push(RawExtractedSpan {
                    format: "matroska_webm",
                    modality: MorphicModality::Video,
                    modality_label: "video_tracks",
                    label: "ebml:tracks".to_string(),
                    summary_text: format!(
                        "Matroska/WebM Tracks table ({} B) in {path}",
                        elem_end - pos
                    ),
                    byte_start: pos as u64,
                    byte_end: (elem_end as u64).min(logical_size),
                    t_start_ms: 0,
                    t_end_ms: 0,
                    media_duration_ms: 0,
                    spectral: Vec::new(),
                    visual: vec![(elem_end - pos) as f32],
                    sensor: Vec::new(),
                    spatial_xyz: None,
                    matter_tags: vec!["medium:matroska_webm".to_string()],
                });
                pos = elem_end;
            }
            0x1F43B675 => {
                let t_ms = (cluster_idx as u64) * 1_000;
                out.push(RawExtractedSpan {
                    format: "matroska_webm",
                    modality: MorphicModality::Video,
                    modality_label: "video_cluster",
                    label: format!("ebml:cluster:{cluster_idx}"),
                    summary_text: format!(
                        "Matroska/WebM media Cluster #{cluster_idx} ({} B) in {path}",
                        elem_end - pos
                    ),
                    byte_start: pos as u64,
                    byte_end: (elem_end as u64).min(logical_size),
                    t_start_ms: t_ms,
                    t_end_ms: t_ms + 1_000,
                    media_duration_ms: ((cluster_idx + 1) as u64) * 1_000,
                    spectral: Vec::new(),
                    visual: vec![cluster_idx as f32, (elem_end - pos) as f32],
                    sensor: Vec::new(),
                    spatial_xyz: None,
                    matter_tags: vec!["medium:matroska_webm".to_string()],
                });
                cluster_idx += 1;
                pos = elem_end;
            }
            _ => {
                if elem_end <= pos {
                    break;
                }
                pos = elem_end;
            }
        }
    }
    out
}

// ── 61. AVIF & HEIC / HEIF HDR Image Containers (`.avif`, `.heic`, `.heif`) ───

fn is_avif_heic_magic(bytes: &[u8]) -> bool {
    if bytes.len() < 12 || &bytes[4..8] != b"ftyp" {
        return false;
    }
    matches!(
        &bytes[8..12],
        b"avif" | b"avis" | b"heic" | b"heix" | b"mif1" | b"msf1"
    )
}

fn extract_avif_heic_spans(
    bytes: &[u8],
    logical_size: u64,
    path: &str,
    max_spans: usize,
) -> Vec<RawExtractedSpan> {
    if bytes.len() < 12 || &bytes[4..8] != b"ftyp" || max_spans == 0 {
        return Vec::new();
    }
    let brand = String::from_utf8_lossy(&bytes[8..12]).trim().to_string();
    let mut width = 0u32;
    let mut height = 0u32;
    // Scan for ISO `ispe` (`ImageSpatialExtentsProperty`: 4B size + "ispe" + 4B ver/flags + u32 width + u32 height)
    for idx in 0..bytes.len().saturating_sub(16) {
        if &bytes[idx..idx + 4] == b"ispe" && idx + 16 <= bytes.len() {
            width = u32::from_be_bytes([
                bytes[idx + 8],
                bytes[idx + 9],
                bytes[idx + 10],
                bytes[idx + 11],
            ]);
            height = u32::from_be_bytes([
                bytes[idx + 12],
                bytes[idx + 13],
                bytes[idx + 14],
                bytes[idx + 15],
            ]);
            break;
        }
    }
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos + 8 <= bytes.len() && out.len() < max_spans {
        let sz32 =
            u32::from_be_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]]) as u64;
        let box_type = String::from_utf8_lossy(&bytes[pos + 4..pos + 8]).to_string();
        let (box_len, hdr_sz) = if sz32 == 1 && pos + 16 <= bytes.len() {
            let sz64 = u64::from_be_bytes([
                bytes[pos + 8],
                bytes[pos + 9],
                bytes[pos + 10],
                bytes[pos + 11],
                bytes[pos + 12],
                bytes[pos + 13],
                bytes[pos + 14],
                bytes[pos + 15],
            ]);
            (sz64, 16usize)
        } else if sz32 == 0 {
            (logical_size.saturating_sub(pos as u64), 8usize)
        } else {
            (sz32, 8usize)
        };
        if box_len < hdr_sz as u64 {
            break;
        }
        let end_off = (pos as u64).saturating_add(box_len).min(logical_size);
        if matches!(box_type.as_str(), "ftyp" | "meta" | "mdat") {
            let payload_start = if box_type == "mdat" {
                (pos + hdr_sz) as u64
            } else {
                pos as u64
            };
            out.push(RawExtractedSpan {
                format: "avif_heic",
                modality: MorphicModality::Image,
                modality_label: "image_hdr_box",
                label: format!("{brand}:{box_type}"),
                summary_text: format!(
                    "AVIF/HEIC ({brand}) '{box_type}' box ({width}x{height}px, {} B) in {path}",
                    end_off.saturating_sub(payload_start)
                ),
                byte_start: payload_start.min(end_off),
                byte_end: end_off,
                t_start_ms: 0,
                t_end_ms: 0,
                media_duration_ms: 0,
                spectral: Vec::new(),
                visual: vec![width as f32, height as f32, box_len as f32],
                sensor: Vec::new(),
                spatial_xyz: None,
                matter_tags: vec![
                    "medium:avif_heic".to_string(),
                    format!("brand:{brand}"),
                ],
            });
        }
        let next = pos.saturating_add(box_len as usize);
        if next <= pos {
            break;
        }
        pos = next;
    }
    out
}

// ── 62. ISO 15076-1 ICC Color Management Profile (`.icc`, `.icm`) ─────────────

fn is_icc_profile_magic(bytes: &[u8]) -> bool {
    bytes.len() >= 132 && &bytes[36..40] == b"acsp"
}

fn extract_icc_color_profile_spans(
    bytes: &[u8],
    logical_size: u64,
    path: &str,
    max_spans: usize,
) -> Vec<RawExtractedSpan> {
    if !is_icc_profile_magic(bytes) || max_spans == 0 {
        return Vec::new();
    }
    let prof_sz = u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as u64;
    let ver_maj = bytes[8];
    let dev_class = String::from_utf8_lossy(&bytes[12..16]).trim().to_string();
    let color_space = String::from_utf8_lossy(&bytes[16..20]).trim().to_string();
    let pcs = String::from_utf8_lossy(&bytes[20..24]).trim().to_string();
    let tag_count = u32::from_be_bytes([bytes[128], bytes[129], bytes[130], bytes[131]]) as usize;

    let mut out = vec![RawExtractedSpan {
        format: "icc_color_profile",
        modality: MorphicModality::Image,
        modality_label: "color_profile_header",
        label: format!("icc:v{ver_maj}:{dev_class}:{color_space}_to_{pcs}"),
        summary_text: format!(
            "ICC v{ver_maj} '{dev_class}' color profile ({color_space} -> {pcs}, {tag_count} tags, {prof_sz} B) in {path}"
        ),
        byte_start: 0,
        byte_end: 128.min(logical_size),
        t_start_ms: 0,
        t_end_ms: 0,
        media_duration_ms: 0,
        spectral: Vec::new(),
        visual: vec![ver_maj as f32, tag_count as f32, prof_sz as f32],
        sensor: Vec::new(),
        spatial_xyz: None,
        matter_tags: vec![
            "medium:icc_color_profile".to_string(),
            format!("icc_class:{dev_class}"),
            format!("icc_space:{color_space}"),
        ],
    }];

    for ti in 0..tag_count.min(256) {
        if out.len() >= max_spans {
            break;
        }
        let e_off = 132 + ti * 12;
        if e_off + 12 > bytes.len() {
            break;
        }
        let sig = String::from_utf8_lossy(&bytes[e_off..e_off + 4])
            .trim()
            .to_string();
        let t_off = u32::from_be_bytes([
            bytes[e_off + 4],
            bytes[e_off + 5],
            bytes[e_off + 6],
            bytes[e_off + 7],
        ]) as u64;
        let t_sz = u32::from_be_bytes([
            bytes[e_off + 8],
            bytes[e_off + 9],
            bytes[e_off + 10],
            bytes[e_off + 11],
        ]) as u64;
        if t_sz > 0 && t_off < logical_size {
            out.push(RawExtractedSpan {
                format: "icc_color_profile",
                modality: MorphicModality::Image,
                modality_label: "color_lut_tag",
                label: format!("icc:tag:{sig}"),
                summary_text: format!("ICC tag '{sig}' ({t_sz} B @ {t_off}) in {path}"),
                byte_start: t_off,
                byte_end: t_off.saturating_add(t_sz).min(logical_size),
                t_start_ms: 0,
                t_end_ms: 0,
                media_duration_ms: 0,
                spectral: Vec::new(),
                visual: vec![t_sz as f32],
                sensor: Vec::new(),
                spatial_xyz: None,
                matter_tags: vec!["medium:icc_color_profile".to_string()],
            });
        }
    }
    out
}

// ── 63. VMware VMDK (`KDMV`) & Hyper-V VHDX (`vhdxfile`) VM Disks ────────────

fn is_vmdk_or_vhdx_magic(bytes: &[u8]) -> bool {
    (bytes.len() >= 4 && &bytes[0..4] == b"KDMV")
        || (bytes.len() >= 8 && &bytes[0..8] == b"vhdxfile")
}

fn extract_vmdk_vhdx_sparse(
    world_rt: &WorldRuntime,
    world: &str,
    path: &str,
    max_spans: usize,
) -> Result<Vec<RawExtractedSpan>, QueryErrorResponse> {
    let Some((hdr, logical_size)) = world_rt.read_effective_range(world, path, 0, 262_144)? else {
        return Ok(Vec::new());
    };
    if max_spans == 0 || hdr.len() < 64 {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    if &hdr[0..4] == b"KDMV" && hdr.len() >= 77 {
        let ver = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]);
        let capacity_sectors = u64::from_le_bytes([
            hdr[12], hdr[13], hdr[14], hdr[15], hdr[16], hdr[17], hdr[18], hdr[19],
        ]);
        let grain_sectors = u64::from_le_bytes([
            hdr[20], hdr[21], hdr[22], hdr[23], hdr[24], hdr[25], hdr[26], hdr[27],
        ]);
        let gd_offset_sectors = u64::from_le_bytes([
            hdr[56], hdr[57], hdr[58], hdr[59], hdr[60], hdr[61], hdr[62], hdr[63],
        ]);
        let over_head_sectors = u64::from_le_bytes([
            hdr[64], hdr[65], hdr[66], hdr[67], hdr[68], hdr[69], hdr[70], hdr[71],
        ]);
        let virtual_bytes = capacity_sectors.saturating_mul(512);
        out.push(RawExtractedSpan {
            format: "vmdk_vhdx",
            modality: MorphicModality::PhysicalSensor,
            modality_label: "vm_disk_header",
            label: format!("vmdk:v{ver}:sparse_header"),
            summary_text: format!(
                "VMware VMDK v{ver} SparseExtentHeader (virtual={virtual_bytes} B, grain_sectors={grain_sectors}) in {path}"
            ),
            byte_start: 0,
            byte_end: 512.min(logical_size),
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: Vec::new(),
            sensor: vec![virtual_bytes as f32, grain_sectors as f32],
            spatial_xyz: None,
            matter_tags: vec![
                "medium:vmdk_vhdx".to_string(),
                "vm_format:vmdk".to_string(),
            ],
        });
        let gd_byte = gd_offset_sectors.saturating_mul(512);
        let data_byte = over_head_sectors.saturating_mul(512);
        if gd_byte > 0 && gd_byte < logical_size && out.len() < max_spans {
            let gd_end = data_byte.max(gd_byte + 512).min(logical_size);
            out.push(RawExtractedSpan {
                format: "vmdk_vhdx",
                modality: MorphicModality::PhysicalSensor,
                modality_label: "vm_grain_directory",
                label: "vmdk:grain_directory".to_string(),
                summary_text: format!("VMware VMDK Grain Directory (@{gd_byte}) in {path}"),
                byte_start: gd_byte,
                byte_end: gd_end,
                t_start_ms: 0,
                t_end_ms: 0,
                media_duration_ms: 0,
                spectral: Vec::new(),
                visual: Vec::new(),
                sensor: vec![(gd_end - gd_byte) as f32],
                spatial_xyz: None,
                matter_tags: vec!["medium:vmdk_vhdx".to_string()],
            });
        }
        if data_byte > 0 && data_byte < logical_size && out.len() < max_spans {
            out.push(RawExtractedSpan {
                format: "vmdk_vhdx",
                modality: MorphicModality::PhysicalSensor,
                modality_label: "vm_grain_extents",
                label: "vmdk:grain_data".to_string(),
                summary_text: format!(
                    "VMware VMDK Grain Data extents ({} B) in {path}",
                    logical_size - data_byte
                ),
                byte_start: data_byte,
                byte_end: logical_size,
                t_start_ms: 0,
                t_end_ms: 0,
                media_duration_ms: 0,
                spectral: Vec::new(),
                visual: Vec::new(),
                sensor: vec![(logical_size - data_byte) as f32],
                spatial_xyz: None,
                matter_tags: vec!["medium:vmdk_vhdx".to_string()],
            });
        }
        return Ok(out);
    }

    if hdr.len() >= 8 && &hdr[0..8] == b"vhdxfile" {
        out.push(RawExtractedSpan {
            format: "vmdk_vhdx",
            modality: MorphicModality::PhysicalSensor,
            modality_label: "vm_disk_header",
            label: "vhdx:file_type_identifier".to_string(),
            summary_text: format!("Microsoft Hyper-V VHDX header ({logical_size} B) in {path}"),
            byte_start: 0,
            byte_end: 65_536.min(logical_size),
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: Vec::new(),
            sensor: vec![logical_size as f32],
            spatial_xyz: None,
            matter_tags: vec![
                "medium:vmdk_vhdx".to_string(),
                "vm_format:vhdx".to_string(),
            ],
        });
        // Region table 1 at offset 192 KiB (`196_608`): `regi` + u32 crc + u32 entry_count
        if hdr.len() >= 196_624 && &hdr[196_608..196_612] == b"regi" {
            let entry_cnt = u32::from_le_bytes([
                hdr[196_616],
                hdr[196_617],
                hdr[196_618],
                hdr[196_619],
            ]) as usize;
            for ei in 0..entry_cnt.min(16) {
                if out.len() >= max_spans {
                    break;
                }
                let e_off = 196_624 + ei * 32;
                if e_off + 32 > hdr.len() {
                    break;
                }
                let file_off = u64::from_le_bytes([
                    hdr[e_off + 16],
                    hdr[e_off + 17],
                    hdr[e_off + 18],
                    hdr[e_off + 19],
                    hdr[e_off + 20],
                    hdr[e_off + 21],
                    hdr[e_off + 22],
                    hdr[e_off + 23],
                ]);
                let reg_len = u32::from_le_bytes([
                    hdr[e_off + 24],
                    hdr[e_off + 25],
                    hdr[e_off + 26],
                    hdr[e_off + 27],
                ]) as u64;
                if reg_len > 0 && file_off < logical_size {
                    out.push(RawExtractedSpan {
                        format: "vmdk_vhdx",
                        modality: MorphicModality::PhysicalSensor,
                        modality_label: "vm_region_entry",
                        label: format!("vhdx:region:{ei}"),
                        summary_text: format!(
                            "Hyper-V VHDX region #{ei} ({reg_len} B @ {file_off}) in {path}"
                        ),
                        byte_start: file_off,
                        byte_end: file_off.saturating_add(reg_len).min(logical_size),
                        t_start_ms: 0,
                        t_end_ms: 0,
                        media_duration_ms: 0,
                        spectral: Vec::new(),
                        visual: Vec::new(),
                        sensor: vec![reg_len as f32],
                        spatial_xyz: None,
                        matter_tags: vec!["medium:vmdk_vhdx".to_string()],
                    });
                }
            }
        }
    }
    Ok(out)
}

// ── 64. SquashFS Linux Immutable RootFS / Snap Image (`.sqfs`, `.squashfs`, `.snap`) ──

fn is_squashfs_magic(bytes: &[u8]) -> bool {
    bytes.len() >= 96 && &bytes[0..4] == b"hsqs"
}

fn extract_squashfs_sparse(
    world_rt: &WorldRuntime,
    world: &str,
    path: &str,
    max_spans: usize,
) -> Result<Vec<RawExtractedSpan>, QueryErrorResponse> {
    let Some((sb, logical_size)) = world_rt.read_effective_range(world, path, 0, 256)? else {
        return Ok(Vec::new());
    };
    if !is_squashfs_magic(&sb) || max_spans == 0 {
        return Ok(Vec::new());
    }
    let inodes = u32::from_le_bytes([sb[4], sb[5], sb[6], sb[7]]);
    let block_size = u32::from_le_bytes([sb[12], sb[13], sb[14], sb[15]]);
    let comp_id = u16::from_le_bytes([sb[20], sb[21]]);
    let ver_maj = u16::from_le_bytes([sb[28], sb[29]]);
    let ver_min = u16::from_le_bytes([sb[30], sb[31]]);
    let bytes_used = u64::from_le_bytes([
        sb[40], sb[41], sb[42], sb[43], sb[44], sb[45], sb[46], sb[47],
    ]);
    let inode_table_start = u64::from_le_bytes([
        sb[64], sb[65], sb[66], sb[67], sb[68], sb[69], sb[70], sb[71],
    ]);
    let dir_table_start = u64::from_le_bytes([
        sb[72], sb[73], sb[74], sb[75], sb[76], sb[77], sb[78], sb[79],
    ]);
    let comp_name = match comp_id {
        1 => "gzip",
        2 => "lzma",
        3 => "lzo",
        4 => "xz",
        5 => "lz4",
        6 => "zstd",
        _ => "other",
    };

    let mut out = vec![RawExtractedSpan {
        format: "squashfs_image",
        modality: MorphicModality::PhysicalSensor,
        modality_label: "rootfs_superblock",
        label: format!("squashfs:v{ver_maj}.{ver_min}:{comp_name}"),
        summary_text: format!(
            "SquashFS v{ver_maj}.{ver_min} ({comp_name}, inodes={inodes}, block={block_size} B, used={bytes_used} B) in {path}"
        ),
        byte_start: 0,
        byte_end: 96.min(logical_size),
        t_start_ms: 0,
        t_end_ms: 0,
        media_duration_ms: 0,
        spectral: Vec::new(),
        visual: Vec::new(),
        sensor: vec![inodes as f32, block_size as f32, bytes_used as f32],
        spatial_xyz: None,
        matter_tags: vec![
            "medium:squashfs_image".to_string(),
            format!("codec:{comp_name}"),
        ],
    }];

    if inode_table_start > 96 && inode_table_start <= logical_size && out.len() < max_spans {
        out.push(RawExtractedSpan {
            format: "squashfs_image",
            modality: MorphicModality::PhysicalSensor,
            modality_label: "rootfs_data_blocks",
            label: "squashfs:data_extents".to_string(),
            summary_text: format!(
                "SquashFS compressed file data extents ({} B) in {path}",
                inode_table_start - 96
            ),
            byte_start: 96,
            byte_end: inode_table_start,
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: Vec::new(),
            sensor: vec![(inode_table_start - 96) as f32],
            spatial_xyz: None,
            matter_tags: vec!["medium:squashfs_image".to_string()],
        });
    }
    if inode_table_start < logical_size && out.len() < max_spans {
        let end_meta = if dir_table_start > inode_table_start && dir_table_start <= logical_size {
            dir_table_start
        } else {
            bytes_used.min(logical_size).max(inode_table_start + 1).min(logical_size)
        };
        out.push(RawExtractedSpan {
            format: "squashfs_image",
            modality: MorphicModality::PhysicalSensor,
            modality_label: "rootfs_inode_table",
            label: "squashfs:inode_table".to_string(),
            summary_text: format!(
                "SquashFS metadata inode/directory table (@{inode_table_start}) in {path}"
            ),
            byte_start: inode_table_start,
            byte_end: end_meta,
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: Vec::new(),
            sensor: vec![(end_meta.saturating_sub(inode_table_start)) as f32],
            spatial_xyz: None,
            matter_tags: vec!["medium:squashfs_image".to_string()],
        });
    }
    Ok(out)
}

// ── 65. RocksDB / LevelDB / Pebble LSM SSTable (`.sst`, `.ldb`) ──────────────

fn read_uvarint64(bytes: &[u8], mut pos: usize) -> Option<(u64, usize)> {
    let mut val = 0u64;
    let mut shift = 0u32;
    let start = pos;
    while pos < bytes.len() && shift <= 63 {
        let b = bytes[pos];
        pos += 1;
        val |= u64::from(b & 0x7F) << shift;
        if (b & 0x80) == 0 {
            return Some((val, pos - start));
        }
        shift += 7;
    }
    None
}

fn extract_rocksdb_sstable_sparse(
    world_rt: &WorldRuntime,
    world: &str,
    path: &str,
    max_spans: usize,
) -> Result<Vec<RawExtractedSpan>, QueryErrorResponse> {
    let Some((_, logical_size)) = world_rt.read_effective_range(world, path, 0, 16)? else {
        return Ok(Vec::new());
    };
    if logical_size < 48 || max_spans == 0 {
        return Ok(Vec::new());
    }
    let tail_len = 64u64.min(logical_size);
    let tail_off = logical_size - tail_len;
    let Some((tail, _)) = world_rt.read_effective_range(world, path, tail_off, tail_len as usize)?
    else {
        return Ok(Vec::new());
    };
    if tail.len() < 48 {
        return Ok(Vec::new());
    }
    let magic = u64::from_le_bytes([
        tail[tail.len() - 8],
        tail[tail.len() - 7],
        tail[tail.len() - 6],
        tail[tail.len() - 5],
        tail[tail.len() - 4],
        tail[tail.len() - 3],
        tail[tail.len() - 2],
        tail[tail.len() - 1],
    ]);
    let (engine, handle_start, footer_len) = match magic {
        0xdb47_7524_8b80_fb57 => {
            // RocksDB v1..v5 BlockBasedTable: 53-byte footer (`1`B checksum + `40`B handles + `4`B ver + `8`B magic) or legacy 48-byte
            if tail.len() >= 53 {
                ("rocksdb", tail.len() - 52, 53u64)
            } else {
                ("rocksdb", tail.len() - 48, 48u64)
            }
        }
        0x88e2_41b7_85f4_cff7 => ("leveldb", tail.len() - 48, 48u64),
        _ => return Ok(Vec::new()),
    };

    let mut h_pos = handle_start;
    let (meta_off, w1) = read_uvarint64(&tail, h_pos).unwrap_or((0, 0));
    h_pos += w1;
    let (meta_sz, w2) = read_uvarint64(&tail, h_pos).unwrap_or((0, 0));
    h_pos += w2;
    let (idx_off, w3) = read_uvarint64(&tail, h_pos).unwrap_or((0, 0));
    h_pos += w3;
    let (idx_sz, _) = read_uvarint64(&tail, h_pos).unwrap_or((0, 0));

    let min_handle_off = meta_off.min(idx_off);
    let data_end = if min_handle_off > 0 {
        min_handle_off
    } else {
        logical_size - footer_len
    };
    let mut out = Vec::new();
    if data_end > 0 {
        out.push(RawExtractedSpan {
            format: "rocksdb_sstable",
            modality: MorphicModality::PhysicalSensor,
            modality_label: "sstable_data_blocks",
            label: format!("{engine}:data_blocks"),
            summary_text: format!(
                "{engine} SSTable sorted KV data blocks ({data_end} B) in {path}"
            ),
            byte_start: 0,
            byte_end: data_end.min(logical_size),
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: Vec::new(),
            sensor: vec![data_end as f32],
            spatial_xyz: None,
            matter_tags: vec![
                "medium:rocksdb_sstable".to_string(),
                format!("lsm_engine:{engine}"),
            ],
        });
    }
    if meta_sz > 0 && meta_off < logical_size && out.len() < max_spans {
        out.push(RawExtractedSpan {
            format: "rocksdb_sstable",
            modality: MorphicModality::PhysicalSensor,
            modality_label: "sstable_metaindex",
            label: format!("{engine}:metaindex_block"),
            summary_text: format!(
                "{engine} SSTable metaindex/filter handle ({meta_sz} B @ {meta_off}) in {path}"
            ),
            byte_start: meta_off,
            byte_end: meta_off.saturating_add(meta_sz).min(logical_size),
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: Vec::new(),
            sensor: vec![meta_sz as f32],
            spatial_xyz: None,
            matter_tags: vec!["medium:rocksdb_sstable".to_string()],
        });
    }
    if idx_sz > 0 && idx_off < logical_size && out.len() < max_spans {
        out.push(RawExtractedSpan {
            format: "rocksdb_sstable",
            modality: MorphicModality::PhysicalSensor,
            modality_label: "sstable_index",
            label: format!("{engine}:index_block"),
            summary_text: format!(
                "{engine} SSTable key-range index block ({idx_sz} B @ {idx_off}) in {path}"
            ),
            byte_start: idx_off,
            byte_end: idx_off.saturating_add(idx_sz).min(logical_size),
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: Vec::new(),
            sensor: vec![idx_sz as f32],
            spatial_xyz: None,
            matter_tags: vec!["medium:rocksdb_sstable".to_string()],
        });
    }
    Ok(out)
}

// ── 66. Blosc1 / Blosc2 Zarr Scientific Compressed Array Chunk (`.blosc`, `.b2nd`) ──

fn is_blosc_magic(bytes: &[u8], logical_size: u64) -> bool {
    if bytes.len() < 16 {
        return false;
    }
    let ver = bytes[0];
    let typesize = bytes[3];
    let nbytes = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as u64;
    let cbytes = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as u64;
    matches!(ver, 1..=5) && typesize > 0 && nbytes > 0 && cbytes == logical_size && cbytes >= 16
}

fn extract_blosc_zarr_spans(
    bytes: &[u8],
    logical_size: u64,
    path: &str,
    max_spans: usize,
) -> Vec<RawExtractedSpan> {
    if bytes.len() < 16 || max_spans == 0 {
        return Vec::new();
    }
    let ver = bytes[0];
    let flags = bytes[2];
    let typesize = bytes[3];
    let nbytes = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    let blocksize = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
    let cbytes = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as u64;
    if ver == 0 || typesize == 0 || nbytes == 0 {
        return Vec::new();
    }
    let comp_code = flags >> 5;
    let codec = match comp_code {
        0 => "blosclz",
        1 => "lz4",
        2 => "lz4hc",
        4 => "zlib",
        5 => "zstd",
        _ => "custom",
    };
    let mut out = vec![RawExtractedSpan {
        format: "blosc_zarr_chunk",
        modality: MorphicModality::PhysicalSensor,
        modality_label: "zarr_blosc_header",
        label: format!("blosc:v{ver}:{codec}:ts{typesize}"),
        summary_text: format!(
            "Blosc v{ver} ({codec}) Zarr chunk header (nbytes={nbytes}, cbytes={cbytes}, block={blocksize}, typesize={typesize}) in {path}"
        ),
        byte_start: 0,
        byte_end: 16.min(logical_size),
        t_start_ms: 0,
        t_end_ms: 0,
        media_duration_ms: 0,
        spectral: Vec::new(),
        visual: Vec::new(),
        sensor: vec![nbytes as f32, cbytes as f32, typesize as f32],
        spatial_xyz: None,
        matter_tags: vec![
            "medium:blosc_zarr_chunk".to_string(),
            format!("codec:{codec}"),
        ],
    }];
    if logical_size > 16 && out.len() < max_spans {
        out.push(RawExtractedSpan {
            format: "blosc_zarr_chunk",
            modality: MorphicModality::PhysicalSensor,
            modality_label: "zarr_blosc_blocks",
            label: "blosc:compressed_blocks".to_string(),
            summary_text: format!(
                "Blosc compressed ndarray block stream ({} B) in {path}",
                logical_size - 16
            ),
            byte_start: 16,
            byte_end: logical_size,
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: Vec::new(),
            sensor: vec![(logical_size - 16) as f32],
            spatial_xyz: None,
            matter_tags: vec!["medium:blosc_zarr_chunk".to_string()],
        });
    }
    out
}

// ── 67. RFC 8949 CBOR & MessagePack Binary RPC / IoT Payloads (`.cbor`, `.msgpack`, `.mpk`) ──

fn is_cbor_self_describe_magic(bytes: &[u8]) -> bool {
    bytes.len() >= 4 && bytes[0..3] == [0xD9, 0xD9, 0xF7]
}

fn extract_cbor_msgpack_spans(
    bytes: &[u8],
    logical_size: u64,
    path: &str,
    max_spans: usize,
) -> Vec<RawExtractedSpan> {
    if bytes.is_empty() || max_spans == 0 {
        return Vec::new();
    }
    let low = path.to_ascii_lowercase();
    let is_cbor = is_cbor_self_describe_magic(bytes) || low.ends_with(".cbor");
    let mut out = Vec::new();

    if is_cbor {
        let body_off = if is_cbor_self_describe_magic(bytes) {
            3usize
        } else {
            0usize
        };
        if body_off >= bytes.len() {
            return out;
        }
        let b0 = bytes[body_off];
        let major = b0 >> 5;
        let info = b0 & 0x1F;
        let count_hint = if info < 24 {
            usize::from(info)
        } else if info == 24 && body_off + 1 < bytes.len() {
            usize::from(bytes[body_off + 1])
        } else {
            0
        };
        out.push(RawExtractedSpan {
            format: "cbor_msgpack",
            modality: MorphicModality::Written,
            modality_label: "binary_document",
            label: format!("cbor:major{major}:items{count_hint}"),
            summary_text: format!(
                "RFC 8949 CBOR document (major={major}, top_items={count_hint}, {logical_size} B) in {path}"
            ),
            byte_start: body_off as u64,
            byte_end: logical_size,
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: Vec::new(),
            sensor: vec![major as f32, count_hint as f32, logical_size as f32],
            spatial_xyz: None,
            matter_tags: vec![
                "medium:cbor_msgpack".to_string(),
                "wire_codec:cbor".to_string(),
            ],
        });
        return out;
    }

    // MessagePack (`fixmap` `0x80..=0x8f`, `map16` `0xde`, `fixarray` `0x90..=0x9f`)
    let b0 = bytes[0];
    let (container_kind, entry_cnt, mut pos) = if (0x80..=0x8F).contains(&b0) {
        ("fixmap", usize::from(b0 & 0x0F), 1usize)
    } else if b0 == 0xDE && bytes.len() >= 3 {
        (
            "map16",
            u16::from_be_bytes([bytes[1], bytes[2]]) as usize,
            3usize,
        )
    } else if (0x90..=0x9F).contains(&b0) {
        ("fixarray", usize::from(b0 & 0x0F), 1usize)
    } else {
        ("msgpack_root", 1usize, bytes.len())
    };

    out.push(RawExtractedSpan {
        format: "cbor_msgpack",
        modality: MorphicModality::Written,
        modality_label: "binary_document",
        label: format!("msgpack:{container_kind}:{entry_cnt}"),
        summary_text: format!(
            "MessagePack {container_kind} document (entries={entry_cnt}, {logical_size} B) in {path}"
        ),
        byte_start: 0,
        byte_end: logical_size,
        t_start_ms: 0,
        t_end_ms: 0,
        media_duration_ms: 0,
        spectral: Vec::new(),
        visual: Vec::new(),
        sensor: vec![entry_cnt as f32, logical_size as f32],
        spatial_xyz: None,
        matter_tags: vec![
            "medium:cbor_msgpack".to_string(),
            "wire_codec:msgpack".to_string(),
        ],
    });

    // Extract top-level `fixstr` keys inside a MessagePack map when present
    if container_kind.ends_with("map") {
        for _ in 0..entry_cnt.min(16) {
            if out.len() >= max_spans || pos >= bytes.len() {
                break;
            }
            let kb = bytes[pos];
            if !(0xA0..=0xBF).contains(&kb) {
                break;
            }
            let klen = usize::from(kb & 0x1F);
            if pos + 1 + klen > bytes.len() {
                break;
            }
            let key_name = String::from_utf8_lossy(&bytes[pos + 1..pos + 1 + klen]).to_string();
            let val_start = pos + 1 + klen;
            if val_start >= bytes.len() {
                break;
            }
            let vb = bytes[val_start];
            let val_len = if vb <= 0x7F || vb >= 0xE0 || matches!(vb, 0xC0 | 0xC2 | 0xC3) {
                1usize
            } else if (0xA0..=0xBF).contains(&vb) {
                1 + usize::from(vb & 0x1F)
            } else if matches!(vb, 0xCC | 0xD0) {
                2
            } else if matches!(vb, 0xCD | 0xD1) {
                3
            } else if matches!(vb, 0xCA | 0xCE | 0xD2) {
                5
            } else if matches!(vb, 0xCB | 0xCF | 0xD3) {
                9
            } else if vb == 0xC4 && val_start + 1 < bytes.len() {
                2 + usize::from(bytes[val_start + 1])
            } else {
                break;
            };
            let val_end = val_start.saturating_add(val_len).min(bytes.len());
            out.push(RawExtractedSpan {
                format: "cbor_msgpack",
                modality: MorphicModality::Written,
                modality_label: "msgpack_field",
                label: format!("msgpack:field:{key_name}"),
                summary_text: format!(
                    "MessagePack field '{key_name}' ({} B) in {path}",
                    val_end - val_start
                ),
                byte_start: val_start as u64,
                byte_end: (val_end as u64).min(logical_size),
                t_start_ms: 0,
                t_end_ms: 0,
                media_duration_ms: 0,
                spectral: Vec::new(),
                visual: Vec::new(),
                sensor: vec![(val_end - val_start) as f32],
                spatial_xyz: None,
                matter_tags: vec!["medium:cbor_msgpack".to_string()],
            });
            pos = val_end;
        }
    }
    out
}


/// Inspect vector GIS (`.shp`, `.fgb`), Edge ML (`.tflite`), Vortex columnar (`.vortex`),
/// CoW KV (`.mdb`, `.bolt`, `.bbolt`), VFX/XR 3D (`.abc`, `.drc`), archival document/image
/// (`.jxl`, `.djvu`), broadcast media (`.aiff`, `.avi`), or stream-compressed (`.gz`, `.bz2`, `.lz4`)
/// spans in `world` (`world.inspect_gis_ml_vortex_spans`).
pub fn inspect_gis_ml_vortex_spans(
    world_rt: &WorldRuntime,
    world: &str,
    path: Option<&str>,
    path_prefix: Option<&str>,
    max_spans: usize,
) -> Result<JsonValue, QueryErrorResponse> {
    if let Some(p) = path.filter(|s| !s.trim().is_empty()) {
        let mut val = inspect_world_binary_header(world_rt, world, p)?;
        if let Some(obj) = val.as_object_mut() {
            let new_len_opt = obj
                .get_mut("spans")
                .and_then(|s| s.as_array_mut())
                .and_then(|arr| {
                    if arr.len() > max_spans {
                        arr.truncate(max_spans);
                        Some(arr.len())
                    } else {
                        None
                    }
                });
            if let Some(nl) = new_len_opt {
                obj.insert("span_count".to_string(), serde_json::json!(nl));
            }
        }
        return Ok(val);
    }
    if !world_rt.has_world(world) {
        return Err(QueryErrorResponse::execution_error(&format!(
            "world '{world}' not found"
        )));
    }
    let raw_prefix = path_prefix.unwrap_or("/").trim();
    let norm_prefix = if raw_prefix.is_empty() || raw_prefix == "/" {
        "/".to_string()
    } else if raw_prefix.starts_with('/') {
        raw_prefix.to_string()
    } else {
        format!("/{raw_prefix}")
    };
    let target_exts = [
        ".shp", ".fgb", ".tflite", ".vortex", ".mdb", ".bolt", ".bbolt", ".abc", ".drc", ".jxl",
        ".djvu", ".djv", ".aiff", ".aif", ".avi", ".gz", ".tgz", ".bz2", ".lz4",
    ];
    let mut items = Vec::new();
    for p in world_rt.list_effective_paths(world, true) {
        if norm_prefix != "/" && !p.starts_with(&norm_prefix) {
            continue;
        }
        let low = p.to_ascii_lowercase();
        if !target_exts.iter().any(|ext| low.ends_with(ext)) {
            continue;
        }
        if let Ok(mut info) = inspect_world_binary_header(world_rt, world, &p) {
            if let Some(obj) = info.as_object_mut() {
                let new_len_opt = obj
                    .get_mut("spans")
                    .and_then(|s| s.as_array_mut())
                    .and_then(|arr| {
                        if arr.len() > max_spans {
                            arr.truncate(max_spans);
                            Some(arr.len())
                        } else {
                            None
                        }
                    });
                if let Some(nl) = new_len_opt {
                    obj.insert("span_count".to_string(), serde_json::json!(nl));
                }
            }
            items.push(info);
        }
        if items.len() >= max_spans {
            break;
        }
    }
    Ok(serde_json::json!({
        "ok": true,
        "world": world,
        "path_prefix": norm_prefix,
        "file_count": items.len(),
        "files": items,
    }))
}

// ── 68. Universal Stream Compression: RFC 1952 gzip, bzip2, & LZ4 Frame (`.gz`, `.tgz`, `.bz2`, `.lz4`) ──

fn is_gzip_bzip2_lz4_magic(bytes: &[u8]) -> bool {
    let is_gz = bytes.len() >= 10 && bytes[0] == 0x1F && bytes[1] == 0x8B && bytes[2] == 0x08;
    let is_bz2 = bytes.len() >= 4
        && &bytes[0..3] == b"BZh"
        && (b'1'..=b'9').contains(&bytes[3]);
    let is_lz4 = bytes.len() >= 7 && bytes[0..4] == [0x04, 0x22, 0x4D, 0x18];
    is_gz || is_bz2 || is_lz4
}

fn extract_gzip_bzip2_lz4_sparse(
    world_rt: &WorldRuntime,
    world: &str,
    path: &str,
    max_spans: usize,
) -> Result<Vec<RawExtractedSpan>, QueryErrorResponse> {
    let Some((head, logical_size)) = world_rt.read_effective_range(world, path, 0, 4096)? else {
        return Ok(Vec::new());
    };
    if head.len() < 4 || max_spans == 0 {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();

    // 68a. RFC 1952 gzip
    if head.len() >= 10 && head[0] == 0x1F && head[1] == 0x8B && head[2] == 0x08 {
        let flg = head[3];
        let mtime = u32::from_le_bytes([head[4], head[5], head[6], head[7]]);
        let os_code = head[9];
        let mut pos = 10usize;
        if (flg & 0x04) != 0 && pos + 2 <= head.len() {
            let xlen = u16::from_le_bytes([head[pos], head[pos + 1]]) as usize;
            pos = pos.saturating_add(2 + xlen);
        }
        let mut orig_name = String::new();
        if (flg & 0x08) != 0 && pos < head.len() {
            let start = pos;
            while pos < head.len() && head[pos] != 0 {
                pos += 1;
            }
            orig_name = String::from_utf8_lossy(&head[start..pos]).to_string();
            if pos < head.len() {
                pos += 1;
            }
        }
        if (flg & 0x10) != 0 && pos < head.len() {
            while pos < head.len() && head[pos] != 0 {
                pos += 1;
            }
            if pos < head.len() {
                pos += 1;
            }
        }
        if (flg & 0x02) != 0 {
            pos = pos.saturating_add(2);
        }
        let hdr_end = (pos as u64).min(logical_size);
        let mut isize_u32 = 0u32;
        if logical_size >= 18
            && let Ok(Some((tail, _))) =
                world_rt.read_effective_range(world, path, logical_size - 8, 8)
            && tail.len() == 8
        {
            isize_u32 = u32::from_le_bytes([tail[4], tail[5], tail[6], tail[7]]);
        }
        let name_tag = if orig_name.is_empty() {
            "unnamed".to_string()
        } else {
            orig_name.clone()
        };
        out.push(RawExtractedSpan {
            format: "gzip_bzip2_lz4",
            modality: MorphicModality::PhysicalSensor,
            modality_label: "compressed_header",
            label: format!("gzip:header:{name_tag}"),
            summary_text: format!(
                "RFC 1952 gzip header (orig='{name_tag}', mtime={mtime}, os={os_code}, isize={isize_u32} B) in {path}"
            ),
            byte_start: 0,
            byte_end: hdr_end.max(10).min(logical_size),
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: Vec::new(),
            sensor: vec![hdr_end as f32, isize_u32 as f32, logical_size as f32],
            spatial_xyz: None,
            matter_tags: vec![
                "medium:gzip_bzip2_lz4".to_string(),
                "codec:gzip".to_string(),
            ],
        });
        if logical_size > hdr_end + 8 && out.len() < max_spans {
            let body_end = logical_size - 8;
            out.push(RawExtractedSpan {
                format: "gzip_bzip2_lz4",
                modality: MorphicModality::PhysicalSensor,
                modality_label: "compressed_stream",
                label: "gzip:deflate_stream".to_string(),
                summary_text: format!(
                    "RFC 1952 deflate payload ({} B -> isize={isize_u32} B) in {path}",
                    body_end - hdr_end
                ),
                byte_start: hdr_end,
                byte_end: body_end,
                t_start_ms: 0,
                t_end_ms: 0,
                media_duration_ms: 0,
                spectral: Vec::new(),
                visual: Vec::new(),
                sensor: vec![(body_end - hdr_end) as f32, isize_u32 as f32],
                spatial_xyz: None,
                matter_tags: vec!["medium:gzip_bzip2_lz4".to_string()],
            });
        }
        return Ok(out);
    }

    // 68b. bzip2 (`BZh1`..`BZh9`)
    if head.len() >= 4 && &head[0..3] == b"BZh" && (b'1'..=b'9').contains(&head[3]) {
        let blk_100k = u32::from(head[3] - b'0') * 100;
        out.push(RawExtractedSpan {
            format: "gzip_bzip2_lz4",
            modality: MorphicModality::PhysicalSensor,
            modality_label: "compressed_header",
            label: format!("bzip2:bwt_{blk_100k}k"),
            summary_text: format!(
                "bzip2 Burrows-Wheeler stream (block_size={blk_100k} KiB, {logical_size} B) in {path}"
            ),
            byte_start: 0,
            byte_end: 10.min(logical_size),
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: Vec::new(),
            sensor: vec![blk_100k as f32, logical_size as f32],
            spatial_xyz: None,
            matter_tags: vec![
                "medium:gzip_bzip2_lz4".to_string(),
                "codec:bzip2".to_string(),
            ],
        });
        if logical_size > 10 && out.len() < max_spans {
            out.push(RawExtractedSpan {
                format: "gzip_bzip2_lz4",
                modality: MorphicModality::PhysicalSensor,
                modality_label: "compressed_stream",
                label: "bzip2:blocks".to_string(),
                summary_text: format!(
                    "bzip2 compressed BWT block payload ({} B) in {path}",
                    logical_size - 4
                ),
                byte_start: 4,
                byte_end: logical_size,
                t_start_ms: 0,
                t_end_ms: 0,
                media_duration_ms: 0,
                spectral: Vec::new(),
                visual: Vec::new(),
                sensor: vec![(logical_size - 4) as f32],
                spatial_xyz: None,
                matter_tags: vec!["medium:gzip_bzip2_lz4".to_string()],
            });
        }
        return Ok(out);
    }

    // 68c. LZ4 Frame (`0x04 0x22 0x4D 0x18`)
    if head.len() >= 7 && head[0..4] == [0x04, 0x22, 0x4D, 0x18] {
        let flg = head[4];
        let bd = head[5];
        let has_content_size = (flg & 0x08) != 0;
        let has_dict_id = (flg & 0x01) != 0;
        let max_blk_kb = match (bd >> 4) & 0x07 {
            4 => 64u32,
            5 => 256,
            6 => 1024,
            7 => 4096,
            _ => 64,
        };
        let mut hdr_len = 7usize;
        let mut content_sz = 0u64;
        if has_content_size && head.len() >= 15 {
            content_sz = u64::from_le_bytes([
                head[6], head[7], head[8], head[9], head[10], head[11], head[12], head[13],
            ]);
            hdr_len += 8;
        }
        if has_dict_id {
            hdr_len += 4;
        }
        let hdr_end = (hdr_len as u64).min(logical_size);
        out.push(RawExtractedSpan {
            format: "gzip_bzip2_lz4",
            modality: MorphicModality::PhysicalSensor,
            modality_label: "compressed_header",
            label: format!("lz4:frame_{max_blk_kb}k"),
            summary_text: format!(
                "LZ4 frame descriptor (max_block={max_blk_kb} KiB, content_size={content_sz} B) in {path}"
            ),
            byte_start: 0,
            byte_end: hdr_end,
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: Vec::new(),
            sensor: vec![max_blk_kb as f32, content_sz as f32, logical_size as f32],
            spatial_xyz: None,
            matter_tags: vec![
                "medium:gzip_bzip2_lz4".to_string(),
                "codec:lz4".to_string(),
            ],
        });
        if logical_size > hdr_end && out.len() < max_spans {
            out.push(RawExtractedSpan {
                format: "gzip_bzip2_lz4",
                modality: MorphicModality::PhysicalSensor,
                modality_label: "compressed_stream",
                label: "lz4:data_blocks".to_string(),
                summary_text: format!(
                    "LZ4 frame compressed data blocks ({} B) in {path}",
                    logical_size - hdr_end
                ),
                byte_start: hdr_end,
                byte_end: logical_size,
                t_start_ms: 0,
                t_end_ms: 0,
                media_duration_ms: 0,
                spectral: Vec::new(),
                visual: Vec::new(),
                sensor: vec![(logical_size - hdr_end) as f32],
                spatial_xyz: None,
                matter_tags: vec!["medium:gzip_bzip2_lz4".to_string()],
            });
        }
    }
    Ok(out)
}

// ── 69. ISO/IEC 18181-1 JPEG XL & AT&T DjVu Archival Literature (`.jxl`, `.djvu`, `.djv`) ──

fn is_jxl_or_djvu_magic(bytes: &[u8]) -> bool {
    let is_jxl_naked = bytes.len() >= 2 && bytes[0] == 0xFF && bytes[1] == 0x0A;
    let is_jxl_box = bytes.len() >= 12
        && bytes[0..12] == [0x00, 0x00, 0x00, 0x0C, b'J', b'X', b'L', b' ', 0x0D, 0x0A, 0x87, 0x0A];
    let is_djvu = bytes.len() >= 16
        && &bytes[0..8] == b"AT&TFORM"
        && matches!(&bytes[12..16], b"DJVU" | b"DJVM" | b"DJVI" | b"THUM");
    is_jxl_naked || is_jxl_box || is_djvu
}

fn extract_jxl_djvu_spans(
    bytes: &[u8],
    logical_size: u64,
    path: &str,
    max_spans: usize,
) -> Vec<RawExtractedSpan> {
    if bytes.len() < 2 || max_spans == 0 {
        return Vec::new();
    }
    let mut out = Vec::new();

    // 69a. Naked JPEG XL codestream (`0xFF 0x0A`)
    if bytes[0] == 0xFF && bytes[1] == 0x0A {
        out.push(RawExtractedSpan {
            format: "jxl_djvu_doc",
            modality: MorphicModality::Image,
            modality_label: "jxl_codestream",
            label: "jxl:codestream".to_string(),
            summary_text: format!(
                "ISO/IEC 18181-1 JPEG XL naked codestream ({logical_size} B) in {path}"
            ),
            byte_start: 0,
            byte_end: logical_size,
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: vec![logical_size as f32, 1.0],
            sensor: Vec::new(),
            spatial_xyz: None,
            matter_tags: vec![
                "medium:jxl_djvu_doc".to_string(),
                "codec:jxl_naked".to_string(),
            ],
        });
        return out;
    }

    // 69b. ISOBMFF JPEG XL container (`JXL \r\n\x87\n`)
    if bytes.len() >= 12
        && bytes[0..12] == [0x00, 0x00, 0x00, 0x0C, b'J', b'X', b'L', b' ', 0x0D, 0x0A, 0x87, 0x0A]
    {
        let mut pos = 0usize;
        while pos + 8 <= bytes.len() && out.len() < max_spans {
            let sz32 = u32::from_be_bytes([
                bytes[pos],
                bytes[pos + 1],
                bytes[pos + 2],
                bytes[pos + 3],
            ]) as usize;
            let btype = String::from_utf8_lossy(&bytes[pos + 4..pos + 8]).trim().to_string();
            let box_len = if sz32 == 0 {
                bytes.len() - pos
            } else if sz32 == 1 && pos + 16 <= bytes.len() {
                u64::from_be_bytes([
                    bytes[pos + 8],
                    bytes[pos + 9],
                    bytes[pos + 10],
                    bytes[pos + 11],
                    bytes[pos + 12],
                    bytes[pos + 13],
                    bytes[pos + 14],
                    bytes[pos + 15],
                ]) as usize
            } else {
                sz32
            };
            if box_len < 8 {
                break;
            }
            let b_end = pos.saturating_add(box_len).min(bytes.len());
            if matches!(btype.as_str(), "JXL" | "jxlc" | "jxlp" | "Exif" | "xml" | "brob") {
                out.push(RawExtractedSpan {
                    format: "jxl_djvu_doc",
                    modality: MorphicModality::Image,
                    modality_label: "jxl_box",
                    label: format!("jxl:box:{btype}"),
                    summary_text: format!(
                        "JPEG XL container box '{btype}' ({} B) in {path}",
                        b_end - pos
                    ),
                    byte_start: pos as u64,
                    byte_end: (b_end as u64).min(logical_size),
                    t_start_ms: 0,
                    t_end_ms: 0,
                    media_duration_ms: 0,
                    spectral: Vec::new(),
                    visual: vec![(b_end - pos) as f32],
                    sensor: Vec::new(),
                    spatial_xyz: None,
                    matter_tags: vec![
                        "medium:jxl_djvu_doc".to_string(),
                        format!("box:{btype}"),
                    ],
                });
            }
            pos = b_end;
        }
        return out;
    }

    // 69c. AT&T DjVu (`AT&TFORM....DJVU` / `DJVM`)
    if bytes.len() >= 16 && &bytes[0..8] == b"AT&TFORM" {
        let form_kind = String::from_utf8_lossy(&bytes[12..16]).to_string();
        let mut pos = 16usize;
        while pos + 8 <= bytes.len() && out.len() < max_spans {
            let cid = String::from_utf8_lossy(&bytes[pos..pos + 4]).trim().to_string();
            let csz = u32::from_be_bytes([
                bytes[pos + 4],
                bytes[pos + 5],
                bytes[pos + 6],
                bytes[pos + 7],
            ]) as usize;
            let body_start = pos + 8;
            let body_end = body_start.saturating_add(csz).min(bytes.len());
            let mut summary = format!("DjVu ({form_kind}) chunk '{cid}' ({csz} B) in {path}");
            let mut vis = vec![csz as f32];
            if cid == "INFO" && body_end >= body_start + 8 {
                let w = u16::from_be_bytes([bytes[body_start], bytes[body_start + 1]]);
                let h = u16::from_be_bytes([bytes[body_start + 2], bytes[body_start + 3]]);
                let dpi = u16::from_le_bytes([bytes[body_start + 6], bytes[body_start + 7]]);
                summary = format!("DjVu page INFO ({w}x{h} @ {dpi} DPI) in {path}");
                vis = vec![w as f32, h as f32, dpi as f32];
            }
            out.push(RawExtractedSpan {
                format: "jxl_djvu_doc",
                modality: MorphicModality::Written,
                modality_label: "djvu_chunk",
                label: format!("djvu:{cid}"),
                summary_text: summary,
                byte_start: pos as u64,
                byte_end: (body_end as u64).min(logical_size),
                t_start_ms: 0,
                t_end_ms: 0,
                media_duration_ms: 0,
                spectral: Vec::new(),
                visual: vis,
                sensor: Vec::new(),
                spatial_xyz: None,
                matter_tags: vec![
                    "medium:jxl_djvu_doc".to_string(),
                    format!("djvu_form:{form_kind}"),
                ],
            });
            pos = body_start.saturating_add(csz + (csz & 1));
        }
    }
    out
}

// ── 70. Sony/ILM Alembic VFX Geometry Cache & Google Draco 3D Mesh (`.abc`, `.drc`) ──

fn is_alembic_or_draco_magic(bytes: &[u8]) -> bool {
    let is_abc = bytes.len() >= 16 && &bytes[0..5] == b"Ogawa" && bytes[5] == 0x00 && bytes[6] == 0xFF;
    let is_drc = bytes.len() >= 11 && &bytes[0..5] == b"DRACO";
    is_abc || is_drc
}

fn extract_alembic_draco_sparse(
    world_rt: &WorldRuntime,
    world: &str,
    path: &str,
    max_spans: usize,
) -> Result<Vec<RawExtractedSpan>, QueryErrorResponse> {
    let Some((head, logical_size)) = world_rt.read_effective_range(world, path, 0, 512)? else {
        return Ok(Vec::new());
    };
    if head.len() < 11 || max_spans == 0 {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();

    // 70a. Alembic Ogawa (`Ogawa\x00\xff` + u8[2] ver + u64_le root_group_pos)
    if head.len() >= 16 && &head[0..5] == b"Ogawa" && head[5] == 0x00 && head[6] == 0xFF {
        let ver_hi = head[7];
        let ver_lo = head[8];
        let root_off = u64::from_le_bytes([
            head[8], head[9], head[10], head[11], head[12], head[13], head[14], head[15],
        ]);
        // Standard Ogawa layout: bytes 0..5 = "Ogawa", 5 = frozen(0x00|0xff), 6..8 = version [0,1], 8..16 = u64_le root group offset
        let ogawa_ver = u16::from_be_bytes([head[6], head[7]]);
        let _ = (ver_hi, ver_lo);
        out.push(RawExtractedSpan {
            format: "alembic_draco_3d",
            modality: MorphicModality::Image,
            modality_label: "alembic_header",
            label: "alembic:ogawa_header".to_string(),
            summary_text: format!(
                "Alembic Ogawa VFX geometry cache header (ver=0x{ogawa_ver:04x}, root_off={root_off}, {logical_size} B) in {path}"
            ),
            byte_start: 0,
            byte_end: 16.min(logical_size),
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: vec![root_off as f32, logical_size as f32],
            sensor: Vec::new(),
            spatial_xyz: Some([0.0, 0.0, 0.0]),
            matter_tags: vec![
                "medium:alembic_draco_3d".to_string(),
                "vfx_container:ogawa".to_string(),
            ],
        });
        if root_off >= 16 && root_off < logical_size && out.len() < max_spans {
            let mut child_cnt = 0u64;
            if let Ok(Some((rg, _))) = world_rt.read_effective_range(world, path, root_off, 16)
                && rg.len() >= 8
            {
                child_cnt = u64::from_le_bytes([
                    rg[0], rg[1], rg[2], rg[3], rg[4], rg[5], rg[6], rg[7],
                ]);
            }
            if root_off > 16 {
                out.push(RawExtractedSpan {
                    format: "alembic_draco_3d",
                    modality: MorphicModality::Image,
                    modality_label: "alembic_geometry_streams",
                    label: "alembic:baked_samples".to_string(),
                    summary_text: format!(
                        "Alembic baked vertex/transform sample streams ({} B) in {path}",
                        root_off - 16
                    ),
                    byte_start: 16,
                    byte_end: root_off,
                    t_start_ms: 0,
                    t_end_ms: 0,
                    media_duration_ms: 0,
                    spectral: Vec::new(),
                    visual: vec![(root_off - 16) as f32],
                    sensor: Vec::new(),
                    spatial_xyz: Some([0.0, 0.0, 0.0]),
                    matter_tags: vec!["medium:alembic_draco_3d".to_string()],
                });
            }
            if out.len() < max_spans {
                out.push(RawExtractedSpan {
                    format: "alembic_draco_3d",
                    modality: MorphicModality::Image,
                    modality_label: "alembic_root_group",
                    label: format!("alembic:root_group:children{child_cnt}"),
                    summary_text: format!(
                        "Alembic Ogawa root object hierarchy group (@{root_off}, children={child_cnt}) in {path}"
                    ),
                    byte_start: root_off,
                    byte_end: logical_size,
                    t_start_ms: 0,
                    t_end_ms: 0,
                    media_duration_ms: 0,
                    spectral: Vec::new(),
                    visual: vec![child_cnt as f32],
                    sensor: Vec::new(),
                    spatial_xyz: Some([0.0, 0.0, 0.0]),
                    matter_tags: vec!["medium:alembic_draco_3d".to_string()],
                });
            }
        }
        return Ok(out);
    }

    // 70b. Google Draco (`DRACO` + major + minor + encoder_type + encoder_method + flags_u16_le)
    if head.len() >= 11 && &head[0..5] == b"DRACO" {
        let major = head[5];
        let minor = head[6];
        let enc_type = head[7];
        let enc_method = head[8];
        let flags = u16::from_le_bytes([head[9], head[10]]);
        let geom_kind = match enc_type {
            0 => "point_cloud",
            1 => "triangular_mesh",
            _ => "geometry",
        };
        out.push(RawExtractedSpan {
            format: "alembic_draco_3d",
            modality: MorphicModality::Image,
            modality_label: "draco_header",
            label: format!("draco:v{major}.{minor}:{geom_kind}"),
            summary_text: format!(
                "Google Draco {major}.{minor} {geom_kind} header (method={enc_method}, flags=0x{flags:04x}) in {path}"
            ),
            byte_start: 0,
            byte_end: 11.min(logical_size),
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: vec![major as f32, minor as f32, enc_type as f32],
            sensor: Vec::new(),
            spatial_xyz: Some([0.0, 0.0, 0.0]),
            matter_tags: vec![
                "medium:alembic_draco_3d".to_string(),
                format!("draco_geom:{geom_kind}"),
            ],
        });
        if logical_size > 11 && out.len() < max_spans {
            out.push(RawExtractedSpan {
                format: "alembic_draco_3d",
                modality: MorphicModality::Image,
                modality_label: "draco_bitstream",
                label: format!("draco:{geom_kind}_payload"),
                summary_text: format!(
                    "Draco Edgebreaker connectivity + quantized attribute bitstream ({} B) in {path}",
                    logical_size - 11
                ),
                byte_start: 11,
                byte_end: logical_size,
                t_start_ms: 0,
                t_end_ms: 0,
                media_duration_ms: 0,
                spectral: Vec::new(),
                visual: vec![(logical_size - 11) as f32],
                sensor: Vec::new(),
                spatial_xyz: Some([0.0, 0.0, 0.0]),
                matter_tags: vec!["medium:alembic_draco_3d".to_string()],
            });
        }
    }
    Ok(out)
}

// ── 71. Studio AIFF/AIFC PCM Audio & Broadcast RIFF AVI Video (`.aiff`, `.aif`, `.avi`) ──

fn is_aiff_or_avi_magic(bytes: &[u8]) -> bool {
    let is_aiff = bytes.len() >= 12
        && &bytes[0..4] == b"FORM"
        && matches!(&bytes[8..12], b"AIFF" | b"AIFC");
    let is_avi = bytes.len() >= 12
        && &bytes[0..4] == b"RIFF"
        && matches!(&bytes[8..12], b"AVI " | b"AVIX");
    is_aiff || is_avi
}

fn parse_ieee754_ext80_sample_rate(b: &[u8; 10]) -> u32 {
    let exp = (u16::from_be_bytes([b[0], b[1]]) & 0x7FFF) as i32;
    let mant = u64::from_be_bytes([b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9]]);
    if exp == 0 || mant == 0 {
        return 44_100;
    }
    let shift = 16383 + 63 - exp;
    let sr = if (0..64).contains(&shift) {
        (mant >> shift) as u32
    } else if shift < 0 && (-shift) < 16 {
        (mant << (-shift)) as u32
    } else {
        44_100
    };
    sr.clamp(1_000, 384_000)
}

fn extract_aiff_avi_spans(
    bytes: &[u8],
    logical_size: u64,
    path: &str,
    window_ms: u64,
    max_spans: usize,
) -> Vec<RawExtractedSpan> {
    if bytes.len() < 12 || max_spans == 0 {
        return Vec::new();
    }
    let mut out = Vec::new();

    // 71a. Apple / Studio IFF AIFF / AIFC
    if &bytes[0..4] == b"FORM" && matches!(&bytes[8..12], b"AIFF" | b"AIFC") {
        let mut channels = 2u16;
        let mut num_frames = 0u32;
        let mut sample_bits = 16u16;
        let mut sample_rate = 44_100u32;
        let mut ssnd_pcm: Option<(usize, usize)> = None;

        let mut pos = 12usize;
        while pos + 8 <= bytes.len() {
            let cid = &bytes[pos..pos + 4];
            let csz = u32::from_be_bytes([
                bytes[pos + 4],
                bytes[pos + 5],
                bytes[pos + 6],
                bytes[pos + 7],
            ]) as usize;
            let body_start = pos + 8;
            let body_end = body_start.saturating_add(csz).min(bytes.len());
            if cid == b"COMM" && body_end >= body_start + 18 {
                let c = &bytes[body_start..body_end];
                channels = u16::from_be_bytes([c[0], c[1]]).max(1);
                num_frames = u32::from_be_bytes([c[2], c[3], c[4], c[5]]);
                sample_bits = u16::from_be_bytes([c[6], c[7]]).max(8);
                let sr_bytes = [
                    c[8], c[9], c[10], c[11], c[12], c[13], c[14], c[15], c[16], c[17],
                ];
                sample_rate = parse_ieee754_ext80_sample_rate(&sr_bytes);
            } else if cid == b"SSND" && body_end >= body_start + 8 {
                let snd_off = u32::from_be_bytes([
                    bytes[body_start],
                    bytes[body_start + 1],
                    bytes[body_start + 2],
                    bytes[body_start + 3],
                ]) as usize;
                let pcm_start = body_start.saturating_add(8 + snd_off).min(body_end);
                ssnd_pcm = Some((pcm_start, body_end));
            }
            pos = body_start.saturating_add(csz + (csz & 1));
        }

        let total_dur_ms = (u64::from(num_frames).saturating_mul(1_000)) / u64::from(sample_rate);
        out.push(RawExtractedSpan {
            format: "aiff_avi_media",
            modality: MorphicModality::Audio,
            modality_label: "aiff_comm_header",
            label: format!("aiff:comm:{sample_rate}hz:{channels}ch"),
            summary_text: format!(
                "AIFF studio audio header ({channels}ch, {sample_bits}-bit, {sample_rate} Hz, {num_frames} frames) in {path}"
            ),
            byte_start: 0,
            byte_end: 54.min(logical_size),
            t_start_ms: 0,
            t_end_ms: total_dur_ms,
            media_duration_ms: total_dur_ms,
            spectral: vec![sample_rate as f32, channels as f32, sample_bits as f32],
            visual: Vec::new(),
            sensor: Vec::new(),
            spatial_xyz: None,
            matter_tags: vec![
                "medium:aiff_avi_media".to_string(),
                "codec:aiff_pcm".to_string(),
            ],
        });

        if let Some((pcm_start, pcm_end)) = ssnd_pcm
            && pcm_end > pcm_start
            && out.len() < max_spans
        {
            let frame_bytes = (usize::from(sample_bits).div_ceil(8))
                .saturating_mul(usize::from(channels))
                .max(1);
            let avail_frames = (pcm_end - pcm_start) / frame_bytes;
            let frames_per_win =
                (((u64::from(sample_rate)).saturating_mul(window_ms)) / 1_000).max(1) as usize;
            let mut f0 = 0usize;
            let mut widx = 0usize;
            while f0 < avail_frames && out.len() < max_spans {
                let f1 = (f0 + frames_per_win).min(avail_frames);
                let b0 = pcm_start + f0 * frame_bytes;
                let b1 = pcm_start + f1 * frame_bytes;
                let ts0 = (f0 as u64 * 1_000) / u64::from(sample_rate);
                let ts1 = ((f1 as u64 * 1_000) / u64::from(sample_rate)).max(ts0 + 1);
                out.push(RawExtractedSpan {
                    format: "aiff_avi_media",
                    modality: MorphicModality::Audio,
                    modality_label: "audio_pcm_window",
                    label: format!("aiff:ssnd_win_{widx}"),
                    summary_text: format!(
                        "AIFF SSND PCM window #{widx} ({ts0}..{ts1} ms, {} B) in {path}",
                        b1 - b0
                    ),
                    byte_start: b0 as u64,
                    byte_end: (b1 as u64).min(logical_size),
                    t_start_ms: ts0,
                    t_end_ms: ts1,
                    media_duration_ms: total_dur_ms.max(ts1),
                    spectral: vec![(b1 - b0) as f32, sample_rate as f32],
                    visual: Vec::new(),
                    sensor: Vec::new(),
                    spatial_xyz: None,
                    matter_tags: vec!["medium:aiff_avi_media".to_string()],
                });
                f0 = f1;
                widx += 1;
            }
        }
        return out;
    }

    // 71b. Broadcast RIFF AVI (`RIFF....AVI `)
    if &bytes[0..4] == b"RIFF" && matches!(&bytes[8..12], b"AVI " | b"AVIX") {
        let mut usec_per_frame = 33_333u32;
        let mut total_frames = 0u32;
        let mut streams = 1u32;
        let mut width = 0u32;
        let mut height = 0u32;
        let mut movi_span: Option<(u64, u64)> = None;

        let mut pos = 12usize;
        while pos + 8 <= bytes.len() {
            let cid = &bytes[pos..pos + 4];
            let csz = u32::from_le_bytes([
                bytes[pos + 4],
                bytes[pos + 5],
                bytes[pos + 6],
                bytes[pos + 7],
            ]) as usize;
            let body_start = pos + 8;
            let body_end = body_start.saturating_add(csz).min(bytes.len());
            if cid == b"LIST" && body_end >= body_start + 4 {
                let ltype = &bytes[body_start..body_start + 4];
                if ltype == b"hdrl" {
                    let mut sub = body_start + 4;
                    while sub + 8 <= body_end {
                        let scid = &bytes[sub..sub + 4];
                        let scsz = u32::from_le_bytes([
                            bytes[sub + 4],
                            bytes[sub + 5],
                            bytes[sub + 6],
                            bytes[sub + 7],
                        ]) as usize;
                        let sb = sub + 8;
                        if scid == b"avih" && sb + 40 <= body_end {
                            usec_per_frame = u32::from_le_bytes([
                                bytes[sb],
                                bytes[sb + 1],
                                bytes[sb + 2],
                                bytes[sb + 3],
                            ])
                            .max(1);
                            total_frames = u32::from_le_bytes([
                                bytes[sb + 16],
                                bytes[sb + 17],
                                bytes[sb + 18],
                                bytes[sb + 19],
                            ]);
                            streams = u32::from_le_bytes([
                                bytes[sb + 24],
                                bytes[sb + 25],
                                bytes[sb + 26],
                                bytes[sb + 27],
                            ])
                            .max(1);
                            width = u32::from_le_bytes([
                                bytes[sb + 32],
                                bytes[sb + 33],
                                bytes[sb + 34],
                                bytes[sb + 35],
                            ]);
                            height = u32::from_le_bytes([
                                bytes[sb + 36],
                                bytes[sb + 37],
                                bytes[sb + 38],
                                bytes[sb + 39],
                            ]);
                        }
                        sub = sb.saturating_add(scsz + (scsz & 1));
                    }
                } else if ltype == b"movi" {
                    movi_span = Some((pos as u64, (body_end as u64).min(logical_size)));
                }
            }
            pos = body_start.saturating_add(csz + (csz & 1));
        }

        let dur_ms = (u64::from(total_frames).saturating_mul(u64::from(usec_per_frame))) / 1_000;
        out.push(RawExtractedSpan {
            format: "aiff_avi_media",
            modality: MorphicModality::Image,
            modality_label: "avi_header",
            label: format!("avi:avih:{width}x{height}:{streams}streams"),
            summary_text: format!(
                "RIFF AVI container ({width}x{height}, {total_frames} frames, {streams} streams, {dur_ms} ms) in {path}"
            ),
            byte_start: 0,
            byte_end: movi_span.map_or(logical_size.min(256), |(ms, _)| ms.max(12)),
            t_start_ms: 0,
            t_end_ms: dur_ms,
            media_duration_ms: dur_ms,
            spectral: Vec::new(),
            visual: vec![width as f32, height as f32, total_frames as f32],
            sensor: Vec::new(),
            spatial_xyz: None,
            matter_tags: vec![
                "medium:aiff_avi_media".to_string(),
                "codec:riff_avi".to_string(),
            ],
        });
        if let Some((ms, me)) = movi_span
            && me > ms
            && out.len() < max_spans
        {
            out.push(RawExtractedSpan {
                format: "aiff_avi_media",
                modality: MorphicModality::Image,
                modality_label: "avi_movi_stream",
                label: "avi:movi_packets".to_string(),
                summary_text: format!(
                    "RIFF AVI interleaved 'movi' audio/video packets ({} B) in {path}",
                    me - ms
                ),
                byte_start: ms,
                byte_end: me,
                t_start_ms: 0,
                t_end_ms: dur_ms,
                media_duration_ms: dur_ms,
                spectral: Vec::new(),
                visual: vec![(me - ms) as f32],
                sensor: Vec::new(),
                spatial_xyz: None,
                matter_tags: vec!["medium:aiff_avi_media".to_string()],
            });
        }
    }
    out
}

// ── 72. Symas LMDB & etcd/Consul BoltDB CoW B+Tree KV Engines (`.mdb`, `.bolt`, `.bbolt`) ──

fn detect_lmdb_or_bolt_meta(bytes: &[u8]) -> Option<(&'static str, u32, u64)> {
    // Both LMDB (`0xBEEFC0DE`) and BoltDB (`0xED0CDAED`) place their 32-bit magic inside page 0's
    // meta header (typically offset 16 or 20 on 64-bit, or offset 12 on 32-bit).
    for off in [16usize, 20, 12, 24] {
        if off + 8 <= bytes.len() {
            let m = u32::from_le_bytes([
                bytes[off],
                bytes[off + 1],
                bytes[off + 2],
                bytes[off + 3],
            ]);
            if m == 0xBEEF_C0DE {
                let psize = if off + 12 <= bytes.len() {
                    u32::from_le_bytes([
                        bytes[off + 8],
                        bytes[off + 9],
                        bytes[off + 10],
                        bytes[off + 11],
                    ])
                } else {
                    4096
                };
                let page_sz = if psize.is_power_of_two() && (512..=65536).contains(&psize) {
                    psize
                } else {
                    4096
                };
                return Some(("lmdb", page_sz, off as u64));
            }
            if m == 0xED0C_DAED {
                let psize = if off + 12 <= bytes.len() {
                    u32::from_le_bytes([
                        bytes[off + 8],
                        bytes[off + 9],
                        bytes[off + 10],
                        bytes[off + 11],
                    ])
                } else {
                    4096
                };
                let page_sz = if psize.is_power_of_two() && (512..=65536).contains(&psize) {
                    psize
                } else {
                    4096
                };
                return Some(("boltdb", page_sz, off as u64));
            }
        }
    }
    None
}

fn is_lmdb_or_boltdb_magic(bytes: &[u8]) -> bool {
    detect_lmdb_or_bolt_meta(bytes).is_some()
}

fn extract_lmdb_boltdb_sparse(
    world_rt: &WorldRuntime,
    world: &str,
    path: &str,
    max_spans: usize,
) -> Result<Vec<RawExtractedSpan>, QueryErrorResponse> {
    let Some((head, logical_size)) = world_rt.read_effective_range(world, path, 0, 65_536)? else {
        return Ok(Vec::new());
    };
    if max_spans == 0 {
        return Ok(Vec::new());
    }
    let Some((engine, page_size, magic_off)) = detect_lmdb_or_bolt_meta(&head) else {
        return Ok(Vec::new());
    };
    let ps = u64::from(page_size);
    let meta_bytes = (ps * 2).min(logical_size);
    let total_pages = logical_size / ps.max(1);
    let mut out = vec![RawExtractedSpan {
        format: "lmdb_boltdb_kv",
        modality: MorphicModality::PhysicalSensor,
        modality_label: "cow_btree_meta",
        label: format!("{engine}:meta_pages:ps{page_size}"),
        summary_text: format!(
            "{engine} Copy-on-Write B+Tree dual meta-pages (page_size={page_size} B, total_pages={total_pages}, magic@{magic_off}) in {path}"
        ),
        byte_start: 0,
        byte_end: meta_bytes.max(1).min(logical_size),
        t_start_ms: 0,
        t_end_ms: 0,
        media_duration_ms: 0,
        spectral: Vec::new(),
        visual: Vec::new(),
        sensor: vec![page_size as f32, total_pages as f32, logical_size as f32],
        spatial_xyz: None,
        matter_tags: vec![
            "medium:lmdb_boltdb_kv".to_string(),
            format!("kv_engine:{engine}"),
        ],
    }];
    if logical_size > meta_bytes && out.len() < max_spans {
        out.push(RawExtractedSpan {
            format: "lmdb_boltdb_kv",
            modality: MorphicModality::PhysicalSensor,
            modality_label: "cow_btree_pages",
            label: format!("{engine}:btree_data_pages"),
            summary_text: format!(
                "{engine} CoW B+Tree branch/leaf/overflow pages ({} B) in {path}",
                logical_size - meta_bytes
            ),
            byte_start: meta_bytes,
            byte_end: logical_size,
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: Vec::new(),
            sensor: vec![(logical_size - meta_bytes) as f32],
            spatial_xyz: None,
            matter_tags: vec!["medium:lmdb_boltdb_kv".to_string()],
        });
    }
    Ok(out)
}

// ── 73. TensorFlow Lite Edge/Mobile NPU FlatBuffers Model (`.tflite`) ──

fn is_tflite_magic(bytes: &[u8]) -> bool {
    bytes.len() >= 8 && matches!(&bytes[4..8], b"TFL3" | b"TFL2")
}

fn extract_tflite_spans(
    bytes: &[u8],
    logical_size: u64,
    path: &str,
    max_spans: usize,
) -> Vec<RawExtractedSpan> {
    if !is_tflite_magic(bytes) || max_spans == 0 {
        return Vec::new();
    }
    let root_off = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as u64;
    let ident = String::from_utf8_lossy(&bytes[4..8]).to_string();
    let hdr_end = root_off.max(8).min(logical_size);
    let mut out = vec![RawExtractedSpan {
        format: "tflite_edge_ml",
        modality: MorphicModality::PhysicalSensor,
        modality_label: "tflite_flatbuffer_header",
        label: format!("tflite:{ident}:root@{root_off}"),
        summary_text: format!(
            "TensorFlow Lite ({ident}) FlatBuffers edge model header (root_table@{root_off}, {logical_size} B) in {path}"
        ),
        byte_start: 0,
        byte_end: hdr_end,
        t_start_ms: 0,
        t_end_ms: 0,
        media_duration_ms: 0,
        spectral: Vec::new(),
        visual: Vec::new(),
        sensor: vec![root_off as f32, logical_size as f32],
        spatial_xyz: None,
        matter_tags: vec![
            "medium:tflite_edge_ml".to_string(),
            format!("tflite_magic:{ident}"),
        ],
    }];
    if logical_size > hdr_end && out.len() < max_spans {
        out.push(RawExtractedSpan {
            format: "tflite_edge_ml",
            modality: MorphicModality::PhysicalSensor,
            modality_label: "tflite_subgraph_weights",
            label: "tflite:subgraphs_and_buffers".to_string(),
            summary_text: format!(
                "TensorFlow Lite FlatBuffer operator subgraphs & quantized NPU weight buffers ({} B) in {path}",
                logical_size - hdr_end
            ),
            byte_start: hdr_end,
            byte_end: logical_size,
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: Vec::new(),
            sensor: vec![(logical_size - hdr_end) as f32],
            spatial_xyz: None,
            matter_tags: vec!["medium:tflite_edge_ml".to_string()],
        });
    }
    out
}

// ── 74. Vector GIS: ESRI Shapefile & Cloud-Native FlatGeobuf (`.shp`, `.fgb`) ──

fn is_shapefile_or_fgb_magic(bytes: &[u8]) -> bool {
    let is_shp = bytes.len() >= 100
        && bytes[0..4] == [0x00, 0x00, 0x27, 0x0A]
        && u32::from_le_bytes([bytes[28], bytes[29], bytes[30], bytes[31]]) == 1000;
    let is_fgb = bytes.len() >= 12 && bytes[0..8] == *b"fgb\x03fgb\x01";
    is_shp || is_fgb
}

fn extract_shapefile_fgb_spans(
    bytes: &[u8],
    logical_size: u64,
    path: &str,
    max_spans: usize,
) -> Vec<RawExtractedSpan> {
    if max_spans == 0 {
        return Vec::new();
    }
    let mut out = Vec::new();

    // 74a. ESRI Shapefile (`.shp`, 100-byte header + variable big-endian record headers)
    if bytes.len() >= 100
        && bytes[0..4] == [0x00, 0x00, 0x27, 0x0A]
        && u32::from_le_bytes([bytes[28], bytes[29], bytes[30], bytes[31]]) == 1000
    {
        let shape_type = i32::from_le_bytes([bytes[32], bytes[33], bytes[34], bytes[35]]);
        let read_f64_le = |off: usize| -> f64 {
            f64::from_le_bytes([
                bytes[off],
                bytes[off + 1],
                bytes[off + 2],
                bytes[off + 3],
                bytes[off + 4],
                bytes[off + 5],
                bytes[off + 6],
                bytes[off + 7],
            ])
        };
        let xmin = read_f64_le(36);
        let ymin = read_f64_le(44);
        let xmax = read_f64_le(52);
        let ymax = read_f64_le(60);
        let zmin = read_f64_le(68);
        let zmax = read_f64_le(76);
        let cx = if xmin.is_finite() && xmax.is_finite() {
            ((xmin + xmax) * 0.5) as f32
        } else {
            0.0
        };
        let cy = if ymin.is_finite() && ymax.is_finite() {
            ((ymin + ymax) * 0.5) as f32
        } else {
            0.0
        };
        let cz = if zmin.is_finite() && zmax.is_finite() {
            ((zmin + zmax) * 0.5) as f32
        } else {
            0.0
        };
        let geom_name = match shape_type {
            1 | 11 | 21 => "point",
            3 | 13 | 23 => "polyline",
            5 | 15 | 25 => "polygon",
            8 | 18 | 28 => "multipoint",
            31 => "multipatch",
            _ => "geometry",
        };
        out.push(RawExtractedSpan {
            format: "shapefile_fgb_gis",
            modality: MorphicModality::PhysicalSensor,
            modality_label: "gis_mbr_header",
            label: format!("shp:header:{geom_name}"),
            summary_text: format!(
                "ESRI Shapefile {geom_name} MBR ([{xmin:.4},{ymin:.4}]..[{xmax:.4},{ymax:.4}]) in {path}"
            ),
            byte_start: 0,
            byte_end: 100.min(logical_size),
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: Vec::new(),
            sensor: vec![xmin as f32, ymin as f32, xmax as f32, ymax as f32],
            spatial_xyz: Some([cx, cy, cz]),
            matter_tags: vec![
                "medium:shapefile_fgb_gis".to_string(),
                format!("gis_geom:{geom_name}"),
            ],
        });

        let mut pos = 100usize;
        while pos + 8 <= bytes.len() && out.len() < max_spans {
            let rec_no = u32::from_be_bytes([
                bytes[pos],
                bytes[pos + 1],
                bytes[pos + 2],
                bytes[pos + 3],
            ]);
            let content_words = u32::from_be_bytes([
                bytes[pos + 4],
                bytes[pos + 5],
                bytes[pos + 6],
                bytes[pos + 7],
            ]) as usize;
            let content_bytes = content_words.saturating_mul(2);
            if content_bytes < 4 {
                break;
            }
            let rec_end = (pos + 8).saturating_add(content_bytes).min(bytes.len());
            let mut feat_xyz = [cx, cy, cz];
            if pos + 28 <= rec_end {
                let r_type = i32::from_le_bytes([
                    bytes[pos + 8],
                    bytes[pos + 9],
                    bytes[pos + 10],
                    bytes[pos + 11],
                ]);
                if matches!(r_type, 1 | 11 | 21) {
                    let px = read_f64_le(pos + 12) as f32;
                    let py = read_f64_le(pos + 20) as f32;
                    if px.is_finite() && py.is_finite() {
                        feat_xyz = [px, py, cz];
                    }
                }
            }
            out.push(RawExtractedSpan {
                format: "shapefile_fgb_gis",
                modality: MorphicModality::PhysicalSensor,
                modality_label: "gis_feature",
                label: format!("shp:feature_{rec_no}"),
                summary_text: format!(
                    "Shapefile {geom_name} record #{rec_no} ({} B) in {path}",
                    rec_end - pos
                ),
                byte_start: pos as u64,
                byte_end: (rec_end as u64).min(logical_size),
                t_start_ms: 0,
                t_end_ms: 0,
                media_duration_ms: 0,
                spectral: Vec::new(),
                visual: Vec::new(),
                sensor: vec![rec_no as f32, (rec_end - pos) as f32],
                spatial_xyz: Some(feat_xyz),
                matter_tags: vec!["medium:shapefile_fgb_gis".to_string()],
            });
            pos = rec_end;
        }
        return out;
    }

    // 74b. Cloud-Native FlatGeobuf (`fgb\x03fgb\x01` + u32_le header_len)
    if bytes.len() >= 12 && bytes[0..8] == *b"fgb\x03fgb\x01" {
        let hdr_len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as u64;
        let hdr_end = (12 + hdr_len).min(logical_size);
        out.push(RawExtractedSpan {
            format: "shapefile_fgb_gis",
            modality: MorphicModality::PhysicalSensor,
            modality_label: "fgb_header",
            label: "fgb:crs_schema_header".to_string(),
            summary_text: format!(
                "FlatGeobuf v3.1 cloud-native vector GIS header ({hdr_len} B) in {path}"
            ),
            byte_start: 0,
            byte_end: hdr_end,
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: Vec::new(),
            sensor: vec![hdr_len as f32, logical_size as f32],
            spatial_xyz: Some([0.0, 0.0, 0.0]),
            matter_tags: vec![
                "medium:shapefile_fgb_gis".to_string(),
                "gis_format:flatgeobuf".to_string(),
            ],
        });
        if logical_size > hdr_end && out.len() < max_spans {
            out.push(RawExtractedSpan {
                format: "shapefile_fgb_gis",
                modality: MorphicModality::PhysicalSensor,
                modality_label: "fgb_hilbert_rtree_features",
                label: "fgb:packed_hilbert_rtree_and_features".to_string(),
                summary_text: format!(
                    "FlatGeobuf packed Hilbert R-tree index + feature buffers ({} B) in {path}",
                    logical_size - hdr_end
                ),
                byte_start: hdr_end,
                byte_end: logical_size,
                t_start_ms: 0,
                t_end_ms: 0,
                media_duration_ms: 0,
                spectral: Vec::new(),
                visual: Vec::new(),
                sensor: vec![(logical_size - hdr_end) as f32],
                spatial_xyz: Some([0.0, 0.0, 0.0]),
                matter_tags: vec!["medium:shapefile_fgb_gis".to_string()],
            });
        }
    }
    out
}

// ── 75. Linux Foundation / SpiralDB Vortex Cascaded Columnar File (`.vortex`) ──

fn is_vortex_magic(bytes: &[u8]) -> bool {
    bytes.len() >= 4 && &bytes[0..4] == b"VTXF"
}

fn extract_vortex_file_sparse(
    world_rt: &WorldRuntime,
    world: &str,
    path: &str,
    max_spans: usize,
) -> Result<Vec<RawExtractedSpan>, QueryErrorResponse> {
    let Some((head, logical_size)) = world_rt.read_effective_range(world, path, 0, 64)? else {
        return Ok(Vec::new());
    };
    if !is_vortex_magic(&head) || max_spans == 0 {
        return Ok(Vec::new());
    }
    // Vortex File Specification: `VTXF` 4B leading magic + aligned array data buffers +
    // FlatBuffer DType/Layout/Footer + 32..64B Postscript + 2B version + 2B postscript_len + `VTXF` 4B trailing magic!
    let mut footer_start = logical_size.saturating_sub(64).max(4);
    let mut version_u16 = 1u16;
    let mut has_eof_magic = false;
    let tail_probe = 64u64.min(logical_size);
    if tail_probe >= 12
        && let Ok(Some((tail, _))) =
            world_rt.read_effective_range(world, path, logical_size - tail_probe, tail_probe as usize)
        && tail.len() >= 8
        && &tail[tail.len() - 4..] == b"VTXF"
    {
        has_eof_magic = true;
        let ps_len = u16::from_le_bytes([tail[tail.len() - 6], tail[tail.len() - 5]]) as u64;
        version_u16 = u16::from_le_bytes([tail[tail.len() - 8], tail[tail.len() - 7]]);
        let eof_envelope = ps_len.saturating_add(8);
        if eof_envelope < logical_size {
            footer_start = (logical_size - eof_envelope).max(4);
        }
        // If postscript begins with a `u64_le` DType/layout segment offset inside the file, include it in footer span
        if ps_len >= 8 && tail.len() >= (eof_envelope as usize) {
            let ps_off_in_tail = tail.len() - (eof_envelope as usize);
            let seg_off = u64::from_le_bytes([
                tail[ps_off_in_tail],
                tail[ps_off_in_tail + 1],
                tail[ps_off_in_tail + 2],
                tail[ps_off_in_tail + 3],
                tail[ps_off_in_tail + 4],
                tail[ps_off_in_tail + 5],
                tail[ps_off_in_tail + 6],
                tail[ps_off_in_tail + 7],
            ]);
            if seg_off >= 4 && seg_off < footer_start {
                footer_start = seg_off;
            }
        }
    }

    let mut out = Vec::new();
    if footer_start > 4 {
        out.push(RawExtractedSpan {
            format: "vortex_file",
            modality: MorphicModality::PhysicalSensor,
            modality_label: "vortex_array_buffers",
            label: format!("vortex:v{version_u16}:cascaded_segments"),
            summary_text: format!(
                "Vortex v{version_u16} cascaded compressed columnar array segments ({} B, eof_magic={has_eof_magic}) in {path}",
                footer_start - 4
            ),
            byte_start: 4,
            byte_end: footer_start,
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: Vec::new(),
            sensor: vec![(footer_start - 4) as f32, version_u16 as f32],
            spatial_xyz: None,
            matter_tags: vec![
                "medium:vortex_file".to_string(),
                "lakehouse:vortex".to_string(),
            ],
        });
    }
    if logical_size > footer_start && out.len() < max_spans {
        out.push(RawExtractedSpan {
            format: "vortex_file",
            modality: MorphicModality::PhysicalSensor,
            modality_label: "vortex_postscript_footer",
            label: "vortex:dtype_layout_postscript".to_string(),
            summary_text: format!(
                "Vortex DType + FlatBuffer layout + postscript footer ({} B @ {footer_start}) in {path}",
                logical_size - footer_start
            ),
            byte_start: footer_start,
            byte_end: logical_size,
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: Vec::new(),
            sensor: vec![(logical_size - footer_start) as f32],
            spatial_xyz: None,
            matter_tags: vec!["medium:vortex_file".to_string()],
        });
    }
    Ok(out)
}

/// Inspect indexed zero-tag binary CAS spans for a world file (focused on lakehouse, firmware,
/// embedded OLAP, cinema HDR, Wire IPC, Core ML, 3MF/IFC BIM, and TSDB artifacts).
pub fn inspect_lakehouse_firmware_bim_spans(
    world_rt: &WorldRuntime,
    world: &str,
    path: &str,
    max_spans: usize,
) -> Result<JsonValue, QueryErrorResponse> {
    if !world_rt.has_world(world) {
        return Err(QueryErrorResponse::execution_error(&format!(
            "world '{world}' not found"
        )));
    }
    let norm_path = if path.trim().starts_with('/') {
        path.trim().to_string()
    } else {
        format!("/{}", path.trim())
    };
    let cap = max_spans.clamp(1, 512);
    let raw_spans = extract_spans_for_world_file(world_rt, world, &norm_path, 1_000, cap)?;
    let detected_format = raw_spans
        .first()
        .map(|s| s.format)
        .unwrap_or("unrecognized");
    let items: Vec<JsonValue> = raw_spans
        .into_iter()
        .map(|s| {
            let citation_uri = format_seekable_dav_uri(
                world,
                &norm_path,
                s.byte_start,
                s.byte_end,
                s.t_start_ms,
                s.t_end_ms,
            );
            serde_json::json!({
                "format": s.format,
                "modality": s.modality_label,
                "label": s.label,
                "byte_start": s.byte_start,
                "byte_end": s.byte_end,
                "byte_len": s.byte_end.saturating_sub(s.byte_start),
                "spatial_xyz": s.spatial_xyz,
                "features": if !s.visual.is_empty() { s.visual } else { s.sensor },
                "summary_text": s.summary_text,
                "citation_uri": citation_uri,
            })
        })
        .collect();
    Ok(serde_json::json!({
        "ok": true,
        "world": world,
        "path": norm_path,
        "detected_format": detected_format,
        "supported_format_catalog_count": 100,
        "span_count": items.len(),
        "spans": items,
    }))
}

/// Inspect indexed zero-tag binary CAS spans for Protobuf DescriptorSet/Wire, PyTorch/NPZ tensors,
/// OpenVDB/BPHYSICS volumes, Camera RAW DNG/CR3, Gerber/LEF/DEF EDA, Linux eBPF BTF, Redis RDB/AOF,
/// and WMO GRIB2 weather cubes (`world.inspect_protobuf_openvdb_ebpf_spans`).
pub fn inspect_protobuf_openvdb_ebpf_spans(
    world_rt: &WorldRuntime,
    world: &str,
    path: &str,
    max_spans: usize,
) -> Result<JsonValue, QueryErrorResponse> {
    inspect_lakehouse_firmware_bim_spans(world_rt, world, path, max_spans)
}

/// Inspect indexed zero-tag binary CAS spans for Quantum QPY/Stim, Tandem Mass Spec mzML/MGF,
/// Molecular SDF/PDB/mmCIF, SPICE/Touchstone RF, Parasolid/IGES CAD, CAN BLF/MDF4, Seismic SEG-Y/miniSEED,
/// Continuous Profiling JFR/pprof, and Forensic EVTX/systemd journal (`world.inspect_quantum_cad_proteomics_spans`).
pub fn inspect_quantum_cad_proteomics_spans(
    world_rt: &WorldRuntime,
    world: &str,
    path: &str,
    max_spans: usize,
) -> Result<JsonValue, QueryErrorResponse> {
    inspect_lakehouse_firmware_bim_spans(world_rt, world, path, max_spans)
}

// ── 76. Lance Multimodal AI Columnar Lakehouse File (`.lance`) ──

fn is_lance_eof_magic_in_buf(bytes: &[u8], logical_size: u64) -> bool {
    bytes.len() >= 40
        && (bytes.len() as u64) == logical_size
        && &bytes[bytes.len() - 4..] == b"LANC"
}

fn extract_lance_columnar_sparse(
    world_rt: &WorldRuntime,
    world: &str,
    path: &str,
    max_spans: usize,
) -> Result<Vec<RawExtractedSpan>, QueryErrorResponse> {
    let Some((_, logical_size)) = world_rt.read_effective_range(world, path, 0, 8)? else {
        return Ok(Vec::new());
    };
    if logical_size < 40 || max_spans == 0 {
        return Ok(Vec::new());
    }
    let Some((tail, _)) =
        world_rt.read_effective_range(world, path, logical_size - 40, 40)?
    else {
        return Ok(Vec::new());
    };
    if tail.len() < 40 || &tail[36..40] != b"LANC" {
        return Ok(Vec::new());
    }

    let read_u64 = |off: usize| -> u64 {
        u64::from_le_bytes([
            tail[off],
            tail[off + 1],
            tail[off + 2],
            tail[off + 3],
            tail[off + 4],
            tail[off + 5],
            tail[off + 6],
            tail[off + 7],
        ])
    };
    let read_u32 = |off: usize| -> u32 {
        u32::from_le_bytes([tail[off], tail[off + 1], tail[off + 2], tail[off + 3]])
    };
    let col_meta_start = read_u64(0);
    let col_meta_pos_start = read_u64(8);
    let _global_buf_pos_start = read_u64(16);
    let num_global_buffers = read_u32(24);
    let num_columns = read_u32(28);
    let major_ver = u16::from_le_bytes([tail[32], tail[33]]);
    let minor_ver = u16::from_le_bytes([tail[34], tail[35]]);

    let footer_anchor = if col_meta_start > 0 && col_meta_start <= logical_size - 40 {
        col_meta_start
    } else if col_meta_pos_start > 0 && col_meta_pos_start <= logical_size - 40 {
        col_meta_pos_start
    } else {
        logical_size - 40
    };

    let mut out = Vec::new();
    if footer_anchor > 0 {
        out.push(RawExtractedSpan {
            format: "lance_columnar",
            modality: MorphicModality::PhysicalSensor,
            modality_label: "lance_data_pages",
            label: format!("lance:v{major_ver}.{minor_ver}:column_pages"),
            summary_text: format!(
                "Lance v{major_ver}.{minor_ver} multimodal columnar data pages ({footer_anchor} B, cols={num_columns}, global_bufs={num_global_buffers}) in {path}"
            ),
            byte_start: 0,
            byte_end: footer_anchor,
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: Vec::new(),
            sensor: vec![
                footer_anchor as f32,
                num_columns as f32,
                num_global_buffers as f32,
            ],
            spatial_xyz: None,
            matter_tags: vec![
                "medium:lance_columnar".to_string(),
                "lakehouse:lance".to_string(),
            ],
        });
    }
    if out.len() < max_spans {
        out.push(RawExtractedSpan {
            format: "lance_columnar",
            modality: MorphicModality::PhysicalSensor,
            modality_label: "lance_eof_footer",
            label: format!("lance:footer:{num_columns}cols"),
            summary_text: format!(
                "Lance column metadata + 40B LANC EOF footer ({} B @ {footer_anchor}, cols={num_columns}) in {path}",
                logical_size - footer_anchor
            ),
            byte_start: footer_anchor,
            byte_end: logical_size,
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: Vec::new(),
            sensor: vec![num_columns as f32, (logical_size - footer_anchor) as f32],
            spatial_xyz: None,
            matter_tags: vec!["medium:lance_columnar".to_string()],
        });
    }
    Ok(out)
}

// ── 77. DuckDB Embedded Analytical OLAP Database (`.duckdb`) ──

fn is_duckdb_magic(bytes: &[u8]) -> bool {
    bytes.len() >= 20 && &bytes[8..12] == b"DUCK"
}

fn extract_duckdb_database_sparse(
    world_rt: &WorldRuntime,
    world: &str,
    path: &str,
    max_spans: usize,
) -> Result<Vec<RawExtractedSpan>, QueryErrorResponse> {
    let Some((head, logical_size)) = world_rt.read_effective_range(world, path, 0, 12_288)? else {
        return Ok(Vec::new());
    };
    if !is_duckdb_magic(&head) || max_spans == 0 {
        return Ok(Vec::new());
    }
    let storage_ver = u64::from_le_bytes([
        head[12], head[13], head[14], head[15], head[16], head[17], head[18], head[19],
    ]);
    let hdr_bytes = 12_288u64.min(logical_size);
    let block_count_est = logical_size.saturating_sub(hdr_bytes) / 262_144;
    let mut out = vec![RawExtractedSpan {
        format: "duckdb_database",
        modality: MorphicModality::PhysicalSensor,
        modality_label: "duckdb_main_header",
        label: format!("duckdb:v{storage_ver}:dual_headers"),
        summary_text: format!(
            "DuckDB storage v{storage_ver} MainHeader + alternating DatabaseHeader slots ({hdr_bytes} B, est_256k_blocks={block_count_est}) in {path}"
        ),
        byte_start: 0,
        byte_end: hdr_bytes,
        t_start_ms: 0,
        t_end_ms: 0,
        media_duration_ms: 0,
        spectral: Vec::new(),
        visual: Vec::new(),
        sensor: vec![storage_ver as f32, block_count_est as f32, logical_size as f32],
        spatial_xyz: None,
        matter_tags: vec![
            "medium:duckdb_database".to_string(),
            format!("duckdb_version:{storage_ver}"),
        ],
    }];
    if logical_size > hdr_bytes && out.len() < max_spans {
        out.push(RawExtractedSpan {
            format: "duckdb_database",
            modality: MorphicModality::PhysicalSensor,
            modality_label: "duckdb_block_arena",
            label: "duckdb:columnar_rowgroup_blocks".to_string(),
            summary_text: format!(
                "DuckDB 256 KiB compressed columnar row-group & catalog block arena ({} B) in {path}",
                logical_size - hdr_bytes
            ),
            byte_start: hdr_bytes,
            byte_end: logical_size,
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: Vec::new(),
            sensor: vec![(logical_size - hdr_bytes) as f32, block_count_est as f32],
            spatial_xyz: None,
            matter_tags: vec!["medium:duckdb_database".to_string()],
        });
    }
    Ok(out)
}

// ── 78. Apple Neural Engine / Core ML Protobuf Model (`.mlmodel`) ──

fn read_pb_varint(bytes: &[u8], pos: &mut usize) -> Option<u64> {
    let mut acc = 0u64;
    let mut shift = 0u32;
    for _ in 0..10 {
        let b = *bytes.get(*pos)?;
        *pos += 1;
        acc |= u64::from(b & 0x7F) << shift;
        if (b & 0x80) == 0 {
            return Some(acc);
        }
        shift += 7;
    }
    None
}

fn is_coreml_mlmodel_magic(bytes: &[u8]) -> bool {
    if bytes.len() < 8 || bytes[0] != 0x08 {
        return false;
    }
    let mut pos = 1usize;
    let Some(spec_ver) = read_pb_varint(bytes, &mut pos) else {
        return false;
    };
    if !(1..=15).contains(&spec_ver) {
        return false;
    }
    let Some(tag2) = read_pb_varint(bytes, &mut pos) else {
        return false;
    };
    // Core ML `Model.proto`: field 2 (`0x12`) is `ModelDescription description` (length-delimited)!
    if tag2 != 0x12 {
        return false;
    }
    let Some(desc_len) = read_pb_varint(bytes, &mut pos) else {
        return false;
    };
    desc_len > 0 && pos.saturating_add(desc_len as usize) <= bytes.len()
}

fn extract_coreml_mlmodel_spans(
    bytes: &[u8],
    logical_size: u64,
    path: &str,
    max_spans: usize,
) -> Vec<RawExtractedSpan> {
    if bytes.len() < 4 || max_spans == 0 {
        return Vec::new();
    }
    let mut pos = 0usize;
    let mut spec_ver = 0u64;
    let mut desc_span: Option<(u64, u64)> = None;
    let mut arch_spans: Vec<(u64, u64, u64)> = Vec::new();

    while pos < bytes.len() {
        let field_start = pos as u64;
        let Some(tag_wire) = read_pb_varint(bytes, &mut pos) else {
            break;
        };
        let field_no = tag_wire >> 3;
        let wire_type = tag_wire & 0x07;
        match wire_type {
            0 => {
                let Some(v) = read_pb_varint(bytes, &mut pos) else {
                    break;
                };
                if field_no == 1 {
                    spec_ver = v;
                }
            }
            1 => {
                if pos + 8 > bytes.len() {
                    break;
                }
                pos += 8;
            }
            2 => {
                let Some(len) = read_pb_varint(bytes, &mut pos) else {
                    break;
                };
                let end = pos.saturating_add(len as usize);
                if end > bytes.len() {
                    if field_no >= 200 {
                        arch_spans.push((field_no, field_start, logical_size));
                    }
                    break;
                }
                if field_no == 2 {
                    desc_span = Some((field_start, end as u64));
                } else if field_no >= 200 {
                    arch_spans.push((field_no, field_start, end as u64));
                }
                pos = end;
            }
            5 => {
                if pos + 4 > bytes.len() {
                    break;
                }
                pos += 4;
            }
            _ => break,
        }
    }

    if spec_ver == 0 || desc_span.is_none() {
        return Vec::new();
    }

    let mut out = Vec::new();
    if let Some((ds, de)) = desc_span {
        out.push(RawExtractedSpan {
            format: "coreml_mlmodel",
            modality: MorphicModality::PhysicalSensor,
            modality_label: "coreml_model_description",
            label: format!("coreml:spec_v{spec_ver}:description"),
            summary_text: format!(
                "Core ML spec v{spec_ver} ModelDescription I/O tensor signatures & metadata ({} B) in {path}",
                de.saturating_sub(ds)
            ),
            byte_start: 0,
            byte_end: de.min(logical_size),
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: Vec::new(),
            sensor: vec![spec_ver as f32, de as f32],
            spatial_xyz: None,
            matter_tags: vec![
                "medium:coreml_mlmodel".to_string(),
                format!("coreml_spec:{spec_ver}"),
            ],
        });
    }
    for (fno, s_off, e_off) in arch_spans {
        if out.len() >= max_spans {
            break;
        }
        let kind = match fno {
            502 => "mlProgram_mil",
            500 | 403 | 303 | 200 => "neuralNetwork",
            201..=203 => "pipeline",
            _ => "compute_graph",
        };
        out.push(RawExtractedSpan {
            format: "coreml_mlmodel",
            modality: MorphicModality::PhysicalSensor,
            modality_label: "coreml_compute_payload",
            label: format!("coreml:{kind}:tag{fno}"),
            summary_text: format!(
                "Core ML {kind} (field #{fno}) ANE/GPU compute graph & weights ({} B) in {path}",
                e_off.saturating_sub(s_off)
            ),
            byte_start: s_off.min(logical_size),
            byte_end: e_off.min(logical_size),
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: Vec::new(),
            sensor: vec![fno as f32, e_off.saturating_sub(s_off) as f32],
            spatial_xyz: None,
            matter_tags: vec!["medium:coreml_mlmodel".to_string()],
        });
    }
    out
}

// ── 79. SMPTE 268M Cinema DPX & Kodak Cineon HDR Film Scans (`.dpx`, `.cin`) ──

fn is_dpx_or_cineon_magic(bytes: &[u8]) -> bool {
    if bytes.len() < 24 {
        return false;
    }
    matches!(
        &bytes[0..4],
        b"SDPX"
            | b"XPDS"
            | [0x80, 0x2A, 0x5F, 0xD7]
            | [0xD7, 0x5F, 0x2A, 0x80]
    )
}

fn extract_cinema_dpx_cineon_spans(
    bytes: &[u8],
    logical_size: u64,
    path: &str,
) -> Vec<RawExtractedSpan> {
    if !is_dpx_or_cineon_magic(bytes) {
        return Vec::new();
    }
    let is_dpx = matches!(&bytes[0..4], b"SDPX" | b"XPDS");
    let big_endian = matches!(&bytes[0..4], b"SDPX" | [0x80, 0x2A, 0x5F, 0xD7]);
    let read_u32 = |off: usize| -> u32 {
        if off + 4 > bytes.len() {
            return 0;
        }
        let b = [bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]];
        if big_endian {
            u32::from_be_bytes(b)
        } else {
            u32::from_le_bytes(b)
        }
    };

    let data_offset = (read_u32(4) as u64).clamp(24, logical_size);
    let (width, height, bit_depth, kind_label) = if is_dpx {
        let w = if bytes.len() >= 776 { read_u32(772) } else { 0 };
        let h = if bytes.len() >= 780 { read_u32(776) } else { 0 };
        let bd = bytes.get(803).copied().unwrap_or(10);
        (w, h, bd, "SMPTE-268M-DPX")
    } else {
        let w = if bytes.len() >= 204 { read_u32(200) } else { 0 };
        let h = if bytes.len() >= 208 { read_u32(204) } else { 0 };
        let bd = bytes.get(213).copied().unwrap_or(10);
        (w, h, bd, "Kodak-Cineon")
    };

    let mut out = vec![RawExtractedSpan {
        format: "cinema_dpx_cineon",
        modality: MorphicModality::Image,
        modality_label: "cinema_colorimetric_header",
        label: format!("dpx:{kind_label}:header"),
        summary_text: format!(
            "{kind_label} film header ({width}x{height} @ {bit_depth}-bit, data_offset={data_offset}) in {path}"
        ),
        byte_start: 0,
        byte_end: data_offset,
        t_start_ms: 0,
        t_end_ms: 0,
        media_duration_ms: 0,
        spectral: Vec::new(),
        visual: vec![width as f32, height as f32, bit_depth as f32],
        sensor: Vec::new(),
        spatial_xyz: None,
        matter_tags: vec![
            "medium:cinema_dpx_cineon".to_string(),
            format!("cinema_container:{kind_label}"),
        ],
    }];
    if logical_size > data_offset {
        out.push(RawExtractedSpan {
            format: "cinema_dpx_cineon",
            modality: MorphicModality::Image,
            modality_label: "cinema_hdr_raster",
            label: format!("dpx:{width}x{height}:{bit_depth}bit_raster"),
            summary_text: format!(
                "{kind_label} uncompressed {bit_depth}-bit log/HDR image elements ({} B) in {path}",
                logical_size - data_offset
            ),
            byte_start: data_offset,
            byte_end: logical_size,
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: vec![
                width as f32,
                height as f32,
                bit_depth as f32,
                (logical_size - data_offset) as f32,
            ],
            sensor: Vec::new(),
            spatial_xyz: None,
            matter_tags: vec!["medium:cinema_dpx_cineon".to_string()],
        });
    }
    out
}

// ── 80. 3D Manufacturing Format & BuildingSMART IFC BIM (`.3mf`, `.ifc`) ──

fn is_3mf_or_ifc_bim_magic(bytes: &[u8]) -> bool {
    let head = &bytes[..bytes.len().min(4096)];
    if head.starts_with(b"PK\x03\x04") {
        let s = String::from_utf8_lossy(head);
        if s.contains("3D/3dmodel.model") || s.contains("3dmodel.model") {
            return true;
        }
    }
    if head.starts_with(b"ISO-10303-21;") {
        let up = String::from_utf8_lossy(head).to_ascii_uppercase();
        if up.contains("FILE_SCHEMA") && up.contains("'IFC") {
            return true;
        }
    }
    false
}

fn extract_threemf_ifc_bim_spans(
    bytes: &[u8],
    logical_size: u64,
    path: &str,
    max_spans: usize,
) -> Vec<RawExtractedSpan> {
    if max_spans == 0 || bytes.is_empty() {
        return Vec::new();
    }
    // 80a. 3MF OPC ZIP package (`PK\x03\x04` local file headers containing `3D/3dmodel.model`)
    if bytes.starts_with(b"PK\x03\x04") {
        let mut out = Vec::new();
        let mut pos = 0usize;
        while pos + 30 <= bytes.len() && out.len() < max_spans {
            if &bytes[pos..pos + 4] != b"PK\x03\x04" {
                break;
            }
            let comp_size = u32::from_le_bytes([
                bytes[pos + 18],
                bytes[pos + 19],
                bytes[pos + 20],
                bytes[pos + 21],
            ]) as usize;
            let uncomp_size = u32::from_le_bytes([
                bytes[pos + 22],
                bytes[pos + 23],
                bytes[pos + 24],
                bytes[pos + 25],
            ]);
            let name_len = u16::from_le_bytes([bytes[pos + 26], bytes[pos + 27]]) as usize;
            let extra_len = u16::from_le_bytes([bytes[pos + 28], bytes[pos + 29]]) as usize;
            let hdr_end = pos.saturating_add(30).saturating_add(name_len).saturating_add(extra_len);
            if hdr_end > bytes.len() {
                break;
            }
            let entry_name =
                String::from_utf8_lossy(&bytes[pos + 30..pos + 30 + name_len]).to_string();
            let entry_end = hdr_end.saturating_add(comp_size).min(bytes.len());
            out.push(RawExtractedSpan {
                format: "threemf_ifc_bim",
                modality: MorphicModality::PhysicalSensor,
                modality_label: "threemf_opc_part",
                label: format!("3mf:{entry_name}"),
                summary_text: format!(
                    "3MF Additive Manufacturing OPC part '{entry_name}' (comp={comp_size} B, uncomp={uncomp_size} B) in {path}"
                ),
                byte_start: pos as u64,
                byte_end: (entry_end as u64).min(logical_size),
                t_start_ms: 0,
                t_end_ms: 0,
                media_duration_ms: 0,
                spectral: Vec::new(),
                visual: Vec::new(),
                sensor: vec![comp_size as f32, uncomp_size as f32],
                spatial_xyz: Some([0.0, 0.0, 0.0]),
                matter_tags: vec![
                    "medium:threemf_ifc_bim".to_string(),
                    "bim_cad:3mf".to_string(),
                ],
            });
            if entry_end <= pos {
                break;
            }
            pos = entry_end;
        }
        return out;
    }

    // 80b. BuildingSMART IFC (`ISO-10303-21;` + `FILE_SCHEMA(('IFC...'))` + `DATA;`)
    if bytes.starts_with(b"ISO-10303-21;") {
        let text = String::from_utf8_lossy(bytes);
        let upper = text.to_ascii_uppercase();
        let schema_tag = if upper.contains("IFC4X3") {
            "IFC4X3"
        } else if upper.contains("IFC4") {
            "IFC4"
        } else {
            "IFC2X3"
        };
        let data_off = upper.find("DATA;").unwrap_or(bytes.len().min(256));
        let mut wall_cnt = 0usize;
        let mut slab_cnt = 0usize;
        let mut storey_cnt = 0usize;
        let mut cx = 0.0f32;
        let mut cy = 0.0f32;
        let mut cz = 0.0f32;
        let mut pt_cnt = 0usize;

        for line in upper[data_off..].lines() {
            if line.contains("IFCWALL") {
                wall_cnt += 1;
            } else if line.contains("IFCSLAB") {
                slab_cnt += 1;
            } else if line.contains("IFCBUILDINGSTOREY") {
                storey_cnt += 1;
            } else if let Some(p_idx) = line.find("IFCCARTESIANPOINT((") {
                let rest = &line[p_idx + 19..];
                if let Some(close) = rest.find("))") {
                    let mut nums = rest[..close]
                        .split(',')
                        .filter_map(|t| t.trim().parse::<f32>().ok());
                    if let (Some(x), Some(y)) = (nums.next(), nums.next()) {
                        let z = nums.next().unwrap_or(0.0);
                        if x.is_finite() && y.is_finite() && z.is_finite() {
                            cx += x;
                            cy += y;
                            cz += z;
                            pt_cnt += 1;
                        }
                    }
                }
            }
        }
        let centroid = if pt_cnt > 0 {
            [
                cx / (pt_cnt as f32),
                cy / (pt_cnt as f32),
                cz / (pt_cnt as f32),
            ]
        } else {
            [0.0, 0.0, 0.0]
        };

        let hdr_end = (data_off as u64).max(13).min(logical_size);
        let mut out = vec![RawExtractedSpan {
            format: "threemf_ifc_bim",
            modality: MorphicModality::PhysicalSensor,
            modality_label: "ifc_bim_header",
            label: format!("ifc:{schema_tag}:header"),
            summary_text: format!(
                "BuildingSMART {schema_tag} BIM STEP header ({hdr_end} B) in {path}"
            ),
            byte_start: 0,
            byte_end: hdr_end,
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: Vec::new(),
            sensor: vec![hdr_end as f32],
            spatial_xyz: Some(centroid),
            matter_tags: vec![
                "medium:threemf_ifc_bim".to_string(),
                format!("ifc_schema:{schema_tag}"),
            ],
        }];
        if logical_size > hdr_end && out.len() < max_spans {
            out.push(RawExtractedSpan {
                format: "threemf_ifc_bim",
                modality: MorphicModality::PhysicalSensor,
                modality_label: "ifc_bim_entities",
                label: format!("ifc:{schema_tag}:spatial_hierarchy"),
                summary_text: format!(
                    "IFC {schema_tag} BIM entity graph (storeys={storey_cnt}, walls={wall_cnt}, slabs={slab_cnt}, pts={pt_cnt}) in {path}"
                ),
                byte_start: hdr_end,
                byte_end: logical_size,
                t_start_ms: 0,
                t_end_ms: 0,
                media_duration_ms: 0,
                spectral: Vec::new(),
                visual: Vec::new(),
                sensor: vec![
                    storey_cnt as f32,
                    wall_cnt as f32,
                    slab_cnt as f32,
                    pt_cnt as f32,
                ],
                spatial_xyz: Some(centroid),
                matter_tags: vec!["medium:threemf_ifc_bim".to_string()],
            });
        }
        return out;
    }
    Vec::new()
}


// ── 81. Cap'n Proto & FlatBuffers Zero-Copy Wire Buffers (`.capnp`, `.fb`, `.binfb`) ──

fn parse_capnp_segment_table(bytes: &[u8], logical_size: u64) -> Option<(usize, Vec<u64>)> {
    if bytes.len() < 16 {
        return None;
    }
    let seg_minus_one = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
    if seg_minus_one > 63 {
        return None;
    }
    let num_segs = seg_minus_one + 1;
    let hdr_u32s = 1 + num_segs;
    let padded_u32s = if hdr_u32s.is_multiple_of(2) {
        hdr_u32s
    } else {
        hdr_u32s + 1
    };
    let hdr_bytes = padded_u32s * 4;
    if hdr_bytes + 8 > bytes.len() {
        return None;
    }
    let mut seg_byte_lens = Vec::with_capacity(num_segs);
    let mut sum_bytes = hdr_bytes as u64;
    for i in 0..num_segs {
        let off = 4 + i * 4;
        let words = u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
            as u64;
        if words == 0 || words > (1 << 28) {
            return None;
        }
        let sb = words * 8;
        seg_byte_lens.push(sb);
        sum_bytes = sum_bytes.saturating_add(sb);
    }
    if sum_bytes != logical_size {
        return None;
    }
    // Root pointer word at `bytes[hdr_bytes..hdr_bytes+8]` must be a valid Cap'n Proto struct (0) or list (1) pointer
    let ptr_lo = u32::from_le_bytes([
        bytes[hdr_bytes],
        bytes[hdr_bytes + 1],
        bytes[hdr_bytes + 2],
        bytes[hdr_bytes + 3],
    ]);
    if (ptr_lo & 0x03) > 1 {
        return None;
    }
    Some((hdr_bytes, seg_byte_lens))
}

fn parse_flatbuffer_header(bytes: &[u8]) -> Option<(usize, String, u16, u16)> {
    if bytes.len() < 16 || is_tflite_magic(bytes) {
        return None;
    }
    let root_off = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
    if root_off < 8 || root_off + 4 > bytes.len() {
        return None;
    }
    let id_slice = &bytes[4..8];
    if !id_slice
        .iter()
        .all(|&b| b.is_ascii_alphanumeric() || b == b'_')
    {
        return None;
    }
    let vtable_rel = i32::from_le_bytes([
        bytes[root_off],
        bytes[root_off + 1],
        bytes[root_off + 2],
        bytes[root_off + 3],
    ]);
    let vtable_pos = (root_off as isize) - (vtable_rel as isize);
    if vtable_pos < 4 || (vtable_pos as usize) + 4 > bytes.len() {
        return None;
    }
    let vp = vtable_pos as usize;
    let vt_len = u16::from_le_bytes([bytes[vp], bytes[vp + 1]]);
    let obj_len = u16::from_le_bytes([bytes[vp + 2], bytes[vp + 3]]);
    if vt_len < 4 || !vt_len.is_multiple_of(2) || obj_len < 4 || vp + (vt_len as usize) > bytes.len()
    {
        return None;
    }
    Some((
        root_off,
        String::from_utf8_lossy(id_slice).to_string(),
        vt_len,
        obj_len,
    ))
}

fn is_capnp_or_flatbuf_magic(bytes: &[u8], logical_size: u64) -> bool {
    parse_capnp_segment_table(bytes, logical_size).is_some()
        || parse_flatbuffer_header(bytes).is_some()
}

fn extract_capnp_flatbuf_wire_spans(
    bytes: &[u8],
    logical_size: u64,
    path: &str,
    max_spans: usize,
) -> Vec<RawExtractedSpan> {
    if max_spans == 0 {
        return Vec::new();
    }
    if let Some((hdr_bytes, seg_lens)) = parse_capnp_segment_table(bytes, logical_size) {
        let mut out = vec![RawExtractedSpan {
            format: "capnp_flatbuf_wire",
            modality: MorphicModality::PhysicalSensor,
            modality_label: "capnp_segment_table",
            label: format!("capnp:segment_table:{}segs", seg_lens.len()),
            summary_text: format!(
                "Cap'n Proto zero-copy framing header ({} segments, {hdr_bytes} B) in {path}",
                seg_lens.len()
            ),
            byte_start: 0,
            byte_end: hdr_bytes as u64,
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: Vec::new(),
            sensor: vec![seg_lens.len() as f32, hdr_bytes as f32],
            spatial_xyz: None,
            matter_tags: vec![
                "medium:capnp_flatbuf_wire".to_string(),
                "wire_codec:capnproto".to_string(),
            ],
        }];
        let mut cur = hdr_bytes as u64;
        for (idx, sb) in seg_lens.into_iter().enumerate() {
            if out.len() >= max_spans {
                break;
            }
            let next = (cur + sb).min(logical_size);
            out.push(RawExtractedSpan {
                format: "capnp_flatbuf_wire",
                modality: MorphicModality::PhysicalSensor,
                modality_label: "capnp_arena_segment",
                label: format!("capnp:segment_{idx}"),
                summary_text: format!(
                    "Cap'n Proto 64-bit word-aligned arena segment #{idx} ({sb} B) in {path}"
                ),
                byte_start: cur,
                byte_end: next,
                t_start_ms: 0,
                t_end_ms: 0,
                media_duration_ms: 0,
                spectral: Vec::new(),
                visual: Vec::new(),
                sensor: vec![idx as f32, sb as f32],
                spatial_xyz: None,
                matter_tags: vec!["medium:capnp_flatbuf_wire".to_string()],
            });
            cur = next;
        }
        return out;
    }

    if let Some((root_off, ident, vt_len, obj_len)) = parse_flatbuffer_header(bytes) {
        let split = (root_off as u64).min(logical_size);
        let mut out = vec![RawExtractedSpan {
            format: "capnp_flatbuf_wire",
            modality: MorphicModality::PhysicalSensor,
            modality_label: "flatbuffers_vtable_header",
            label: format!("flatbuf:{ident}:vtable"),
            summary_text: format!(
                "FlatBuffers '{ident}' root pointer + vtable descriptor (vtable={vt_len} B, inline_obj={obj_len} B, root@{root_off}) in {path}"
            ),
            byte_start: 0,
            byte_end: split,
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: Vec::new(),
            sensor: vec![vt_len as f32, obj_len as f32, root_off as f32],
            spatial_xyz: None,
            matter_tags: vec![
                "medium:capnp_flatbuf_wire".to_string(),
                format!("flatbuf_id:{ident}"),
            ],
        }];
        if logical_size > split && out.len() < max_spans {
            out.push(RawExtractedSpan {
                format: "capnp_flatbuf_wire",
                modality: MorphicModality::PhysicalSensor,
                modality_label: "flatbuffers_table_arena",
                label: format!("flatbuf:{ident}:root_table"),
                summary_text: format!(
                    "FlatBuffers '{ident}' zero-copy root table & vector arena ({} B) in {path}",
                    logical_size - split
                ),
                byte_start: split,
                byte_end: logical_size,
                t_start_ms: 0,
                t_end_ms: 0,
                media_duration_ms: 0,
                spectral: Vec::new(),
                visual: Vec::new(),
                sensor: vec![(logical_size - split) as f32],
                spatial_xyz: None,
                matter_tags: vec!["medium:capnp_flatbuf_wire".to_string()],
            });
        }
        return out;
    }
    Vec::new()
}


// ── 82. MCU Bootloader Firmware: UF2, Intel HEX, & Motorola S-Record (`.uf2`, `.hex`, `.srec`) ──

fn is_uf2_magic(bytes: &[u8]) -> bool {
    bytes.len() >= 512
        && &bytes[0..4] == b"UF2\n"
        && u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) == 0x9E5D_5157
        && u32::from_le_bytes([bytes[508], bytes[509], bytes[510], bytes[511]]) == 0x0AB1_6F30
}

fn is_intel_hex_magic(bytes: &[u8]) -> bool {
    if bytes.len() < 11 || bytes[0] != b':' {
        return false;
    }
    bytes[1..9].iter().all(|b| b.is_ascii_hexdigit())
}

fn is_srec_magic(bytes: &[u8]) -> bool {
    bytes.len() >= 10
        && bytes[0] == b'S'
        && matches!(bytes[1], b'0'..=b'3' | b'7'..=b'9')
        && bytes[2..8].iter().all(|b| b.is_ascii_hexdigit())
}

fn is_uf2_ihex_srec_magic(bytes: &[u8]) -> bool {
    is_uf2_magic(bytes) || is_intel_hex_magic(bytes) || is_srec_magic(bytes)
}

fn extract_intel_hex_srec_uf2_spans(
    bytes: &[u8],
    logical_size: u64,
    path: &str,
    max_spans: usize,
) -> Vec<RawExtractedSpan> {
    if max_spans == 0 || bytes.is_empty() {
        return Vec::new();
    }
    // 82a. Microsoft / RP2040 / STM32 UF2 512-byte flash blocks
    if is_uf2_magic(bytes) {
        let mut out = Vec::new();
        let num_blocks_buf = bytes.len() / 512;
        let family_id = u32::from_le_bytes([bytes[28], bytes[29], bytes[30], bytes[31]]);
        let first_addr = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
        let declared_blocks = u32::from_le_bytes([bytes[24], bytes[25], bytes[26], bytes[27]]);
        let mut total_flash_payload = 0u64;
        for bi in 0..num_blocks_buf {
            let off = bi * 512;
            if &bytes[off..off + 4] != b"UF2\n" {
                break;
            }
            let payload_sz = u32::from_le_bytes([
                bytes[off + 16],
                bytes[off + 17],
                bytes[off + 18],
                bytes[off + 19],
            ]) as u64;
            total_flash_payload += payload_sz.min(476);
        }
        out.push(RawExtractedSpan {
            format: "intel_hex_srec_uf2",
            modality: MorphicModality::PhysicalSensor,
            modality_label: "uf2_firmware_image",
            label: format!("uf2:family_0x{family_id:08x}:addr_0x{first_addr:08x}"),
            summary_text: format!(
                "UF2 MCU flash image (base=0x{first_addr:08x}, family=0x{family_id:08x}, blocks={declared_blocks}, payload={total_flash_payload} B) in {path}"
            ),
            byte_start: 0,
            byte_end: logical_size,
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: Vec::new(),
            sensor: vec![
                first_addr as f32,
                declared_blocks as f32,
                total_flash_payload as f32,
            ],
            spatial_xyz: None,
            matter_tags: vec![
                "medium:intel_hex_srec_uf2".to_string(),
                "firmware:uf2".to_string(),
            ],
        });
        return out;
    }

    // 82b. Intel HEX (`:LLAAAATT...CC`) or Motorola S-Record (`S0..S9`)
    let text = String::from_utf8_lossy(bytes);
    let is_ihex = is_intel_hex_magic(bytes);
    let mut rec_count = 0usize;
    let mut payload_bytes = 0u64;
    let mut base_upper = 0u32;
    let mut min_addr = u32::MAX;
    let mut max_addr = 0u32;

    for line in text.lines() {
        let t = line.trim();
        if is_ihex && t.starts_with(':') && t.len() >= 11 {
            let Ok(ll) = u8::from_str_radix(&t[1..3], 16) else {
                continue;
            };
            let Ok(aaaa) = u16::from_str_radix(&t[3..7], 16) else {
                continue;
            };
            let Ok(rtype) = u8::from_str_radix(&t[7..9], 16) else {
                continue;
            };
            rec_count += 1;
            match rtype {
                0x00 => {
                    let full = (base_upper << 16) | u32::from(aaaa);
                    min_addr = min_addr.min(full);
                    max_addr = max_addr.max(full.saturating_add(u32::from(ll)));
                    payload_bytes += u64::from(ll);
                }
                0x04 if t.len() >= 13 => {
                    if let Ok(hi16) = u16::from_str_radix(&t[9..13], 16) {
                        base_upper = u32::from(hi16);
                    }
                }
                _ => {}
            }
        } else if !is_ihex && t.starts_with('S') && t.len() >= 10 {
            let rtype = t.as_bytes()[1];
            let Ok(byte_cnt) = u8::from_str_radix(&t[2..4], 16) else {
                continue;
            };
            rec_count += 1;
            let addr_bytes = match rtype {
                b'1' => 2u8,
                b'2' => 3u8,
                b'3' => 4u8,
                _ => 0u8,
            };
            if addr_bytes > 0 && byte_cnt > addr_bytes + 1 {
                let data_len = byte_cnt - addr_bytes - 1;
                payload_bytes += u64::from(data_len);
                let hex_end = 4 + (addr_bytes as usize) * 2;
                if hex_end <= t.len()
                    && let Ok(addr) = u32::from_str_radix(&t[4..hex_end], 16)
                {
                    min_addr = min_addr.min(addr);
                    max_addr = max_addr.max(addr.saturating_add(u32::from(data_len)));
                }
            }
        }
    }
    if rec_count == 0 {
        return Vec::new();
    }
    let kind = if is_ihex { "ihex" } else { "srec" };
    let lo_a = if min_addr == u32::MAX { 0 } else { min_addr };
    vec![RawExtractedSpan {
        format: "intel_hex_srec_uf2",
        modality: MorphicModality::PhysicalSensor,
        modality_label: "mcu_firmware_records",
        label: format!("{kind}:0x{lo_a:08x}..0x{max_addr:08x}"),
        summary_text: format!(
            "MCU {kind} firmware stream (records={rec_count}, flash=[0x{lo_a:08x}..0x{max_addr:08x}], payload={payload_bytes} B) in {path}"
        ),
        byte_start: 0,
        byte_end: logical_size,
        t_start_ms: 0,
        t_end_ms: 0,
        media_duration_ms: 0,
        spectral: Vec::new(),
        visual: Vec::new(),
        sensor: vec![rec_count as f32, payload_bytes as f32, lo_a as f32],
        spatial_xyz: None,
        matter_tags: vec![
            "medium:intel_hex_srec_uf2".to_string(),
            format!("firmware:{kind}"),
        ],
    }]
}

// ── 83. RRDtool & Graphite Whisper Ring-Buffer TSDB (`.rrd`, `.wsp`) ──

fn parse_whisper_archives(bytes: &[u8], logical_size: u64) -> Option<(u32, u32, f32, Vec<(u32, u32, u32)>)> {
    if bytes.len() < 28 {
        return None;
    }
    let agg_type = u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    let max_ret = u32::from_be_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    let xff = f32::from_be_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
    let arc_cnt = u32::from_be_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;
    if !(1..=5).contains(&agg_type)
        || max_ret == 0
        || !xff.is_finite()
        || !(0.0..=1.0).contains(&xff)
        || !(1..=64).contains(&arc_cnt)
    {
        return None;
    }
    let hdr_bytes = 16 + arc_cnt * 12;
    if hdr_bytes > bytes.len() {
        return None;
    }
    let mut arcs = Vec::with_capacity(arc_cnt);
    let mut expected_off = hdr_bytes as u64;
    for i in 0..arc_cnt {
        let p = 16 + i * 12;
        let off = u32::from_be_bytes([bytes[p], bytes[p + 1], bytes[p + 2], bytes[p + 3]]);
        let spp = u32::from_be_bytes([bytes[p + 4], bytes[p + 5], bytes[p + 6], bytes[p + 7]]);
        let pts = u32::from_be_bytes([bytes[p + 8], bytes[p + 9], bytes[p + 10], bytes[p + 11]]);
        if u64::from(off) != expected_off || spp == 0 || pts == 0 {
            return None;
        }
        expected_off = expected_off.saturating_add(u64::from(pts) * 12);
        arcs.push((off, spp, pts));
    }
    if expected_off != logical_size {
        return None;
    }
    Some((agg_type, max_ret, xff, arcs))
}

fn is_rrd_or_whisper_magic(bytes: &[u8], logical_size: u64) -> bool {
    (bytes.len() >= 16 && &bytes[0..4] == b"RRD\0")
        || parse_whisper_archives(bytes, logical_size).is_some()
}

fn extract_rrd_whisper_tsdb_spans(
    bytes: &[u8],
    logical_size: u64,
    path: &str,
    max_spans: usize,
) -> Vec<RawExtractedSpan> {
    if max_spans == 0 || bytes.is_empty() {
        return Vec::new();
    }
    // 83a. RRDtool (`RRD\0` + ASCII version `0003`/`0004` + float_cookie `8.642135e130`)
    if bytes.len() >= 16 && &bytes[0..4] == b"RRD\0" {
        let ver = String::from_utf8_lossy(&bytes[4..8])
            .trim_matches('\0')
            .to_string();
        let ds_cnt = if bytes.len() >= 32 {
            u64::from_le_bytes([
                bytes[24], bytes[25], bytes[26], bytes[27], bytes[28], bytes[29], bytes[30],
                bytes[31],
            ])
        } else {
            0
        };
        let rra_cnt = if bytes.len() >= 40 {
            u64::from_le_bytes([
                bytes[32], bytes[33], bytes[34], bytes[35], bytes[36], bytes[37], bytes[38],
                bytes[39],
            ])
        } else {
            0
        };
        let pdp_step = if bytes.len() >= 48 {
            u64::from_le_bytes([
                bytes[40], bytes[41], bytes[42], bytes[43], bytes[44], bytes[45], bytes[46],
                bytes[47],
            ])
        } else {
            0
        };
        let hdr_end = 128u64.min(logical_size);
        let mut out = vec![RawExtractedSpan {
            format: "rrd_whisper_tsdb",
            modality: MorphicModality::PhysicalSensor,
            modality_label: "rrd_static_header",
            label: format!("rrd:v{ver}:ds{ds_cnt}_rra{rra_cnt}"),
            summary_text: format!(
                "RRDtool v{ver} round-robin TSDB header (ds_cnt={ds_cnt}, rra_cnt={rra_cnt}, step={pdp_step}s) in {path}"
            ),
            byte_start: 0,
            byte_end: hdr_end,
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: Vec::new(),
            sensor: vec![ds_cnt as f32, rra_cnt as f32, pdp_step as f32],
            spatial_xyz: None,
            matter_tags: vec![
                "medium:rrd_whisper_tsdb".to_string(),
                "tsdb:rrdtool".to_string(),
            ],
        }];
        if logical_size > hdr_end && out.len() < max_spans {
            out.push(RawExtractedSpan {
                format: "rrd_whisper_tsdb",
                modality: MorphicModality::PhysicalSensor,
                modality_label: "rrd_ring_archives",
                label: "rrd:cdp_rra_ring_buffers".to_string(),
                summary_text: format!(
                    "RRDtool consolidated data point ring-buffer archives ({} B) in {path}",
                    logical_size - hdr_end
                ),
                byte_start: hdr_end,
                byte_end: logical_size,
                t_start_ms: 0,
                t_end_ms: 0,
                media_duration_ms: 0,
                spectral: Vec::new(),
                visual: Vec::new(),
                sensor: vec![(logical_size - hdr_end) as f32],
                spatial_xyz: None,
                matter_tags: vec!["medium:rrd_whisper_tsdb".to_string()],
            });
        }
        return out;
    }

    // 83b. Graphite Whisper (`.wsp`) fixed-retention ring-buffer archives
    if let Some((agg_type, max_ret, xff, arcs)) = parse_whisper_archives(bytes, logical_size) {
        let hdr_end = (16 + arcs.len() * 12) as u64;
        let mut out = vec![RawExtractedSpan {
            format: "rrd_whisper_tsdb",
            modality: MorphicModality::PhysicalSensor,
            modality_label: "whisper_metadata_header",
            label: format!("whisper:agg{agg_type}:{}archives", arcs.len()),
            summary_text: format!(
                "Graphite Whisper TSDB header (agg={agg_type}, max_retention={max_ret}s, xff={xff:.2}, archives={}) in {path}",
                arcs.len()
            ),
            byte_start: 0,
            byte_end: hdr_end,
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: Vec::new(),
            sensor: vec![agg_type as f32, max_ret as f32, arcs.len() as f32],
            spatial_xyz: None,
            matter_tags: vec![
                "medium:rrd_whisper_tsdb".to_string(),
                "tsdb:whisper".to_string(),
            ],
        }];
        for (idx, (off, spp, pts)) in arcs.into_iter().enumerate() {
            if out.len() >= max_spans {
                break;
            }
            let start = u64::from(off);
            let end = (start + u64::from(pts) * 12).min(logical_size);
            out.push(RawExtractedSpan {
                format: "rrd_whisper_tsdb",
                modality: MorphicModality::PhysicalSensor,
                modality_label: "whisper_retention_archive",
                label: format!("whisper:archive_{idx}:{spp}s_x_{pts}"),
                summary_text: format!(
                    "Whisper retention archive #{idx} ({spp}s/pt × {pts} pts, {} B) in {path}",
                    end - start
                ),
                byte_start: start,
                byte_end: end,
                t_start_ms: 0,
                t_end_ms: u64::from(spp).saturating_mul(u64::from(pts)).saturating_mul(1000),
                media_duration_ms: u64::from(max_ret).saturating_mul(1000),
                spectral: Vec::new(),
                visual: Vec::new(),
                sensor: vec![spp as f32, pts as f32],
                spatial_xyz: None,
                matter_tags: vec!["medium:rrd_whisper_tsdb".to_string()],
            });
        }
        return out;
    }
    Vec::new()
}

// ── 84. Protocol Buffers FileDescriptorSet & Wire Messages (`.pb`, `.desc`, `.fds`) ──

fn is_protobuf_fds_magic(bytes: &[u8]) -> bool {
    if bytes.len() < 12 || bytes[0] != 0x0A {
        return false;
    }
    let mut pos = 1usize;
    let Some(msg_len) = read_pb_varint(bytes, &mut pos) else {
        return false;
    };
    let mlen = msg_len as usize;
    if mlen < 6 || pos.saturating_add(mlen) > bytes.len() {
        return false;
    }
    let inner = &bytes[pos..pos + mlen];
    if inner.first().copied() != Some(0x0A) {
        return false;
    }
    let mut ipos = 1usize;
    let Some(slen) = read_pb_varint(inner, &mut ipos) else {
        return false;
    };
    let sl = slen as usize;
    if sl == 0 || ipos.saturating_add(sl) > inner.len() {
        return false;
    }
    std::str::from_utf8(&inner[ipos..ipos + sl])
        .map(|s| s.ends_with(".proto"))
        .unwrap_or(false)
}

fn extract_protobuf_fds_wire_spans(
    bytes: &[u8],
    logical_size: u64,
    path: &str,
    max_spans: usize,
) -> Vec<RawExtractedSpan> {
    if max_spans == 0 || bytes.is_empty() {
        return Vec::new();
    }
    let mut pos = 0usize;
    let mut out = Vec::new();
    while pos < bytes.len() && out.len() < max_spans {
        let field_start = pos;
        let Some(tag) = read_pb_varint(bytes, &mut pos) else {
            break;
        };
        let field_num = tag >> 3;
        let wire_type = tag & 0x07;
        if field_num == 0 {
            break;
        }
        match wire_type {
            0 => {
                if read_pb_varint(bytes, &mut pos).is_none() {
                    break;
                }
            }
            1 => {
                if pos.saturating_add(8) > bytes.len() {
                    break;
                }
                pos += 8;
            }
            2 => {
                let Some(len_u64) = read_pb_varint(bytes, &mut pos) else {
                    break;
                };
                let len = len_u64 as usize;
                if pos.saturating_add(len) > bytes.len() {
                    break;
                }
                let slice = &bytes[pos..pos + len];
                let mut proto_name = format!("field_{field_num}_len_{len}");
                if field_num == 1 && slice.first().copied() == Some(0x0A) {
                    let mut ip = 1usize;
                    if let Some(nl) = read_pb_varint(slice, &mut ip) {
                        let nlen = nl as usize;
                        if nlen > 0
                            && ip.saturating_add(nlen) <= slice.len()
                            && let Ok(s) = std::str::from_utf8(&slice[ip..ip + nlen])
                            && s.bytes().all(|c| (0x20..=0x7E).contains(&c))
                        {
                            proto_name = s.to_string();
                        }
                    }
                }
                let b_start = field_start as u64;
                let b_end = (pos + len) as u64;
                out.push(RawExtractedSpan {
                    format: "protobuf_fds_wire",
                    modality: MorphicModality::Written,
                    modality_label: "protobuf_descriptor_or_message",
                    label: format!("protobuf:{proto_name}"),
                    summary_text: format!(
                        "Protobuf wire message field #{field_num} '{proto_name}' ({len} B payload) in {path}"
                    ),
                    byte_start: b_start,
                    byte_end: b_end,
                    t_start_ms: 0,
                    t_end_ms: 0,
                    media_duration_ms: 0,
                    spectral: Vec::new(),
                    visual: Vec::new(),
                    sensor: vec![field_num as f32, len as f32],
                    spatial_xyz: None,
                    matter_tags: vec![
                        "medium:protobuf_fds_wire".to_string(),
                        "wire:protobuf".to_string(),
                    ],
                });
                pos += len;
            }
            5 => {
                if pos.saturating_add(4) > bytes.len() {
                    break;
                }
                pos += 4;
            }
            _ => break,
        }
    }
    if out.is_empty() {
        out.push(RawExtractedSpan {
            format: "protobuf_fds_wire",
            modality: MorphicModality::Written,
            modality_label: "protobuf_wire_blob",
            label: "protobuf:wire_envelope".to_string(),
            summary_text: format!("Protobuf binary wire payload ({logical_size} B) in {path}"),
            byte_start: 0,
            byte_end: logical_size,
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: Vec::new(),
            sensor: vec![logical_size as f32],
            spatial_xyz: None,
            matter_tags: vec!["medium:protobuf_fds_wire".to_string()],
        });
    }
    out
}

// ── 85. PyTorch ZIP Tensor Checkpoints & NumPy `.npz` Bundles (`.pt`, `.pth`, `.ckpt`, `.npz`) ──

fn is_torch_or_npz_zip_magic(bytes: &[u8]) -> bool {
    if bytes.len() < 34 || &bytes[0..4] != b"PK\x03\x04" {
        return false;
    }
    let fn_len = u16::from_le_bytes([bytes[26], bytes[27]]) as usize;
    if 30 + fn_len > bytes.len() {
        return false;
    }
    let first_name = String::from_utf8_lossy(&bytes[30..30 + fn_len]);
    first_name.ends_with(".npy")
        || first_name.ends_with("/data.pkl")
        || first_name.ends_with("/version")
        || first_name.contains("/data/")
}

fn extract_torch_npy_npz_ckpt_spans(
    bytes: &[u8],
    logical_size: u64,
    path: &str,
    max_spans: usize,
) -> Vec<RawExtractedSpan> {
    if max_spans == 0 || bytes.len() < 4 {
        return Vec::new();
    }
    let mut pos = 0usize;
    let mut out = Vec::new();
    while pos + 30 <= bytes.len() && out.len() < max_spans {
        if &bytes[pos..pos + 4] != b"PK\x03\x04" {
            break;
        }
        let comp_method = u16::from_le_bytes([bytes[pos + 8], bytes[pos + 9]]);
        let comp_size = u32::from_le_bytes([
            bytes[pos + 18],
            bytes[pos + 19],
            bytes[pos + 20],
            bytes[pos + 21],
        ]) as usize;
        let uncomp_size = u32::from_le_bytes([
            bytes[pos + 22],
            bytes[pos + 23],
            bytes[pos + 24],
            bytes[pos + 25],
        ]) as u64;
        let fn_len = u16::from_le_bytes([bytes[pos + 26], bytes[pos + 27]]) as usize;
        let ex_len = u16::from_le_bytes([bytes[pos + 28], bytes[pos + 29]]) as usize;
        let data_start = pos.saturating_add(30).saturating_add(fn_len).saturating_add(ex_len);
        if data_start > bytes.len() {
            break;
        }
        let entry_name = String::from_utf8_lossy(&bytes[pos + 30..pos + 30 + fn_len]).to_string();
        let data_end = data_start.saturating_add(comp_size).min(bytes.len());
        let is_tensor_entry = entry_name.ends_with(".npy")
            || entry_name.contains("/data/")
            || entry_name.ends_with("/data.pkl");
        if is_tensor_entry && data_end > data_start {
            let kind = if entry_name.ends_with(".npy") {
                "npz_ndarray"
            } else if entry_name.ends_with("/data.pkl") {
                "torch_graph_manifest"
            } else {
                "torch_raw_tensor_storage"
            };
            out.push(RawExtractedSpan {
                format: "torch_npy_npz_ckpt",
                modality: MorphicModality::PhysicalSensor,
                modality_label: kind,
                label: format!("{kind}:{entry_name}"),
                summary_text: format!(
                    "Zero-pickle ML tensor archive entry '{entry_name}' (method={comp_method}, raw={uncomp_size} B) in {path}"
                ),
                byte_start: data_start as u64,
                byte_end: data_end as u64,
                t_start_ms: 0,
                t_end_ms: 0,
                media_duration_ms: 0,
                spectral: Vec::new(),
                visual: Vec::new(),
                sensor: vec![uncomp_size as f32, comp_method as f32],
                spatial_xyz: None,
                matter_tags: vec![
                    "medium:torch_npy_npz_ckpt".to_string(),
                    format!("ml_entry:{kind}"),
                ],
            });
        }
        if comp_size == 0 && ex_len == 0 && fn_len == 0 {
            break;
        }
        pos = data_start.saturating_add(comp_size);
    }
    if out.is_empty() {
        out.push(RawExtractedSpan {
            format: "torch_npy_npz_ckpt",
            modality: MorphicModality::PhysicalSensor,
            modality_label: "torch_checkpoint_envelope",
            label: "torch_ckpt:header".to_string(),
            summary_text: format!("PyTorch/NPZ checkpoint container ({logical_size} B) in {path}"),
            byte_start: 0,
            byte_end: logical_size,
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: Vec::new(),
            sensor: vec![logical_size as f32],
            spatial_xyz: None,
            matter_tags: vec!["medium:torch_npy_npz_ckpt".to_string()],
        });
    }
    out
}

// ── 86. OpenVDB Sparse Voxel Grids & Blender `BPHYSICS` Simulation Caches (`.vdb`, `.bphys`) ──

fn is_openvdb_or_bphys_magic(bytes: &[u8]) -> bool {
    (bytes.len() >= 8 && bytes[0..8] == [0x20, b'B', b'D', b'V', 0, 0, 0, 0])
        || bytes.starts_with(b"BPHYSICS")
}

fn extract_blender_bphys_openvdb_spans(
    bytes: &[u8],
    logical_size: u64,
    path: &str,
    max_spans: usize,
) -> Vec<RawExtractedSpan> {
    if max_spans == 0 || bytes.len() < 8 {
        return Vec::new();
    }
    // 86a. OpenVDB (`\x20BDV\0\0\0\0` + u32_le file_version + u32_le major + u32_le minor + u8 grid_offsets + 36B UUID)
    if bytes[0..8] == [0x20, b'B', b'D', b'V', 0, 0, 0, 0] {
        let fver = if bytes.len() >= 12 {
            u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]])
        } else {
            0
        };
        let lib_maj = if bytes.len() >= 16 {
            u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]])
        } else {
            0
        };
        let lib_min = if bytes.len() >= 20 {
            u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]])
        } else {
            0
        };
        let uuid = if bytes.len() >= 57 {
            String::from_utf8_lossy(&bytes[21..57]).trim().to_string()
        } else {
            "none".to_string()
        };
        let hdr_end = 57u64.min(logical_size);
        let mut out = vec![RawExtractedSpan {
            format: "blender_bphys_openvdb",
            modality: MorphicModality::PhysicalSensor,
            modality_label: "openvdb_volume_header",
            label: format!("openvdb:v{fver}:lib{lib_maj}.{lib_min}"),
            summary_text: format!(
                "OpenVDB sparse voxel volume header (file_v={fver}, lib={lib_maj}.{lib_min}, uuid={uuid}) in {path}"
            ),
            byte_start: 0,
            byte_end: hdr_end,
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: Vec::new(),
            sensor: vec![fver as f32, lib_maj as f32, lib_min as f32],
            spatial_xyz: Some([0.0, 0.0, 0.0]),
            matter_tags: vec![
                "medium:blender_bphys_openvdb".to_string(),
                "vfx:openvdb".to_string(),
            ],
        }];
        if logical_size > hdr_end && out.len() < max_spans {
            out.push(RawExtractedSpan {
                format: "blender_bphys_openvdb",
                modality: MorphicModality::PhysicalSensor,
                modality_label: "openvdb_sparse_tree_voxels",
                label: "openvdb:grid_descriptors_and_trees".to_string(),
                summary_text: format!(
                    "OpenVDB sparse B+tree voxel grids ({} B) in {path}",
                    logical_size - hdr_end
                ),
                byte_start: hdr_end,
                byte_end: logical_size,
                t_start_ms: 0,
                t_end_ms: 0,
                media_duration_ms: 0,
                spectral: Vec::new(),
                visual: Vec::new(),
                sensor: vec![(logical_size - hdr_end) as f32],
                spatial_xyz: Some([0.0, 0.0, 0.0]),
                matter_tags: vec!["medium:blender_bphys_openvdb".to_string()],
            });
        }
        return out;
    }

    // 86b. Blender `BPHYSICS` (`BPHYSICS` + u32_le flavor + u32_le count + u32_le data_types)
    if bytes.starts_with(b"BPHYSICS") {
        let flavor = if bytes.len() >= 12 {
            u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]])
        } else {
            0
        };
        let pt_cnt = if bytes.len() >= 16 {
            u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]])
        } else {
            0
        };
        let dtype_mask = if bytes.len() >= 20 {
            u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]])
        } else {
            0
        };
        let hdr_end = 20u64.min(logical_size);
        let mut out = vec![RawExtractedSpan {
            format: "blender_bphys_openvdb",
            modality: MorphicModality::PhysicalSensor,
            modality_label: "bphysics_sim_header",
            label: format!("bphysics:flavor{flavor}:pts{pt_cnt}"),
            summary_text: format!(
                "Blender BPHYSICS simulation cache header (flavor={flavor}, points={pt_cnt}, mask=0x{dtype_mask:x}) in {path}"
            ),
            byte_start: 0,
            byte_end: hdr_end,
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: Vec::new(),
            sensor: vec![flavor as f32, pt_cnt as f32, dtype_mask as f32],
            spatial_xyz: Some([0.0, 0.0, 0.0]),
            matter_tags: vec![
                "medium:blender_bphys_openvdb".to_string(),
                "vfx:bphysics".to_string(),
            ],
        }];
        if logical_size > hdr_end && out.len() < max_spans {
            out.push(RawExtractedSpan {
                format: "blender_bphys_openvdb",
                modality: MorphicModality::PhysicalSensor,
                modality_label: "bphysics_state_frames",
                label: "bphysics:particle_state_stream".to_string(),
                summary_text: format!(
                    "Blender BPHYSICS particle/cloth/smoke state buffer ({} B) in {path}",
                    logical_size - hdr_end
                ),
                byte_start: hdr_end,
                byte_end: logical_size,
                t_start_ms: 0,
                t_end_ms: 0,
                media_duration_ms: 0,
                spectral: Vec::new(),
                visual: Vec::new(),
                sensor: vec![(logical_size - hdr_end) as f32],
                spatial_xyz: Some([0.0, 0.0, 0.0]),
                matter_tags: vec!["medium:blender_bphys_openvdb".to_string()],
            });
        }
        return out;
    }
    Vec::new()
}

// ── 87. Cinema & Camera CFA Sensor RAW (`DNG`, `CR3`, `ARW`, `NEF`) ──

fn is_cr3_or_dng_magic(bytes: &[u8]) -> bool {
    if bytes.len() >= 12 && &bytes[4..12] == b"ftypcrx " {
        return true;
    }
    // Check TIFF IFD0 explicitly for Adobe `DNGVersion` tag `0xC612` (`50706`) so standard `.tif` stays `tiff_geotiff`!
    if bytes.len() >= 20 && (&bytes[0..4] == b"II*\0" || &bytes[0..4] == b"MM\0*") {
        let le = &bytes[0..2] == b"II";
        let r16 = |o: usize| -> u16 {
            if le {
                u16::from_le_bytes([bytes[o], bytes[o + 1]])
            } else {
                u16::from_be_bytes([bytes[o], bytes[o + 1]])
            }
        };
        let r32 = |o: usize| -> u32 {
            if le {
                u32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]])
            } else {
                u32::from_be_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]])
            }
        };
        let ifd0 = r32(4) as usize;
        if ifd0 + 2 <= bytes.len() {
            let n_entries = (r16(ifd0) as usize).min(128);
            for i in 0..n_entries {
                let eo = ifd0 + 2 + i * 12;
                if eo + 12 > bytes.len() {
                    break;
                }
                if r16(eo) == 0xC612 {
                    return true;
                }
            }
        }
    }
    false
}

fn extract_camera_raw_dng_cr3_spans(
    bytes: &[u8],
    logical_size: u64,
    path: &str,
    max_spans: usize,
) -> Vec<RawExtractedSpan> {
    if max_spans == 0 || bytes.len() < 8 {
        return Vec::new();
    }
    // 87a. Canon CR3 (`....ftypcrx ` ISOBMFF boxes)
    if bytes.len() >= 12 && &bytes[4..12] == b"ftypcrx " {
        let mut pos = 0usize;
        let mut out = Vec::new();
        while pos + 8 <= bytes.len() && out.len() < max_spans {
            let bsize = u32::from_be_bytes([
                bytes[pos],
                bytes[pos + 1],
                bytes[pos + 2],
                bytes[pos + 3],
            ]) as usize;
            let btype = String::from_utf8_lossy(&bytes[pos + 4..pos + 8]).to_string();
            let actual_len = if bsize == 0 {
                bytes.len() - pos
            } else if bsize == 1 && pos + 16 <= bytes.len() {
                u64::from_be_bytes([
                    bytes[pos + 8],
                    bytes[pos + 9],
                    bytes[pos + 10],
                    bytes[pos + 11],
                    bytes[pos + 12],
                    bytes[pos + 13],
                    bytes[pos + 14],
                    bytes[pos + 15],
                ]) as usize
            } else {
                bsize
            };
            if actual_len < 8 {
                break;
            }
            let end = pos.saturating_add(actual_len).min(bytes.len());
            out.push(RawExtractedSpan {
                format: "camera_raw_dng_cr3",
                modality: MorphicModality::Image,
                modality_label: "cr3_raw_box",
                label: format!("cr3:{btype}"),
                summary_text: format!(
                    "Canon CR3 cinema/camera RAW box '{btype}' ({} B) in {path}",
                    end - pos
                ),
                byte_start: pos as u64,
                byte_end: end as u64,
                t_start_ms: 0,
                t_end_ms: 0,
                media_duration_ms: 0,
                spectral: Vec::new(),
                visual: vec![(end - pos) as f32],
                sensor: Vec::new(),
                spatial_xyz: None,
                matter_tags: vec![
                    "medium:camera_raw_dng_cr3".to_string(),
                    "camera:cr3".to_string(),
                ],
            });
            pos = end;
        }
        return out;
    }

    // 87b. Adobe DNG / Sony ARW / Nikon NEF TIFF CFA RAW
    let le = bytes.starts_with(b"II");
    let mut dng_ver = [0u8; 4];
    let mut strip_off = 0u32;
    let mut strip_len = 0u32;
    if bytes.len() >= 16 && (&bytes[0..4] == b"II*\0" || &bytes[0..4] == b"MM\0*") {
        let r16 = |o: usize| -> u16 {
            if le {
                u16::from_le_bytes([bytes[o], bytes[o + 1]])
            } else {
                u16::from_be_bytes([bytes[o], bytes[o + 1]])
            }
        };
        let r32 = |o: usize| -> u32 {
            if le {
                u32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]])
            } else {
                u32::from_be_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]])
            }
        };
        let ifd0 = r32(4) as usize;
        if ifd0 + 2 <= bytes.len() {
            let cnt = (r16(ifd0) as usize).min(128);
            for i in 0..cnt {
                let eo = ifd0 + 2 + i * 12;
                if eo + 12 > bytes.len() {
                    break;
                }
                match r16(eo) {
                    0xC612 => dng_ver.copy_from_slice(&bytes[eo + 8..eo + 12]),
                    0x0111 => strip_off = r32(eo + 8),
                    0x0117 => strip_len = r32(eo + 8),
                    _ => {}
                }
            }
        }
    }
    let hdr_end = if strip_off > 0 && u64::from(strip_off) < logical_size {
        u64::from(strip_off)
    } else {
        logical_size
    };
    let mut out = vec![RawExtractedSpan {
        format: "camera_raw_dng_cr3",
        modality: MorphicModality::Image,
        modality_label: "dng_cfa_ifd_header",
        label: format!("dng:v{}.{}.{}.{}", dng_ver[0], dng_ver[1], dng_ver[2], dng_ver[3]),
        summary_text: format!(
            "Camera CFA RAW / Adobe DNG IFD0 metadata (dng_version={}.{}.{}.{}, endian={}) in {path}",
            dng_ver[0],
            dng_ver[1],
            dng_ver[2],
            dng_ver[3],
            if le { "LE" } else { "BE" }
        ),
        byte_start: 0,
        byte_end: hdr_end,
        t_start_ms: 0,
        t_end_ms: 0,
        media_duration_ms: 0,
        spectral: Vec::new(),
        visual: vec![dng_ver[0] as f32, dng_ver[1] as f32],
        sensor: Vec::new(),
        spatial_xyz: None,
        matter_tags: vec![
            "medium:camera_raw_dng_cr3".to_string(),
            "camera:dng_cfa".to_string(),
        ],
    }];
    if strip_off > 0 && u64::from(strip_off) < logical_size && out.len() < max_spans {
        let s_start = u64::from(strip_off);
        let s_end = if strip_len > 0 {
            (s_start + u64::from(strip_len)).min(logical_size)
        } else {
            logical_size
        };
        out.push(RawExtractedSpan {
            format: "camera_raw_dng_cr3",
            modality: MorphicModality::Image,
            modality_label: "dng_cfa_bayer_sensor_strip",
            label: "dng:cfa_sensor_samples".to_string(),
            summary_text: format!(
                "Camera CFA Bayer sensor sample strip ({} B) in {path}",
                s_end - s_start
            ),
            byte_start: s_start,
            byte_end: s_end,
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: vec![(s_end - s_start) as f32],
            sensor: Vec::new(),
            spatial_xyz: None,
            matter_tags: vec!["medium:camera_raw_dng_cr3".to_string()],
        });
    }
    out
}

// ── 88. PCB RS-274X Gerber X2 & ASIC Physical-Design LEF/DEF (`.gbr`, `.gtl`, `.def`, `.lef`) ──

fn is_gerber_or_lef_def_magic(bytes: &[u8]) -> bool {
    let head = String::from_utf8_lossy(&bytes[..bytes.len().min(512)]);
    (head.contains("%FSLA") && (head.contains("%MOIN*%") || head.contains("%MOMM*%")))
        || (head.contains("VERSION ")
            && (head.contains("DIEAREA")
                || head.contains("COMPONENTS")
                || head.contains("BUSBITCHARS")))
}

fn extract_eda_gerber_odb_lef_spans(
    bytes: &[u8],
    logical_size: u64,
    path: &str,
    max_spans: usize,
) -> Vec<RawExtractedSpan> {
    if max_spans == 0 || bytes.is_empty() {
        return Vec::new();
    }
    let text = String::from_utf8_lossy(bytes);
    let is_gerber = text.contains("%FSLA") || path.to_ascii_lowercase().ends_with(".gbr") || path.to_ascii_lowercase().ends_with(".gtl");
    if is_gerber {
        let mut ap_cnt = 0usize;
        let mut draw_cnt = 0usize;
        for line in text.lines() {
            let t = line.trim();
            if t.starts_with("%ADD") {
                ap_cnt += 1;
            } else if t.ends_with("D01*") || t.ends_with("D02*") || t.ends_with("D03*") {
                draw_cnt += 1;
            }
        }
        return vec![RawExtractedSpan {
            format: "eda_gerber_odb_lef",
            modality: MorphicModality::Written,
            modality_label: "gerber_rs274x_layer",
            label: format!("gerber:apertures{ap_cnt}_draws{draw_cnt}"),
            summary_text: format!(
                "RS-274X / Gerber X2 PCB manufacturing artwork (apertures={ap_cnt}, draws={draw_cnt}, {logical_size} B) in {path}"
            ),
            byte_start: 0,
            byte_end: logical_size,
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: vec![ap_cnt as f32, draw_cnt as f32],
            sensor: Vec::new(),
            spatial_xyz: Some([0.0, 0.0, 0.0]),
            matter_tags: vec![
                "medium:eda_gerber_odb_lef".to_string(),
                "eda:gerber_x2".to_string(),
            ],
        }];
    }

    let mut macro_or_comp_cnt = 0usize;
    let mut net_cnt = 0usize;
    for line in text.lines() {
        let t = line.trim();
        if t.starts_with("MACRO ") || t.starts_with("- ") {
            macro_or_comp_cnt += 1;
        }
        if t.starts_with("NETS ") {
            if let Some(num_tok) = t.split_whitespace().nth(1)
                && let Ok(n) = num_tok.parse::<usize>()
            {
                net_cnt = n;
            }
        }
    }
    vec![RawExtractedSpan {
        format: "eda_gerber_odb_lef",
        modality: MorphicModality::Written,
        modality_label: "asic_lef_def_floorplan",
        label: format!("lef_def:cells{macro_or_comp_cnt}_nets{net_cnt}"),
        summary_text: format!(
            "ASIC physical-design LEF/DEF floorplan (cells_or_macros={macro_or_comp_cnt}, nets={net_cnt}, {logical_size} B) in {path}"
        ),
        byte_start: 0,
        byte_end: logical_size,
        t_start_ms: 0,
        t_end_ms: 0,
        media_duration_ms: 0,
        spectral: Vec::new(),
        visual: vec![macro_or_comp_cnt as f32, net_cnt as f32],
        sensor: Vec::new(),
        spatial_xyz: Some([0.0, 0.0, 0.0]),
        matter_tags: vec![
            "medium:eda_gerber_odb_lef".to_string(),
            "eda:lef_def".to_string(),
        ],
    }]
}

// ── 89. Linux Kernel eBPF BTF (`BPF Type Format`) Type Graphs (`.btf`, `.bpf`) ──

fn is_linux_btf_magic(bytes: &[u8]) -> bool {
    if bytes.len() < 24 {
        return false;
    }
    let magic_le = u16::from_le_bytes([bytes[0], bytes[1]]);
    let ver = bytes[2];
    let hdr_len = if magic_le == 0xEB9F {
        u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]])
    } else if magic_le == 0x9FEB {
        u32::from_be_bytes([bytes[4], bytes[5], bytes[6], bytes[7]])
    } else {
        0
    };
    ver == 1 && hdr_len >= 24
}

fn extract_linux_ebpf_btf_spans(
    bytes: &[u8],
    logical_size: u64,
    path: &str,
    max_spans: usize,
) -> Vec<RawExtractedSpan> {
    if max_spans == 0 || bytes.len() < 24 {
        return Vec::new();
    }
    let le = u16::from_le_bytes([bytes[0], bytes[1]]) == 0xEB9F;
    let r32 = |o: usize| -> u32 {
        if le {
            u32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]])
        } else {
            u32::from_be_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]])
        }
    };
    let hdr_len = u64::from(r32(4)).min(logical_size);
    let type_off = u64::from(r32(8));
    let type_len = u64::from(r32(12));
    let str_off = u64::from(r32(16));
    let str_len = u64::from(r32(20));

    let mut out = Vec::new();
    let t_start = (hdr_len + type_off).min(logical_size);
    let t_end = (t_start + type_len).min(logical_size);
    if t_end > t_start {
        out.push(RawExtractedSpan {
            format: "linux_ebpf_btf",
            modality: MorphicModality::Written,
            modality_label: "btf_type_graph",
            label: "btf:types_section".to_string(),
            summary_text: format!(
                "Linux eBPF BTF kernel/CO-RE type graph section ({} B) in {path}",
                t_end - t_start
            ),
            byte_start: t_start,
            byte_end: t_end,
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: Vec::new(),
            sensor: vec![(t_end - t_start) as f32],
            spatial_xyz: None,
            matter_tags: vec![
                "medium:linux_ebpf_btf".to_string(),
                "kernel:ebpf_btf".to_string(),
            ],
        });
    }
    let s_start = (hdr_len + str_off).min(logical_size);
    let s_end = (s_start + str_len).min(logical_size);
    if s_end > s_start && out.len() < max_spans {
        out.push(RawExtractedSpan {
            format: "linux_ebpf_btf",
            modality: MorphicModality::Written,
            modality_label: "btf_string_table",
            label: "btf:strings_section".to_string(),
            summary_text: format!(
                "Linux eBPF BTF symbol/field string table ({} B) in {path}",
                s_end - s_start
            ),
            byte_start: s_start,
            byte_end: s_end,
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: Vec::new(),
            sensor: vec![(s_end - s_start) as f32],
            spatial_xyz: None,
            matter_tags: vec!["medium:linux_ebpf_btf".to_string()],
        });
    }
    if out.is_empty() {
        out.push(RawExtractedSpan {
            format: "linux_ebpf_btf",
            modality: MorphicModality::Written,
            modality_label: "btf_header",
            label: "btf:header".to_string(),
            summary_text: format!("Linux eBPF BTF object ({logical_size} B) in {path}"),
            byte_start: 0,
            byte_end: logical_size,
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: Vec::new(),
            sensor: vec![logical_size as f32],
            spatial_xyz: None,
            matter_tags: vec!["medium:linux_ebpf_btf".to_string()],
        });
    }
    out
}

// ── 90. Redis / Valkey `RDB` Snapshots & `AOF` RESP Command Streams (`.rdb`, `.aof`) ──

fn is_redis_rdb_or_aof_magic(bytes: &[u8]) -> bool {
    (bytes.len() >= 9
        && &bytes[0..5] == b"REDIS"
        && bytes[5..9].iter().all(|b| b.is_ascii_digit()))
        || (bytes.len() >= 14 && bytes[0] == b'*' && bytes[..bytes.len().min(64)].windows(4).any(|w| w == b"\r\n$"))
}

fn extract_redis_rdb_aof_spans(
    bytes: &[u8],
    logical_size: u64,
    path: &str,
    max_spans: usize,
) -> Vec<RawExtractedSpan> {
    if max_spans == 0 || bytes.is_empty() {
        return Vec::new();
    }
    // 90a. Redis / Valkey RDB (`REDIS0009`..`REDIS0012`)
    if bytes.len() >= 9 && &bytes[0..5] == b"REDIS" {
        let rdb_ver = String::from_utf8_lossy(&bytes[5..9]).to_string();
        let footer_start = logical_size.saturating_sub(9).max(9);
        let mut out = vec![RawExtractedSpan {
            format: "redis_rdb_aof",
            modality: MorphicModality::Written,
            modality_label: "redis_rdb_header_and_keyspace",
            label: format!("redis_rdb:v{rdb_ver}:keyspace"),
            summary_text: format!(
                "Redis/Valkey RDB v{rdb_ver} snapshot header & keyspace ({footer_start} B) in {path}"
            ),
            byte_start: 0,
            byte_end: footer_start,
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: Vec::new(),
            sensor: vec![footer_start as f32],
            spatial_xyz: None,
            matter_tags: vec![
                "medium:redis_rdb_aof".to_string(),
                "kv:redis_rdb".to_string(),
            ],
        }];
        if logical_size > footer_start && out.len() < max_spans {
            out.push(RawExtractedSpan {
                format: "redis_rdb_aof",
                modality: MorphicModality::Written,
                modality_label: "redis_rdb_crc64_eof",
                label: "redis_rdb:eof_crc64".to_string(),
                summary_text: format!(
                    "Redis/Valkey RDB 0xFF EOF marker + 64-bit Jones CRC-64 checksum ({} B) in {path}",
                    logical_size - footer_start
                ),
                byte_start: footer_start,
                byte_end: logical_size,
                t_start_ms: 0,
                t_end_ms: 0,
                media_duration_ms: 0,
                spectral: Vec::new(),
                visual: Vec::new(),
                sensor: vec![(logical_size - footer_start) as f32],
                spatial_xyz: None,
                matter_tags: vec!["medium:redis_rdb_aof".to_string()],
            });
        }
        return out;
    }

    // 90b. Redis RESP Append-Only File (`.aof`)
    let cmd_cnt = bytes.iter().filter(|&&b| b == b'*').count();
    vec![RawExtractedSpan {
        format: "redis_rdb_aof",
        modality: MorphicModality::Written,
        modality_label: "redis_aof_resp_stream",
        label: format!("redis_aof:approx_{cmd_cnt}_frames"),
        summary_text: format!(
            "Redis/Valkey RESP Append-Only File command log (approx_arrays={cmd_cnt}, {logical_size} B) in {path}"
        ),
        byte_start: 0,
        byte_end: logical_size,
        t_start_ms: 0,
        t_end_ms: 0,
        media_duration_ms: 0,
        spectral: Vec::new(),
        visual: Vec::new(),
        sensor: vec![cmd_cnt as f32, logical_size as f32],
        spatial_xyz: None,
        matter_tags: vec![
            "medium:redis_rdb_aof".to_string(),
            "kv:redis_aof".to_string(),
        ],
    }]
}

// ── 91. WMO GRIB Edition 2 Numerical Weather & Climate Forecast Cubes (`.grib2`, `.grb2`) ──

fn is_grib2_magic(bytes: &[u8]) -> bool {
    bytes.len() >= 16 && &bytes[0..4] == b"GRIB" && bytes[7] == 2
}

fn extract_fits_healpix_grib2_spans(
    bytes: &[u8],
    logical_size: u64,
    path: &str,
    max_spans: usize,
) -> Vec<RawExtractedSpan> {
    if max_spans == 0 || bytes.len() < 16 {
        return Vec::new();
    }
    let mut pos = 0usize;
    let mut msg_idx = 0usize;
    let mut out = Vec::new();
    while pos + 16 <= bytes.len() && out.len() < max_spans {
        if &bytes[pos..pos + 4] != b"GRIB" {
            break;
        }
        let discipline = bytes[pos + 6];
        let edition = bytes[pos + 7];
        let msg_len = u64::from_be_bytes([
            bytes[pos + 8],
            bytes[pos + 9],
            bytes[pos + 10],
            bytes[pos + 11],
            bytes[pos + 12],
            bytes[pos + 13],
            bytes[pos + 14],
            bytes[pos + 15],
        ]);
        if msg_len < 16 {
            break;
        }
        let b_start = pos as u64;
        let b_end = b_start.saturating_add(msg_len).min(logical_size);
        out.push(RawExtractedSpan {
            format: "fits_healpix_grib2",
            modality: MorphicModality::PhysicalSensor,
            modality_label: "grib2_meteorological_field",
            label: format!("grib2:msg{msg_idx}:ed{edition}_disc{discipline}"),
            summary_text: format!(
                "WMO GRIB{edition} meteorological forecast cube message #{msg_idx} (discipline={discipline}, {} B) in {path}",
                b_end - b_start
            ),
            byte_start: b_start,
            byte_end: b_end,
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: Vec::new(),
            sensor: vec![edition as f32, discipline as f32, (b_end - b_start) as f32],
            spatial_xyz: Some([0.0, 0.0, 0.0]),
            matter_tags: vec![
                "medium:fits_healpix_grib2".to_string(),
                "climate:grib2".to_string(),
            ],
        });
        msg_idx += 1;
        let next_pos = pos.saturating_add(msg_len as usize);
        if next_pos <= pos {
            break;
        }
        pos = next_pos;
    }
    out
}

// ── 92. Quantum Circuits Qiskit `.qpy` & Stabilizer `.stim` (`.qpy`, `.stim`) ──

fn is_quantum_qpy_or_stim_magic(bytes: &[u8]) -> bool {
    if bytes.starts_with(b"QISKIT") && bytes.len() >= 8 {
        return true;
    }
    let head = String::from_utf8_lossy(&bytes[..bytes.len().min(256)]);
    head.starts_with("# STIM")
        || head.contains("\nDETECTOR")
        || head.contains("\nOBSERVABLE_INCLUDE")
}

fn extract_openqasm_qpy_quantum_spans(
    bytes: &[u8],
    logical_size: u64,
    path: &str,
    max_spans: usize,
) -> Vec<RawExtractedSpan> {
    if max_spans == 0 || bytes.is_empty() {
        return Vec::new();
    }
    if bytes.starts_with(b"QISKIT") && bytes.len() >= 8 {
        let qpy_ver = bytes[6];
        let (hdr_end, num_programs) = if qpy_ver >= 10 && bytes.len() >= 19 {
            let np = u32::from_be_bytes([bytes[15], bytes[16], bytes[17], bytes[18]]);
            (19u64.min(logical_size), np)
        } else if bytes.len() >= 11 {
            let np = u32::from_be_bytes([bytes[7], bytes[8], bytes[9], bytes[10]]);
            (11u64.min(logical_size), np)
        } else {
            (bytes.len().min(8) as u64, 1)
        };
        let mut out = vec![RawExtractedSpan {
            format: "openqasm_qpy_quantum",
            modality: MorphicModality::PhysicalSensor,
            modality_label: "qiskit_qpy_header",
            label: format!("qpy:v{qpy_ver}:programs_{num_programs}"),
            summary_text: format!(
                "Qiskit QPY v{qpy_ver} binary quantum circuit header (programs={num_programs}, {hdr_end} B) in {path}"
            ),
            byte_start: 0,
            byte_end: hdr_end,
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: Vec::new(),
            sensor: vec![qpy_ver as f32, num_programs as f32],
            spatial_xyz: None,
            matter_tags: vec![
                "medium:openqasm_qpy_quantum".to_string(),
                "quantum:qpy".to_string(),
            ],
        }];
        if logical_size > hdr_end && out.len() < max_spans {
            out.push(RawExtractedSpan {
                format: "openqasm_qpy_quantum",
                modality: MorphicModality::PhysicalSensor,
                modality_label: "qiskit_qpy_circuits",
                label: "qpy:circuit_payload".to_string(),
                summary_text: format!(
                    "Qiskit QPY quantum gate/instruction payload ({} B) in {path}",
                    logical_size - hdr_end
                ),
                byte_start: hdr_end,
                byte_end: logical_size,
                t_start_ms: 0,
                t_end_ms: 0,
                media_duration_ms: 0,
                spectral: Vec::new(),
                visual: Vec::new(),
                sensor: vec![(logical_size - hdr_end) as f32, num_programs as f32],
                spatial_xyz: None,
                matter_tags: vec!["medium:openqasm_qpy_quantum".to_string()],
            });
        }
        return out;
    }

    // 92b. Stim stabilizer circuit (`.stim`)
    let text = String::from_utf8_lossy(bytes);
    let mut gate_lines = 0usize;
    let mut detector_cnt = 0usize;
    let mut max_qubit = 0usize;
    for line in text.lines() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        if t.starts_with("DETECTOR") {
            detector_cnt += 1;
        } else {
            gate_lines += 1;
            for tok in t.split_whitespace().skip(1) {
                if let Ok(q) = tok.parse::<usize>() {
                    max_qubit = max_qubit.max(q);
                }
            }
        }
    }
    vec![RawExtractedSpan {
        format: "openqasm_qpy_quantum",
        modality: MorphicModality::PhysicalSensor,
        modality_label: "stim_stabilizer_circuit",
        label: format!("stim:gates{gate_lines}_detectors{detector_cnt}"),
        summary_text: format!(
            "Stim QEC stabilizer circuit (gates={gate_lines}, detectors={detector_cnt}, max_qubit={max_qubit}) in {path}"
        ),
        byte_start: 0,
        byte_end: logical_size,
        t_start_ms: 0,
        t_end_ms: 0,
        media_duration_ms: 0,
        spectral: Vec::new(),
        visual: Vec::new(),
        sensor: vec![gate_lines as f32, detector_cnt as f32, max_qubit as f32],
        spatial_xyz: None,
        matter_tags: vec![
            "medium:openqasm_qpy_quantum".to_string(),
            "quantum:stim".to_string(),
        ],
    }]
}

// ── 93. Tandem Mass Spectrometry `.mzml` / `.imzml` / `.mgf` ──

fn is_mass_spec_mzml_or_mgf_magic(bytes: &[u8]) -> bool {
    let head = String::from_utf8_lossy(&bytes[..bytes.len().min(512)]);
    head.contains("<indexedmzML")
        || head.contains("<mzML")
        || head.contains("BEGIN IONS")
}

fn extract_mass_spec_mzml_mgf_spans(
    bytes: &[u8],
    logical_size: u64,
    path: &str,
    max_spans: usize,
) -> Vec<RawExtractedSpan> {
    if max_spans == 0 || bytes.is_empty() {
        return Vec::new();
    }
    let text = String::from_utf8_lossy(bytes);
    if text.contains("BEGIN IONS") {
        let mut out = Vec::new();
        let mut pos = 0usize;
        let mut idx = 0usize;
        while let Some(rel_start) = text[pos..].find("BEGIN IONS") {
            if out.len() >= max_spans {
                break;
            }
            let b_start = pos + rel_start;
            let rel_end = text[b_start..]
                .find("END IONS")
                .map(|e| e + "END IONS".len())
                .unwrap_or(text.len() - b_start);
            let b_end = b_start + rel_end;
            let block = &text[b_start..b_end];
            let mut rt_ms = 0u64;
            let mut pepmass = 0.0f32;
            let mut peaks = 0usize;
            for line in block.lines() {
                let t = line.trim();
                if let Some(v) = t.strip_prefix("RTINSECONDS=") {
                    if let Ok(sec) = v.trim().parse::<f64>() {
                        rt_ms = (sec.max(0.0) * 1000.0) as u64;
                    }
                } else if let Some(v) = t.strip_prefix("PEPMASS=") {
                    if let Some(first) = v.split_whitespace().next()
                        && let Ok(mz) = first.parse::<f32>()
                    {
                        pepmass = mz;
                    }
                } else if t.bytes().next().is_some_and(|c| c.is_ascii_digit()) {
                    peaks += 1;
                }
            }
            out.push(RawExtractedSpan {
                format: "mass_spec_mzml_mgf",
                modality: MorphicModality::PhysicalSensor,
                modality_label: "mgf_ms2_spectrum",
                label: format!("mgf:ion{idx}:mz{pepmass:.1}_peaks{peaks}"),
                summary_text: format!(
                    "MGF tandem MS/MS spectrum #{idx} (pepmass={pepmass:.3}, peaks={peaks}, rt_ms={rt_ms}) in {path}"
                ),
                byte_start: b_start as u64,
                byte_end: (b_end as u64).min(logical_size),
                t_start_ms: rt_ms,
                t_end_ms: rt_ms + 1,
                media_duration_ms: 1,
                spectral: vec![pepmass, peaks as f32, rt_ms as f32],
                visual: Vec::new(),
                sensor: Vec::new(),
                spatial_xyz: None,
                matter_tags: vec![
                    "medium:mass_spec_mzml_mgf".to_string(),
                    "proteomics:mgf".to_string(),
                ],
            });
            idx += 1;
            pos = b_end;
        }
        return out;
    }

    // 93b. HUPO-PSI mzML / imzML indexed XML
    let idx_off = text.find("<indexListOffset>").and_then(|i| {
        let rest = &text[i + "<indexListOffset>".len()..];
        let end = rest.find("</indexListOffset>")?;
        rest[..end].trim().parse::<u64>().ok()
    });
    let spec_cnt = text.matches("<spectrum ").count();
    let split = idx_off.filter(|&o| o > 0 && o < logical_size).unwrap_or(logical_size);
    let mut out = vec![RawExtractedSpan {
        format: "mass_spec_mzml_mgf",
        modality: MorphicModality::PhysicalSensor,
        modality_label: "mzml_spectra_body",
        label: format!("mzml:spectra_{spec_cnt}"),
        summary_text: format!(
            "HUPO-PSI mzML mass spectrometry container (spectra={spec_cnt}, body={split} B) in {path}"
        ),
        byte_start: 0,
        byte_end: split,
        t_start_ms: 0,
        t_end_ms: 0,
        media_duration_ms: 0,
        spectral: vec![spec_cnt as f32, split as f32],
        visual: Vec::new(),
        sensor: Vec::new(),
        spatial_xyz: None,
        matter_tags: vec![
            "medium:mass_spec_mzml_mgf".to_string(),
            "proteomics:mzml".to_string(),
        ],
    }];
    if split < logical_size && out.len() < max_spans {
        out.push(RawExtractedSpan {
            format: "mass_spec_mzml_mgf",
            modality: MorphicModality::PhysicalSensor,
            modality_label: "mzml_index_list",
            label: "mzml:index_list".to_string(),
            summary_text: format!(
                "mzML indexed spectrum offset table ({} B @ {split}) in {path}",
                logical_size - split
            ),
            byte_start: split,
            byte_end: logical_size,
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: vec![(logical_size - split) as f32],
            visual: Vec::new(),
            sensor: Vec::new(),
            spatial_xyz: None,
            matter_tags: vec!["medium:mass_spec_mzml_mgf".to_string()],
        });
    }
    out
}

// ── 94. Structural Chemistry `.sdf` / `.mol` / `.pdb` / `.mmcif` ──

fn is_molecular_sdf_pdb_mmcif_magic(bytes: &[u8]) -> bool {
    let head = String::from_utf8_lossy(&bytes[..bytes.len().min(512)]);
    head.contains("M  END")
        || head.contains("V2000")
        || head.contains("V3000")
        || head.starts_with("HEADER    ")
        || head.contains("\nATOM  ")
        || head.contains("_atom_site.")
}

fn extract_molecular_sdf_pdb_mmcif_spans(
    bytes: &[u8],
    logical_size: u64,
    path: &str,
    max_spans: usize,
) -> Vec<RawExtractedSpan> {
    if max_spans == 0 || bytes.is_empty() {
        return Vec::new();
    }
    let text = String::from_utf8_lossy(bytes);
    if text.contains("V2000") || text.contains("V3000") || text.contains("M  END") {
        let mut out = Vec::new();
        let mut offset = 0usize;
        let mut mol_idx = 0usize;
        for chunk in text.split("$$$$") {
            let chunk_len = chunk.len();
            if chunk.trim().is_empty() {
                offset += chunk_len + 4;
                continue;
            }
            if out.len() >= max_spans {
                break;
            }
            let (mut sx, mut sy, mut sz, mut atoms) = (0.0f64, 0.0f64, 0.0f64, 0usize);
            for line in chunk.lines() {
                if line.trim_start().starts_with("M  END") {
                    break;
                }
                let toks: Vec<&str> = line.split_whitespace().collect();
                if toks.len() >= 4
                    && let (Ok(x), Ok(y), Ok(z)) = (
                        toks[0].parse::<f64>(),
                        toks[1].parse::<f64>(),
                        toks[2].parse::<f64>(),
                    )
                    && toks[3].chars().all(|c| c.is_ascii_alphabetic())
                {
                    sx += x;
                    sy += y;
                    sz += z;
                    atoms += 1;
                }
            }
            let xyz = if atoms > 0 {
                let f = atoms as f64;
                Some([(sx / f) as f32, (sy / f) as f32, (sz / f) as f32])
            } else {
                None
            };
            let b_start = offset as u64;
            let b_end = ((offset + chunk_len) as u64).min(logical_size);
            out.push(RawExtractedSpan {
                format: "molecular_sdf_pdb_mmcif",
                modality: MorphicModality::PhysicalSensor,
                modality_label: "sdf_mol_conformer",
                label: format!("sdf:mol{mol_idx}:atoms_{atoms}"),
                summary_text: format!(
                    "CTfile SDF/MOL 3D molecular conformer #{mol_idx} (atoms={atoms}, {b_end} B) in {path}"
                ),
                byte_start: b_start,
                byte_end: b_end,
                t_start_ms: 0,
                t_end_ms: 0,
                media_duration_ms: 0,
                spectral: Vec::new(),
                visual: Vec::new(),
                sensor: vec![atoms as f32],
                spatial_xyz: xyz,
                matter_tags: vec![
                    "medium:molecular_sdf_pdb_mmcif".to_string(),
                    "chemistry:sdf_mol".to_string(),
                ],
            });
            mol_idx += 1;
            offset += chunk_len + 4;
        }
        return out;
    }

    // 94b. Protein Data Bank `.pdb` or macromolecular `.mmcif`
    let (mut sx, mut sy, mut sz, mut atoms) = (0.0f64, 0.0f64, 0.0f64, 0usize);
    let is_cif = text.contains("_atom_site.");
    for line in text.lines() {
        if !is_cif && (line.starts_with("ATOM  ") || line.starts_with("HETATM")) && line.len() >= 54 {
            if let (Ok(x), Ok(y), Ok(z)) = (
                line[30..38].trim().parse::<f64>(),
                line[38..46].trim().parse::<f64>(),
                line[46..54].trim().parse::<f64>(),
            ) {
                sx += x;
                sy += y;
                sz += z;
                atoms += 1;
            }
        } else if is_cif && (line.starts_with("ATOM ") || line.starts_with("HETATM ")) {
            let toks: Vec<&str> = line.split_whitespace().collect();
            for win in toks.windows(3) {
                if let (Ok(x), Ok(y), Ok(z)) = (
                    win[0].parse::<f64>(),
                    win[1].parse::<f64>(),
                    win[2].parse::<f64>(),
                ) {
                    sx += x;
                    sy += y;
                    sz += z;
                    atoms += 1;
                    break;
                }
            }
        }
    }
    let xyz = if atoms > 0 {
        let f = atoms as f64;
        Some([(sx / f) as f32, (sy / f) as f32, (sz / f) as f32])
    } else {
        None
    };
    vec![RawExtractedSpan {
        format: "molecular_sdf_pdb_mmcif",
        modality: MorphicModality::PhysicalSensor,
        modality_label: if is_cif { "mmcif_macromolecule" } else { "pdb_protein_structure" },
        label: format!("{}:atoms_{atoms}", if is_cif { "mmcif" } else { "pdb" }),
        summary_text: format!(
            "3D macromolecular structure ({}, atoms={atoms}, {logical_size} B) in {path}",
            if is_cif { "mmCIF" } else { "PDB" }
        ),
        byte_start: 0,
        byte_end: logical_size,
        t_start_ms: 0,
        t_end_ms: 0,
        media_duration_ms: 0,
        spectral: Vec::new(),
        visual: Vec::new(),
        sensor: vec![atoms as f32],
        spatial_xyz: xyz,
        matter_tags: vec![
            "medium:molecular_sdf_pdb_mmcif".to_string(),
            "proteomics:pdb_mmcif".to_string(),
        ],
    }]
}

// ── 95. RF Touchstone S-Parameter & SPICE `.rawspice` Waveforms ──

fn is_spice_or_touchstone_magic(bytes: &[u8]) -> bool {
    let head = String::from_utf8_lossy(&bytes[..bytes.len().min(512)]);
    (head.contains("Title:") && head.contains("No. Variables:"))
        || (head.contains("\n# ") && (head.contains(" GHZ ") || head.contains(" MHZ ") || head.contains(" S ")))
}

fn extract_spice_touchstone_rf_spans(
    bytes: &[u8],
    logical_size: u64,
    path: &str,
    max_spans: usize,
) -> Vec<RawExtractedSpan> {
    if max_spans == 0 || bytes.is_empty() {
        return Vec::new();
    }
    if let Some(bin_pos) = bytes.windows(8).position(|w| w == b"Binary:\n") {
        let hdr_text = String::from_utf8_lossy(&bytes[..bin_pos]);
        let mut nvars = 0u64;
        let mut npts = 0u64;
        for line in hdr_text.lines() {
            if let Some(v) = line.strip_prefix("No. Variables:") {
                nvars = v.trim().parse::<u64>().unwrap_or(0);
            } else if let Some(v) = line.strip_prefix("No. Points:") {
                npts = v.trim().parse::<u64>().unwrap_or(0);
            }
        }
        let body_start = ((bin_pos + 8) as u64).min(logical_size);
        let mut out = vec![RawExtractedSpan {
            format: "spice_touchstone_rf",
            modality: MorphicModality::PhysicalSensor,
            modality_label: "spice_raw_header",
            label: format!("rawspice:vars{nvars}_pts{npts}"),
            summary_text: format!(
                "SPICE waveform header (vars={nvars}, points={npts}, hdr={body_start} B) in {path}"
            ),
            byte_start: 0,
            byte_end: body_start,
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: Vec::new(),
            sensor: vec![nvars as f32, npts as f32],
            spatial_xyz: None,
            matter_tags: vec![
                "medium:spice_touchstone_rf".to_string(),
                "eda:spice_raw".to_string(),
            ],
        }];
        if logical_size > body_start && out.len() < max_spans {
            out.push(RawExtractedSpan {
                format: "spice_touchstone_rf",
                modality: MorphicModality::PhysicalSensor,
                modality_label: "spice_binary_matrix",
                label: "rawspice:binary_traces".to_string(),
                summary_text: format!(
                    "SPICE IEEE-754 binary trace matrix ({} B @ {body_start}) in {path}",
                    logical_size - body_start
                ),
                byte_start: body_start,
                byte_end: logical_size,
                t_start_ms: 0,
                t_end_ms: 0,
                media_duration_ms: 0,
                spectral: Vec::new(),
                visual: Vec::new(),
                sensor: vec![(logical_size - body_start) as f32, nvars as f32],
                spatial_xyz: None,
                matter_tags: vec!["medium:spice_touchstone_rf".to_string()],
            });
        }
        return out;
    }

    // 95b. Touchstone `.s2p` / `.s4p` S-parameter network matrix
    let text = String::from_utf8_lossy(bytes);
    let mut opt_line = String::from("Hz S MA R 50");
    let mut data_pts = 0usize;
    let mut data_start = 0u64;
    let mut cur = 0u64;
    for line in text.split_inclusive('\n') {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix('#') {
            opt_line = rest.trim().to_string();
        } else if !t.is_empty() && !t.starts_with('!') {
            if data_pts == 0 {
                data_start = cur;
            }
            data_pts += 1;
        }
        cur += line.len() as u64;
    }
    vec![RawExtractedSpan {
        format: "spice_touchstone_rf",
        modality: MorphicModality::PhysicalSensor,
        modality_label: "touchstone_sparam_sweep",
        label: format!("touchstone:{data_pts}freqs"),
        summary_text: format!(
            "Touchstone RF S-parameter sweep ({opt_line}, freqs={data_pts}, data_off={data_start}) in {path}"
        ),
        byte_start: data_start.min(logical_size),
        byte_end: logical_size,
        t_start_ms: 0,
        t_end_ms: 0,
        media_duration_ms: 0,
        spectral: vec![data_pts as f32],
        visual: Vec::new(),
        sensor: Vec::new(),
        spatial_xyz: None,
        matter_tags: vec![
            "medium:spice_touchstone_rf".to_string(),
            "rf:touchstone".to_string(),
        ],
    }]
}

// ── 96. Parasolid `.x_b` / `.x_t` & IGES `.igs` / `.iges` B-Rep CAD ──

fn is_parasolid_or_iges_magic(bytes: &[u8]) -> bool {
    let head = String::from_utf8_lossy(&bytes[..bytes.len().min(256)]);
    head.contains("**PARASOLID")
        || head.contains("**END_OF_HEADER**")
        || head.lines().next().is_some_and(|l| l.len() >= 73 && l.as_bytes()[72] == b'S')
}

fn extract_parasolid_iges_brep_spans(
    bytes: &[u8],
    logical_size: u64,
    path: &str,
    max_spans: usize,
) -> Vec<RawExtractedSpan> {
    if max_spans == 0 || bytes.is_empty() {
        return Vec::new();
    }
    if let Some(eoh) = bytes
        .windows(b"**END_OF_HEADER**".len())
        .position(|w| w == b"**END_OF_HEADER**")
    {
        let body_start = ((eoh + b"**END_OF_HEADER**".len()) as u64).min(logical_size);
        let mut out = vec![RawExtractedSpan {
            format: "parasolid_iges_brep",
            modality: MorphicModality::PhysicalSensor,
            modality_label: "parasolid_transmit_header",
            label: "parasolid:header".to_string(),
            summary_text: format!("Parasolid X_T/X_B schema header ({body_start} B) in {path}"),
            byte_start: 0,
            byte_end: body_start,
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: Vec::new(),
            sensor: vec![body_start as f32],
            spatial_xyz: Some([0.0, 0.0, 0.0]),
            matter_tags: vec![
                "medium:parasolid_iges_brep".to_string(),
                "cad:parasolid".to_string(),
            ],
        }];
        if logical_size > body_start && out.len() < max_spans {
            out.push(RawExtractedSpan {
                format: "parasolid_iges_brep",
                modality: MorphicModality::PhysicalSensor,
                modality_label: "parasolid_brep_topology",
                label: "parasolid:brep_body".to_string(),
                summary_text: format!(
                    "Parasolid B-Rep solid geometry & topology body ({} B) in {path}",
                    logical_size - body_start
                ),
                byte_start: body_start,
                byte_end: logical_size,
                t_start_ms: 0,
                t_end_ms: 0,
                media_duration_ms: 0,
                spectral: Vec::new(),
                visual: Vec::new(),
                sensor: vec![(logical_size - body_start) as f32],
                spatial_xyz: Some([0.0, 0.0, 0.0]),
                matter_tags: vec!["medium:parasolid_iges_brep".to_string()],
            });
        }
        return out;
    }

    // 96b. IGES 80-column section slices (`S`, `G`, `D`, `P`, `T`)
    let text = String::from_utf8_lossy(bytes);
    let mut counts = [0usize; 5]; // S, G, D, P, T
    for line in text.lines() {
        let b = line.as_bytes();
        if b.len() >= 73 {
            match b[72] {
                b'S' => counts[0] += 1,
                b'G' => counts[1] += 1,
                b'D' => counts[2] += 1,
                b'P' => counts[3] += 1,
                b'T' => counts[4] += 1,
                _ => {}
            }
        }
    }
    vec![RawExtractedSpan {
        format: "parasolid_iges_brep",
        modality: MorphicModality::PhysicalSensor,
        modality_label: "iges_brep_sections",
        label: format!("iges:D{}_P{}", counts[2], counts[3]),
        summary_text: format!(
            "IGES CAD B-Rep exchange file (S={} G={} D={} P={} T={}) in {path}",
            counts[0], counts[1], counts[2], counts[3], counts[4]
        ),
        byte_start: 0,
        byte_end: logical_size,
        t_start_ms: 0,
        t_end_ms: 0,
        media_duration_ms: 0,
        spectral: Vec::new(),
        visual: Vec::new(),
        sensor: vec![counts[2] as f32, counts[3] as f32],
        spatial_xyz: Some([0.0, 0.0, 0.0]),
        matter_tags: vec![
            "medium:parasolid_iges_brep".to_string(),
            "cad:iges".to_string(),
        ],
    }]
}

// ── 97. Automotive CAN/FlexRay Vector `.blf` & ASAM `.mf4` ──

fn is_can_blf_or_mdf4_magic(bytes: &[u8]) -> bool {
    (bytes.len() >= 8 && &bytes[0..4] == b"LOGG")
        || (bytes.len() >= 16 && &bytes[0..8] == b"MDF     ")
}

fn extract_can_blf_mdf4_automotive_spans(
    bytes: &[u8],
    logical_size: u64,
    path: &str,
    max_spans: usize,
) -> Vec<RawExtractedSpan> {
    if max_spans == 0 || bytes.len() < 8 {
        return Vec::new();
    }
    if &bytes[0..4] == b"LOGG" && bytes.len() >= 144 {
        let hdr_size = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as u64;
        let obj_cnt = u32::from_le_bytes([bytes[32], bytes[33], bytes[34], bytes[35]]);
        let hdr_end = hdr_size.max(144).min(logical_size);
        let mut out = vec![RawExtractedSpan {
            format: "can_blf_mdf4_automotive",
            modality: MorphicModality::PhysicalSensor,
            modality_label: "vector_blf_header",
            label: format!("blf:header_objs{obj_cnt}"),
            summary_text: format!(
                "Vector CAN/LIN/FlexRay BLF log header (objects={obj_cnt}, {hdr_end} B) in {path}"
            ),
            byte_start: 0,
            byte_end: hdr_end,
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: Vec::new(),
            sensor: vec![obj_cnt as f32, hdr_end as f32],
            spatial_xyz: None,
            matter_tags: vec![
                "medium:can_blf_mdf4_automotive".to_string(),
                "automotive:blf".to_string(),
            ],
        }];
        if logical_size > hdr_end && out.len() < max_spans {
            out.push(RawExtractedSpan {
                format: "can_blf_mdf4_automotive",
                modality: MorphicModality::PhysicalSensor,
                modality_label: "vector_blf_lobj_frames",
                label: "blf:lobj_stream".to_string(),
                summary_text: format!(
                    "Vector BLF LOBJ CAN/FlexRay bus frame payload ({} B) in {path}",
                    logical_size - hdr_end
                ),
                byte_start: hdr_end,
                byte_end: logical_size,
                t_start_ms: 0,
                t_end_ms: 0,
                media_duration_ms: 0,
                spectral: Vec::new(),
                visual: Vec::new(),
                sensor: vec![(logical_size - hdr_end) as f32, obj_cnt as f32],
                spatial_xyz: None,
                matter_tags: vec!["medium:can_blf_mdf4_automotive".to_string()],
            });
        }
        return out;
    }

    // 97b. ASAM MDF4 (`MDF     ` + `##HD`/`##DG`/`##CG`/`##DT` 24-B block headers)
    if bytes.len() >= 64 && &bytes[0..8] == b"MDF     " {
        let ver = String::from_utf8_lossy(&bytes[8..16]).trim().to_string();
        let mut out = vec![RawExtractedSpan {
            format: "can_blf_mdf4_automotive",
            modality: MorphicModality::PhysicalSensor,
            modality_label: "asam_mdf4_idblock",
            label: format!("mf4:id_v{ver}"),
            summary_text: format!("ASAM MDF v{ver} IDBLOCK header (64 B) in {path}"),
            byte_start: 0,
            byte_end: 64u64.min(logical_size),
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: Vec::new(),
            sensor: vec![64.0],
            spatial_xyz: None,
            matter_tags: vec![
                "medium:can_blf_mdf4_automotive".to_string(),
                "automotive:mf4".to_string(),
            ],
        }];
        let mut pos = 64usize;
        while pos + 24 <= bytes.len() && out.len() < max_spans {
            if &bytes[pos..pos + 2] != b"##" {
                break;
            }
            let btag = String::from_utf8_lossy(&bytes[pos..pos + 4]).to_string();
            let blen = u64::from_le_bytes([
                bytes[pos + 8],
                bytes[pos + 9],
                bytes[pos + 10],
                bytes[pos + 11],
                bytes[pos + 12],
                bytes[pos + 13],
                bytes[pos + 14],
                bytes[pos + 15],
            ]);
            if blen < 24 {
                break;
            }
            let end = (pos as u64).saturating_add(blen).min(logical_size);
            out.push(RawExtractedSpan {
                format: "can_blf_mdf4_automotive",
                modality: MorphicModality::PhysicalSensor,
                modality_label: "asam_mdf4_block",
                label: format!("mf4:{btag}"),
                summary_text: format!("ASAM MDF4 block '{btag}' ({} B) in {path}", end - pos as u64),
                byte_start: pos as u64,
                byte_end: end,
                t_start_ms: 0,
                t_end_ms: 0,
                media_duration_ms: 0,
                spectral: Vec::new(),
                visual: Vec::new(),
                sensor: vec![(end - pos as u64) as f32],
                spatial_xyz: None,
                matter_tags: vec!["medium:can_blf_mdf4_automotive".to_string()],
            });
            let next_pos = pos.saturating_add(blen as usize);
            if next_pos <= pos {
                break;
            }
            pos = next_pos;
        }
        return out;
    }

    vec![RawExtractedSpan {
        format: "can_blf_mdf4_automotive",
        modality: MorphicModality::PhysicalSensor,
        modality_label: "automotive_bus_log",
        label: "automotive:bus_log".to_string(),
        summary_text: format!("Automotive bus telemetry log ({logical_size} B) in {path}"),
        byte_start: 0,
        byte_end: logical_size,
        t_start_ms: 0,
        t_end_ms: 0,
        media_duration_ms: 0,
        spectral: Vec::new(),
        visual: Vec::new(),
        sensor: vec![logical_size as f32],
        spatial_xyz: None,
        matter_tags: vec!["medium:can_blf_mdf4_automotive".to_string()],
    }]
}

// ── 98. Geophysical Seismic `.sgy` / `.segy` & FDSN `.mseed` ──

fn is_seismic_segy_or_miniseed_magic(bytes: &[u8]) -> bool {
    (bytes.len() >= 12 && &bytes[0..3] == b"MS\x03")
        || (bytes.len() >= 3600 && (bytes[0] == b'C' || bytes[0] == 0xC3))
}

fn extract_seismic_segy_miniseed_spans(
    bytes: &[u8],
    logical_size: u64,
    path: &str,
    max_spans: usize,
) -> Vec<RawExtractedSpan> {
    if max_spans == 0 || bytes.len() < 16 {
        return Vec::new();
    }
    if bytes.len() >= 40 && &bytes[0..3] == b"MS\x03" {
        let mut pos = 0usize;
        let mut rec = 0usize;
        let mut out = Vec::new();
        while pos + 40 <= bytes.len() && out.len() < max_spans && &bytes[pos..pos + 3] == b"MS\x03" {
            let sid_len = usize::from(bytes[pos + 30]);
            let extra_len = usize::from(u16::from_le_bytes([bytes[pos + 31], bytes[pos + 32]]));
            let data_len = u32::from_le_bytes([
                bytes[pos + 36],
                bytes[pos + 37],
                bytes[pos + 38],
                bytes[pos + 39],
            ]) as usize;
            let rec_len = 40 + sid_len + extra_len + data_len;
            if rec_len < 40 {
                break;
            }
            let b_start = pos as u64;
            let b_end = (pos.saturating_add(rec_len) as u64).min(logical_size);
            out.push(RawExtractedSpan {
                format: "seismic_segy_miniseed",
                modality: MorphicModality::PhysicalSensor,
                modality_label: "miniseed_v3_record",
                label: format!("mseed3:rec{rec}:data_{data_len}B"),
                summary_text: format!(
                    "FDSN miniSEED v3 seismic trace record #{rec} (data={data_len} B) in {path}"
                ),
                byte_start: b_start,
                byte_end: b_end,
                t_start_ms: 0,
                t_end_ms: 0,
                media_duration_ms: 0,
                spectral: Vec::new(),
                visual: Vec::new(),
                sensor: vec![data_len as f32, rec as f32],
                spatial_xyz: None,
                matter_tags: vec![
                    "medium:seismic_segy_miniseed".to_string(),
                    "geophysics:miniseed".to_string(),
                ],
            });
            rec += 1;
            pos = pos.saturating_add(rec_len);
        }
        return out;
    }

    // 98b. SEG-Y `3,200`-B Textual Reel + `400`-B Binary Header + Seismic Trace Stream
    let hdr_bytes = if logical_size >= 3600 {
        3600u64
    } else {
        64u64.min(logical_size)
    };
    let (sample_us, samples_per_trace) = if bytes.len() >= 3224 {
        (
            u16::from_be_bytes([bytes[3216], bytes[3217]]),
            u16::from_be_bytes([bytes[3220], bytes[3221]]),
        )
    } else {
        (2000, 1024)
    };
    let mut out = vec![RawExtractedSpan {
        format: "seismic_segy_miniseed",
        modality: MorphicModality::PhysicalSensor,
        modality_label: "segy_reel_binary_header",
        label: format!("segy:hdr_{sample_us}us_{samples_per_trace}smp"),
        summary_text: format!(
            "SEG-Y geophysical seismic reel+binary header (sample_us={sample_us}, samples={samples_per_trace}) in {path}"
        ),
        byte_start: 0,
        byte_end: hdr_bytes,
        t_start_ms: 0,
        t_end_ms: 0,
        media_duration_ms: 0,
        spectral: Vec::new(),
        visual: Vec::new(),
        sensor: vec![sample_us as f32, samples_per_trace as f32],
        spatial_xyz: Some([0.0, 0.0, 0.0]),
        matter_tags: vec![
            "medium:seismic_segy_miniseed".to_string(),
            "geophysics:segy".to_string(),
        ],
    }];
    if logical_size > hdr_bytes && out.len() < max_spans {
        out.push(RawExtractedSpan {
            format: "seismic_segy_miniseed",
            modality: MorphicModality::PhysicalSensor,
            modality_label: "segy_trace_gather",
            label: "segy:traces".to_string(),
            summary_text: format!(
                "SEG-Y seismic trace headers & samples ({} B @ {hdr_bytes}) in {path}",
                logical_size - hdr_bytes
            ),
            byte_start: hdr_bytes,
            byte_end: logical_size,
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: Vec::new(),
            sensor: vec![(logical_size - hdr_bytes) as f32],
            spatial_xyz: Some([0.0, 0.0, 0.0]),
            matter_tags: vec!["medium:seismic_segy_miniseed".to_string()],
        });
    }
    out
}

// ── 99. Continuous Profiling JDK Flight Recorder `.jfr` & Go/Google `.pprof` ──

fn is_profiler_jfr_magic(bytes: &[u8]) -> bool {
    bytes.len() >= 16 && &bytes[0..4] == b"FLR\x00"
}

fn extract_profiler_pprof_jfr_spans(
    bytes: &[u8],
    logical_size: u64,
    path: &str,
    max_spans: usize,
) -> Vec<RawExtractedSpan> {
    if max_spans == 0 || bytes.is_empty() {
        return Vec::new();
    }
    if bytes.len() >= 16 && &bytes[0..4] == b"FLR\x00" {
        let mut pos = 0usize;
        let mut cidx = 0usize;
        let mut out = Vec::new();
        while pos + 16 <= bytes.len() && out.len() < max_spans && &bytes[pos..pos + 4] == b"FLR\x00" {
            let maj = u16::from_be_bytes([bytes[pos + 4], bytes[pos + 5]]);
            let min = u16::from_be_bytes([bytes[pos + 6], bytes[pos + 7]]);
            let chunk_size = u64::from_be_bytes([
                bytes[pos + 8],
                bytes[pos + 9],
                bytes[pos + 10],
                bytes[pos + 11],
                bytes[pos + 12],
                bytes[pos + 13],
                bytes[pos + 14],
                bytes[pos + 15],
            ]);
            if chunk_size < 16 {
                break;
            }
            let b_start = pos as u64;
            let b_end = b_start.saturating_add(chunk_size).min(logical_size);
            let hdr_skip = 68u64.min(b_end - b_start);
            out.push(RawExtractedSpan {
                format: "profiler_pprof_jfr",
                modality: MorphicModality::Written,
                modality_label: "jfr_flight_chunk",
                label: format!("jfr:v{maj}.{min}:chunk{cidx}"),
                summary_text: format!(
                    "JDK Flight Recorder v{maj}.{min} chunk #{cidx} ({} B, hdr={hdr_skip} B) in {path}",
                    b_end - b_start
                ),
                byte_start: b_start + hdr_skip.min((b_end - b_start).saturating_sub(1)),
                byte_end: b_end,
                t_start_ms: 0,
                t_end_ms: 0,
                media_duration_ms: 0,
                spectral: Vec::new(),
                visual: Vec::new(),
                sensor: vec![maj as f32, (b_end - b_start) as f32],
                spatial_xyz: None,
                matter_tags: vec![
                    "medium:profiler_pprof_jfr".to_string(),
                    "profiling:jfr".to_string(),
                ],
            });
            cidx += 1;
            let next_pos = pos.saturating_add(chunk_size as usize);
            if next_pos <= pos {
                break;
            }
            pos = next_pos;
        }
        return out;
    }

    // 99b. Google/Go `pprof` protobuf or gzipped profile
    let is_gz = bytes.len() >= 2 && bytes[0] == 0x1F && bytes[1] == 0x8B;
    vec![RawExtractedSpan {
        format: "profiler_pprof_jfr",
        modality: MorphicModality::Written,
        modality_label: if is_gz { "pprof_gzip_profile" } else { "pprof_protobuf_profile" },
        label: format!("pprof:{}", if is_gz { "gzip" } else { "wire" }),
        summary_text: format!(
            "Continuous CPU/heap pprof profile ({}, {logical_size} B) in {path}",
            if is_gz { "gzipped" } else { "protobuf wire" }
        ),
        byte_start: 0,
        byte_end: logical_size,
        t_start_ms: 0,
        t_end_ms: 0,
        media_duration_ms: 0,
        spectral: Vec::new(),
        visual: Vec::new(),
        sensor: vec![logical_size as f32, if is_gz { 1.0 } else { 0.0 }],
        spatial_xyz: None,
        matter_tags: vec![
            "medium:profiler_pprof_jfr".to_string(),
            "profiling:pprof".to_string(),
        ],
    }]
}

// ── 100. DFIR / SIEM Windows `.evtx` & Linux `systemd` `.journal` ──

fn is_forensic_evtx_or_journal_magic(bytes: &[u8]) -> bool {
    (bytes.len() >= 16 && &bytes[0..8] == b"ElfFile\x00")
        || (bytes.len() >= 16 && &bytes[0..8] == b"LPKSHHRH")
}

fn extract_forensic_evtx_journal_spans(
    bytes: &[u8],
    logical_size: u64,
    path: &str,
    max_spans: usize,
) -> Vec<RawExtractedSpan> {
    if max_spans == 0 || bytes.len() < 8 {
        return Vec::new();
    }
    if &bytes[0..8] == b"ElfFile\x00" {
        let num_chunks = if bytes.len() >= 44 {
            u16::from_le_bytes([bytes[42], bytes[43]])
        } else {
            1
        };
        let hdr_end = if bytes.len() > 4096 {
            4096u64
        } else {
            bytes.windows(8).position(|w| w == b"ElfChnk\x00").unwrap_or(128).min(bytes.len()) as u64
        };
        let mut out = vec![RawExtractedSpan {
            format: "forensic_evtx_journal",
            modality: MorphicModality::Written,
            modality_label: "evtx_file_header",
            label: format!("evtx:hdr_chunks_{num_chunks}"),
            summary_text: format!(
                "Windows EVTX Forensic Event Log header (chunks={num_chunks}, {hdr_end} B) in {path}"
            ),
            byte_start: 0,
            byte_end: hdr_end,
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: Vec::new(),
            sensor: vec![num_chunks as f32, hdr_end as f32],
            spatial_xyz: None,
            matter_tags: vec![
                "medium:forensic_evtx_journal".to_string(),
                "dfir:evtx".to_string(),
            ],
        }];
        if logical_size > hdr_end && out.len() < max_spans {
            out.push(RawExtractedSpan {
                format: "forensic_evtx_journal",
                modality: MorphicModality::Written,
                modality_label: "evtx_event_chunks",
                label: "evtx:elfchnk_records".to_string(),
                summary_text: format!(
                    "Windows EVTX binary XML event chunks ({} B @ {hdr_end}) in {path}",
                    logical_size - hdr_end
                ),
                byte_start: hdr_end,
                byte_end: logical_size,
                t_start_ms: 0,
                t_end_ms: 0,
                media_duration_ms: 0,
                spectral: Vec::new(),
                visual: Vec::new(),
                sensor: vec![(logical_size - hdr_end) as f32, num_chunks as f32],
                spatial_xyz: None,
                matter_tags: vec!["medium:forensic_evtx_journal".to_string()],
            });
        }
        return out;
    }

    // 100b. systemd binary `.journal` (`LPKSHHRH`)
    let hdr_size = if bytes.len() >= 96 {
        u64::from_le_bytes([
            bytes[88], bytes[89], bytes[90], bytes[91], bytes[92], bytes[93], bytes[94], bytes[95],
        ])
        .max(64)
        .min(logical_size)
    } else {
        64u64.min(logical_size)
    };
    let n_objects = if bytes.len() >= 152 {
        u64::from_le_bytes([
            bytes[144], bytes[145], bytes[146], bytes[147], bytes[148], bytes[149], bytes[150],
            bytes[151],
        ])
    } else {
        0
    };
    let mut out = vec![RawExtractedSpan {
        format: "forensic_evtx_journal",
        modality: MorphicModality::Written,
        modality_label: "systemd_journal_header",
        label: format!("journal:hdr_objs{n_objects}"),
        summary_text: format!(
            "Linux systemd binary journal header (objects={n_objects}, hdr={hdr_size} B) in {path}"
        ),
        byte_start: 0,
        byte_end: hdr_size,
        t_start_ms: 0,
        t_end_ms: 0,
        media_duration_ms: 0,
        spectral: Vec::new(),
        visual: Vec::new(),
        sensor: vec![n_objects as f32, hdr_size as f32],
        spatial_xyz: None,
        matter_tags: vec![
            "medium:forensic_evtx_journal".to_string(),
            "dfir:systemd_journal".to_string(),
        ],
    }];
    if logical_size > hdr_size && out.len() < max_spans {
        out.push(RawExtractedSpan {
            format: "forensic_evtx_journal",
            modality: MorphicModality::Written,
            modality_label: "systemd_journal_arena",
            label: "journal:object_arena".to_string(),
            summary_text: format!(
                "Linux systemd journal hash-table & entry arena ({} B @ {hdr_size}) in {path}",
                logical_size - hdr_size
            ),
            byte_start: hdr_size,
            byte_end: logical_size,
            t_start_ms: 0,
            t_end_ms: 0,
            media_duration_ms: 0,
            spectral: Vec::new(),
            visual: Vec::new(),
            sensor: vec![(logical_size - hdr_size) as f32],
            spatial_xyz: None,
            matter_tags: vec!["medium:forensic_evtx_journal".to_string()],
        });
    }
    out
}
