# Amorphous Continuum, `MorphRule` DSL & 8 Fluid Lenses

Un-siloing the digital world requires **maintaining exact semantic meaning while ditching arbitrary rigid structure**.

Traditional databases force a false choice: rigid relational DDL (requiring brittle ETL pipelines whenever schemas drift) or untyped JSON blobs (losing units, identity, and algebraic queryability). `JouleDB v0.44.0` (`crates/joule-db-amorphic` & `crates/joule-db-viz`) explores an experimental alternative: the **Amorphous Semantic Continuum**.

---

## 1. Zero-DDL Semantic Extraction & `10,240`-Bit Kanerva VSA Holograms

Raw payloads from JSON APIs, CSV exports, nested XML telemetry, `k=v` traces, unstructured prose logs, and RDF N-Triples dissolve into typed `SemanticAtom`s and superimpose into a **`10,240`-bit (`160 × u64`) Hyperdimensional Hologram**:

- **Algebraic Role Unbinding (`H ⊗ ROLE⁻¹`):** Query any concept across heterogeneous records in $O(1)$ `SIMD POPCNT` (`100%` Top-1 unbinding accuracy) even when silos share **`0` field names** (`customer_ref` vs `subject_uri` vs prose mention).
- **Exact Scientific & Financial SI Harmonization (`0.00%` Skew):**
  - Temperature: `25°C == 77°F == 298.15 K` (`0.000 K` error)
  - Photonics / Length: `532 nm == 0.532 µm == 5.32e-7 m`
  - Mass & Currency: `500 mg == 0.5 g`; `\$14,250.00 == 1,425,000 cents`.

---

## 2. Programmable `MorphRule` DSL

Domain engineers can declare custom harmonization, unit conversion, logarithmic scaling, and cross-entity linking rules without altering storage schemas:

```text
MAP "temp_celsius" -> Quantity(Kelvin) USING offset_kelvin
MAP "wavelength_nm" -> Quantity(Meters) USING scale(1e-9)
DERIVE "p_intensity" FROM "flux_ratio" USING neg_log10
EQUATE "sensor_uid" == "device_serial"
LINK WHEN entity.kelvin > 310.0 -> ALERT "thermal_excursion"
```

---

## 3. Bounded-Memory $O(E)$ Multi-Gigabyte Streaming (`StreamingAmorphicContinuum`)

`jouledb amorphic stream-corpus` ingests multi-gigabyte heterogeneous directories in strictly bounded $O(E)$ RAM using 64 KiB streaming readers, reservoir sampling, and 16-bit SimHash LSH hologram buckets:

- **Single-Node Streaming Run (`Apple M5 Max`):** **`1.35 GB` (`47,488,952` semantic atoms across `.jsonl`, `.csv`, `.xml`, `.kv`, `.log`, `.nt`)** streamed in **`57.64 MB` OS Peak RSS**.
- **Cross-OS Bit-Exact Determinism:** Produces identical 128-bit FNV-1a stream fingerprints (`de6330b34ee42a9985a74261f86b431b`) across `macOS`, `Linux`, and `Windows 11`.

---

## 4. 8 Observer-Intent Fluid Visual Lenses

The same underlying continuum morphs instantaneously into **8 visual lenses** without copying data (try it live at **[jouledb.org/amorphic](https://jouledb.org/amorphic)**):

1. `EntityConstellation` (Force-directed cross-silo identity graph)
2. `TemporalRibbon` (Causal microsecond event timeline)
3. `SpatialManifold` (GeoJSON coordinate projection)
4. `MetricHorizon` (Normalized SI distribution bars)
5. `SynthesizedRelationalGrid` (On-the-fly SQL-like tabular projection)
6. `NarrativeBrief` (Grounded executive synthesis with provenance)
7. `ParetoScatter` (`CustomLensCompiler` 2D multi-objective Pareto frontier)
8. `SankeyLineage` (Source-format $\to$ Canonical-concept dissolution flow).

---

## 5. `Scholar × JouleDB` Bit-Sliced Mitotic Attractor Basins, Universal `100`-Format Zero-Tag Binary CAS, `JMS1` Durability, `OpenIE TV` (`WAI-1`), `COSE_Sign1` Receipts & 5-Sort `WorldCommit` (`v0.44.0`)

`MorphicClaimStore` (`crates/joule-db-amorphic/src/scholar_morphic.rs`), `DeformableAttractorStore` (`crates/joule-db-amorphic/src/morphic_distinction.rs`), and `binary_media_cas` (`crates/joule-db-server/src/binary_media_cas.rs`) bind role-orthogonal VSA axes (`Semantic ⊕ Time ⊕ Frequency ⊕ Spatial ⊕ Stance`) into `1,280`-byte (`10,240`-bit) hyperdimensional holograms using vertical bit-sliced ripple-carry majority bundling (`SemanticHologram10K::bundle_slices` + thread-local `SymbolHvCache` + Rayon multi-core `ingest_states_batch`: `25,273` states in `260.4 ms` / `26.65 J` `reported_j`, `30.5×` faster & `14.1×` lower RAPL J than `v0.31.0`) routed across locally deformable mitotic attractor basins (`256` coarse roots splitting locally into `4,096` fine sub-basins on `MITOSIS_THRESHOLD = 48`), while indexing all `91` binary formats (`.pb`/`.desc`/`.fds` Protocol Buffers `FileDescriptorSet` & wire messages, `.pt`/`.pth`/`.ckpt`/`.npz` zero-pickle PyTorch ZIP tensor checkpoints & NumPy bundles, `.vdb`/`.bphys` OpenVDB sparse voxel trees & Blender `BPHYSICS` simulation caches, `.dng`/`.cr3`/`.arw`/`.nef` cinema & camera CFA sensor RAW, `.gbr`/`.gtl`/`.def`/`.lef` RS-274X Gerber X2 PCB & ASIC LEF/DEF floorplans, `.btf`/`.bpf` Linux kernel eBPF BTF type graphs, `.rdb`/`.aof` Redis/Valkey RDB snapshots & RESP AOF streams, `.grib2`/`.grb2` WMO GRIB2 weather forecast cubes, `.lance` LanceDB v2 columnar lakehouse, `.duckdb` DuckDB databases, `.mlmodel` Apple CoreML models, `.dpx`/`.cin` SMPTE 268M/Cineon cinema HDR frames, `.3mf`/`.ifc` 3MF additive manufacturing & ISO 16739 IFC BIM, `.capnp`/`.fb` Cap'n Proto & FlatBuffers wire frames, `.uf2`/`.hex`/`.srec` UF2/Intel HEX/Motorola SREC MCU firmware, `.rrd`/`.wsp` RRDtool/Whisper TSDB rings, `.vortex` cascaded columnar files, `.shp`/`.fgb` ESRI Shapefile & FlatGeobuf GIS, `.tflite` Edge ML FlatBuffers, `.mdb`/`.bolt` LMDB & BoltDB embedded KV stores, `.abc`/`.drc` Alembic Ogawa & Google Draco 3D caches, `.jxl`/`.djvu` JPEG XL & DjVu archival docs, `.aiff`/`.avi` broadcast PCM/AVI media, `.gz`/`.bz2`/`.lz4` ubiquitous stream archives, `.mkv`/`.webm` Matroska/WebM EBML, `.avif`/`.heic` HDR images, `.icc`/`.icm` ISO 15076-1 color profiles, `.vmdk`/`.vhdx` VMware & Hyper-V VM disks, `.sqfs` Linux SquashFS rootfs, `.sst` RocksDB/LevelDB SSTables, `.blosc` Blosc2/Zarr chunks, `.cbor`/`.msgpack` RFC 8949 & MessagePack, `.psd`/`.psb` Adobe Photoshop layer trees, `.ttf`/`.otf`/`.woff2` OpenType/WOFF2 fonts, `.mp3` ID3v2/MPEG audio, `.7z`/`.xz` seekable archives, `.qcow2` QEMU VM disk images, `.dwg` AutoCAD drawings, `.bson` typed binary documents, `.deb`/`.rpm` Linux packages, `.onnx` ML graphs, `.fbx` Autodesk 3D rigging, `.blend` Blender `DNA1` scenes, `.orc` Apache ORC, `.zst` Zstd seekable frames, `.ogg`/`.opus` Ogg audio, `.webp` RIFF images, `.class`/`.dex` JVM & Dalvik bytecode, `.mcap` ROS 2/Foxglove robotics, `.las` ASPRS LiDAR point clouds, `.ply` 3D Gaussian Splatting scenes, `.ktx2` WebGPU/XR mipmap textures, `.usdc` Pixar OpenUSD binary Crates, `.bam`/`.bcf` genomics alignments & variants, `.vcd` IEEE 1364 RTL simulation waveforms, `.macho`/`.dylib`/`.bundle` Mach-O Universal/64-bit, `.exe`/`.dll`/`.sys` PE32+/COFF, `.h5`/`.hdf5`/`.nc4` HDF5, `.nc`/`.cdf` NetCDF, `.pcap`/`.pcapng` network traces, `.exr` OpenEXR HDR, `.avro` Avro containers, `.mid`/`.midi` MIDI, `.npy` NumPy tensors, `.fits` astronomy, `.nii` NIfTI-1 neuroimaging, `.dcm` DICOM medical imaging, `.gds`/`.gds2` GDSII VLSI/photonics layouts, `.jpg`/`.jpeg` Exif, `.tar` OCI/WebDataset archives, `.parquet`, `.arrow`, `.zip`/`.usdz`, `.flac`, `.tiff` GeoTIFF, `.wasm`, `.elf`, `.gguf`, `.stl`, `.step`, `.mp4`, `.pdf`, `.sqlite`, `WAV`, `PPM`/`BMP`/`PNG`, `GLB`/`OBJ` 3D scenes, and `.safetensors` ML tensors) directly into `sys_world_media_spans` with seekable `WebDAV HTTP 206` `#bytes=start-end` citations:

- **Durable `JMS1\x01` NVMe Snapshots & `OpenIE Research TV` (`WAI-1`) Accessibility Seam:** Atomically persists packed `5 × 160 × u64` holograms and Merkle leaves via `BLAKE3`-verified `save_jms1_file` / `load_jms1_file` (`POST /api/v1/scholar/checkpoint`, `GET /api/v1/scholar/status`, `sys_morphic_status`), and ingests `WCAG 2.2 AA` / `EU Accessibility Act` / `EU AI Act Art. 50` multi-cut video (`15s/45s/90s/3min/9:16`), Audio Description (`AD`), and Braille HTML tracks (`seam = "openie_tv"`, `scholar.ingest_tv_seam`).
- **Three-Tier `MorphicFootprint`:** Reports `hologram_bytes` (`1,280 × subbasins`), `codebook_bytes`, and `materialized_leaf_bytes` (dereferenced only for winning sub-basins).
- **Non-Arbiter Epistemic Discipline (`non_arbiter = true`):** Opposing claims split or surface side-by-side (`ContradictionDipole` / `contradictions_surfaced`) without overwriting or adjudicating truth, and `truth.lock` retractions increment `retracted_count` without silent erasure.
- **Cross-Repo `scholar-jouledb-ppd/1` `COSE_Sign1` Signing, Verification & Golden Conformance (`POST /api/v1/scholar/{distinguish,verify}`, `GET /api/v1/scholar/conformance`, `POST /api/v1/ledger/ppd/verify`, SQL `MORPHIC VERIFY` & `SHOW SCHOLAR CONFORMANCE`, MCP `scholar.verify_receipt` & `ledger.verify_ppd_receipt`):** Signs and statelessly verifies Ed25519 RFC 9052 `COSE_Sign1` receipts against `verifying_key_hex`, returning strictly segregated joule channels (`measured_j ⊥ reported_j ⊥ est_j ⊥ unmetered`) and `"Signed Provenance · Self-Checked"`.
- **5th-Sort `WorldCommit` Morphic Branching & Merge:** Content-addressed morphic claims branch lazily on `FORK WORLD`, remain isolated inside child worlds (`MORPHIC INGEST ... IN WORLD <w>`), and merge commutatively via non-arbiter set union (`morphic_states_merged`, `morphic_root_after`) on `MERGE WORLD`.
