# Smriti (স্মৃতি) — AI-Driven Image Search: Plan, Design and Architecture (Rust + Tauri)

Status: design adopted, nothing built yet. Date: 2026-12-07.

Sources:

- The four notes in `Obsidian Vault/Articles/AI/AI based Image Search` (Embedding and Searching
  Procedure, Technical Blueprint, Engineering Review, Multi-Modal Retrieval Engine article).
- The Python implementation in `OneDrive/ChatGPT/AI_Projects/ai_driven_image_search`
  (LangGraph + ChromaDB + Streamlit). What its code showed beyond the notes is in section 2a.
- A survey of current models, APIs and architectures in
  `reports/AI image search models and designs.md`. Section 11 summarises what it changed here.

No model figure in this document has been measured on the target laptop. Sizes, speeds and
"fits in 4 GB" statements are arithmetic from published numbers until Phase 0 measures them.

Fixed requirements:

- **Rust + Tauri 2.** All logic, inference, storage and network calls are in Rust.
- **One index per folder.** The user selects a folder; each folder has its own database, vectors
  and thumbnails, and search runs within the selected folder or folders.
- **Windows first, macOS later.** Nothing outside a small platform module may be Windows-only.
- **English and Bengali queries.**
- **Local by default, API by setting** (section 9a). Every model runs inside the app, with no
  Ollama, LM Studio or other local server, as in Dobhashi (`D:\MHossain\AutoDubbing`). The API
  engines are Anthropic, Google Gemini and OpenAI only. Settings choose the engine per role, and
  every default is local.
- **Each and every local model runs on the GPU and on the CPU.** The CPU path is mandatory for
  every model, so the app works on a PC with no graphics card. The GPU path is required too:
  where a model gives wrong output on the GPU, another file variant or provider is found for
  it, and an exception is recorded in `models.toml`, with its reason, only when that search
  has failed. The start-up self-test decides per model which path is used on a given PC.
- **Graphics use is automatic.** At start-up the app checks whether a graphics card is present
  and usable. Settings → Processor → Graphics use is Auto by default: the card when one was
  found, the CPU when not. The user can set it to Off.
- **The window opens maximized.**
- **Folders of about 50,000 photos** (about 350,000 indexed items) are the design size.
- **Public freeware.** Distributed free of charge by KorpusTech at korpustech.com/tools, like
  Shruti and Dobhashi: closed source, run on other people's PCs. No AGPL, GPL or non-commercial
  component may ship, even as a fallback; the app must work with any graphics card or none.
- **HEIC is supported** from the first version, with JPEG, PNG, BMP and WebP.

---

## 1. What is being built

A local-first desktop app in which each selected folder gets its own index, and which answers two
kinds of query, in English or Bengali, within the selected folder or folders:

- **Search by text** — type "blue sedan", get matching images with the matching region boxed.
- **Search by image** — drop in a picture, get the same object, near-duplicates, or similar scenes.

Each photo is indexed with three kinds of evidence:

| Signal | Model | Covers | Used for |
|---|---|---|---|
| Joint image-text embedding | SigLIP 2 | whole image and each detected object | text search (primary); "similar scene" in image search |
| Instance embedding | DINOv2 | whole image and each detected object | "same object / near-duplicate" in image search |
| Text | Florence-2 caption and OCR, detector class names, file name, EXIF place and date | whole image | caption embedding list, keyword search, filters |

Ranked lists are collapsed to one entry per photo and then fused. Nothing leaves the machine;
the only network use is the model download, unless an API engine is chosen in Settings (section 9a).

### What carries over from the notes

| Concept | Kept as |
|---|---|
| Whole image + per-object items, ids `hash::full`, `hash::obj::<i>` | Same item model |
| Guard → EXIF → embed whole → detect → embed objects → finalize | Same stages, as a channel pipeline instead of LangGraph |
| Image catalog as system of record (file hash, pHash, pipeline version, status) | SQLite `assets` table |
| DINOv2 visual embeddings, top-M query crops, Objects Only mode | Search by image |
| Captions embedded with BGE, query rewrites, keyword bag | One of the text-search lists |
| Reciprocal Rank Fusion, k = 60, collapse per file | Default fusion |
| Open-vocabulary localisation of text matches, "why it matched", thumbnails | Same |

### What changes, and why

| Notes (Python) | This design | Reason |
|---|---|---|
| Text search goes only through captions | SigLIP 2 joint embedding is the primary text signal; captions are a second list | What every current photo-search app does; text search works as soon as pass 1 finishes |
| Every object crop is captioned by the VLM | Only whole images are captioned; crops get a SigLIP 2 vector and their class name | About 7 crops per image made captioning most of the indexing time |
| Search by image: caption the query, rewrite it with an LLM, embed the text | SigLIP 2 image-to-image supplies the semantic signal | No VLM or LLM call at query time; deterministic |
| PyTorch + transformers | ONNX Runtime via the `ort` crate | No Python runtime to ship |
| ChromaDB | SQLite + in-process exact vector index | One file, transactions, keyword search, SQL filters |
| `dinov2-giant` (1536-d) | `dinov2-base` (768-d) | The RTX 3050 Ti has 4 GB VRAM |
| Moondream2 for caption + detect | Florence-2-base for caption, OCR and grounding | ~0.23 B params with ready ONNX files; Moondream 2 does not fit beside the other models, Moondream 3 needs ~10 GB |
| Gemma-3-4b query rewriting | Rule-based rewrites by default; a language-model engine is optional (section 9a) | The Python rewrites were questions and non-deterministic; an LLM cannot share the 4 GB of VRAM with the encoders, so the in-app one runs on the CPU |
| Ultralytics YOLO | RF-DETR Small (Apache 2.0) | All Ultralytics weights are AGPL-3.0; RF-DETR-S is permissive and reports higher COCO accuracy |
| Lists fused item by item | Each list collapsed to one entry per photo first | A photo with many detected objects otherwise collects extra votes |
| EXIF computed and discarded | Date, camera and place are SQL filters at query time | Standard in photo search; narrows results exactly |
| Blueprint formula `1 / (rank_img + rank_txt)` | `Σ 1 / (k + rank)` | The Blueprint formula is inverted |

---

## 2. Machine and toolchain (checked)

| Item | Found | Note |
|---|---|---|
| GPU | RTX 3050 Ti Laptop, 4 GB VRAM | Drives every model-size decision below |
| CPU / RAM | i7-11800H (8c/16t), 32 GB | Enough for CPU decode, thumbnails, text embedding |
| Rust | 1.99.1 stable, MSVC target | OK |
| Visual Studio | Community 2026 | MSVC linker present |
| Node / npm | 26.13 / 11.20 | OK for the frontend |
| Tauri CLI | not installed | `cargo install tauri-cli` |
| CMake | not installed | Only needed if llama.cpp or usearch is added later |
| CUDA toolkit | `CUDA_PATH` not set | Not needed: the Phase 0 comparison ran with CUDA 12.9 and cuDNN 9.9 DLLs placed in `third_party/ort-cuda/bin`, no install |

---

## 2a. What the Python source showed beyond the notes

Reading the code (not just the article) surfaced behaviour the notes do not mention, and several
places where the code and the notes disagree. Each one changes something in this design.

**Behaviour to carry over**

| Found in source | Where | Effect on this design |
|---|---|---|
| Near-duplicate guard: a new image whose pHash is within Hamming distance 3 of an indexed one is recorded as `status = alias` with `canonical_of`, and is not embedded | `guard_reindex_node.py` | Added to the guard stage and the schema (`assets.canonical_asset_id`). Unlike the Python app, alias files stay reachable: results list every path of the canonical asset and its aliases |
| pHash recipe: EXIF-transpose, alpha composited on white, 32×32 Lanczos grayscale, DCT-II, top-left 8×8, threshold at the median of the AC terms | `phash_computer.py` | Implemented the same way so the threshold of 3 keeps its meaning |
| DINOv2 input is 518×518 and the embedding is the CLS token, L2-normalised | `embedding_generator.py` | Preprocessing is part of the model profile. 518 px costs roughly 5× the compute of 224 px, so resolution is measured in Phase 0 rather than assumed |
| "Objects Only" search mode: detections are shown, the user picks one crop, and that crop becomes the whole query | `web_app.py` | Search by image has two explicit modes, Whole Scene and Objects Only (section 8) |
| EXIF fields kept: original datetime, camera make and model, GPS lat/lon/alt, orientation | `load_exif_node.py` | Same fields in `assets`; GPS storage gets an opt-out setting, as `dox/image_embedding_indexing.md` suggests |
| Step-by-step progress callback during a search (5 steps for image, 8 for text) | both search modules | Search commands stream stage events to the UI |
| Experiments already made with SigLIP 2 (`so400m-patch14-384`) and BLIP-large captions | `siglip_embedding_generator.py`, `blip_caption_generator.py` | SigLIP 2 is now the primary text-search signal (section 3); the captioner stays swappable |

**Places where code and notes disagree, or the code has a defect**

| Finding | Consequence in Python app | Rust design |
|---|---|---|
| `_sanitize_metadata` drops every list, tuple and dict before writing to Chroma, so `bbox_abs`, `bbox_rel` and `exif` are never stored | Search-by-image can never draw the matched object's box; EXIF is computed and then lost | Boxes and EXIF are typed columns |
| EXIF orientation is applied for pHash only; detection, captioning and embedding read the un-rotated pixels | Portrait phone photos are embedded sideways, boxes are in the wrong frame | Orientation is applied once at decode; everything downstream uses display coordinates |
| Text search calls `search_similar_text(emb)` with its defaults (top 5, threshold 0.63), not the documented N = 100 | Each query list has at most 5 hits, so RRF has almost nothing to fuse | N per list is an explicit parameter passed on every call |
| One threshold, 0.63, is used for both DINOv2 and BGE similarities | Tuned by feel for `dinov2-giant` and `bge-large` | Thresholds belong to the model profile and are calibrated on the gold set; the default is rank cut-off only, no score threshold |
| Visual fusion adds `1/(k + best_rank)` once per list an item appears in, where the article says once per item | Items found by several query crops are counted several times | One documented rule: every ranked list is collapsed to one entry per asset before fusion, so no photo is counted twice in a list |
| `pipeline_version` is hashed from hard-coded strings, and says `yolov8x` while `yolov8n` is loaded | Swapping a model does not invalidate the index | The fingerprint is computed from the model manifest (file hashes + preprocessing parameters) |
| Query rewriting asks Gemma for "questions", forces a trailing `?`, and for image search samples at temperature 0.7 | Rewrites look like "What is a double helix?", which matches captions poorly; the same image can give different results on each run | Rewrites are caption-style phrases and deterministic |
| BGE is called without the query instruction | Fine for caption-to-caption, weaker for short typed queries | Instruction prefix on typed queries when they are matched against captions |
| Moondream `detect` returns boxes without scores; box area stands in for confidence, and the whole sentence is passed as the object name | Largest box wins regardless of fit | `Grounder` returns boxes without pretending to a score; phrase grounding receives the sentence and returns boxes per phrase |
| Catalog row is written only at the end, Chroma writes happen before it, one image at a time, with `gc.collect()` and `empty_cache()` after every call | A crash leaves orphan vectors; throughput is low | Single transactional writer, batching |
| `search_by_text` returns `[]` on empty paths but a tuple on success | The Streamlit tab raises on a query with no hits | Typed result struct |

The existing Python index holds 5 images and 38 items (about 7 objects per image with `yolov8n` at
confidence 0.25), with 1536-d visual and 1024-d text vectors. That is a smoke test, not an
evaluation set, so no retrieval-quality numbers exist yet for any configuration.

---

## 3. System architecture

```mermaid
flowchart LR
  subgraph UI["Frontend (WebView: React + TypeScript)"]
    Lib[Library / Indexing]
    SImg[Search by Image]
    STxt[Search by Text]
    Set[Settings / Models]
  end

  subgraph Shell["src-tauri (commands, events, app state)"]
    Cmd[Commands]
    Ev[Progress channels]
  end

  subgraph Core["Rust core (Cargo workspace)"]
    Pipe[pipeline: indexing + search orchestration]
    Inf[inference: model actor on ort]
    Store[store: SQLite + vector index]
    Dom[core: types, config, fusion]
  end

  Models[(ONNX models\napp data dir)]
  DB[(index.db + thumbs/)]
  Imgs[/User image folders/]

  UI <--> Shell
  Shell --> Pipe
  Pipe --> Inf
  Pipe --> Store
  Pipe --> Dom
  Inf --> Models
  Store --> DB
  Pipe --> Imgs
```

### Workspace layout

```
ai_driven_image_search/
├─ Cargo.toml                 # workspace
├─ crates/
│  ├─ core/                   # pure: domain types, config, fusion, collapse, query parsing
│  ├─ platform/               # what differs by OS: data folder, system codecs, graphics cards, key storage
│  ├─ inference/              # ort sessions, pre/post-processing, model registry + download
│  ├─ search/                 # search by text and by image over one or several folder indexes
│  ├─ providers/              # engine registry, settings routing, Anthropic / Gemini / OpenAI clients, keys
│  ├─ store/                  # SQLite schema/migrations, vector index, thumbnails
│  ├─ pipeline/               # indexing stages, search-by-image, search-by-text
│  └─ cli/                    # headless: index, search, eval, bench
├─ eval/                      # gold set: queries and relevance labels
├─ src-tauri/                 # Tauri 2 app: commands, events, state, capabilities
├─ ui/                        # Vite + React + TS
└─ docs/
```

Rules that keep this maintainable:

- `core` has no I/O and no model code. All ranking logic lives there and is unit-tested with plain data.
- `pipeline` depends on **traits**, not on concrete models or the concrete store.
- `src-tauri` is thin: argument parsing, state, events. The `cli` crate exercises the same
  pipeline, so retrieval quality can be measured without the UI.

### Model abstraction

```rust
pub trait Detector        { fn detect(&self, imgs: &[RgbImage]) -> Result<Vec<Vec<Detection>>>; }
pub trait InstanceEncoder { fn dim(&self) -> usize; fn embed(&self, imgs: &[RgbImage]) -> Result<Vec<Vec<f32>>>; }
pub trait JointEncoder    { fn dim(&self) -> usize;
                            fn embed_images(&self, imgs: &[RgbImage]) -> Result<Vec<Vec<f32>>>;
                            fn embed_text(&self, queries: &[&str]) -> Result<Vec<Vec<f32>>>; }
pub trait TextEncoder     { fn dim(&self) -> usize;
                            fn embed_passages(&self, t: &[&str]) -> Result<Vec<Vec<f32>>>;
                            fn embed_query(&self, t: &str) -> Result<Vec<f32>>; }
pub trait Describer       { fn describe(&self, img: &RgbImage) -> EngineResult<Described>; }
                            // Described { caption, text, provenance, usage }
pub trait Grounder        { fn ground(&self, img: &RgbImage, phrase: &str) -> EngineResult<Grounded>; }
pub trait QueryRewriter   { fn understand(&self, query: &str) -> EngineResult<Understood>; }
                            // ParsedQuery { visual_query, rewrites, sub_queries, after, before, place, kind }
pub trait Reranker        { fn rerank(&self, query: &str, thumbs: &[RgbImage]) -> EngineResult<Reranked>; }
```

The last four are as built in Phase 3 (`crates/core/src/roles.rs`). Every result carries its
provenance (engine and model) and what the request used; an error carries a kind (no key, bad
key, rate limited, unreachable, declined, not confirmed, and so on) that decides whether the
call is tried again, the job pauses, or, at search time, the local result is shown.

- All embeddings are L2-normalised at the encoder boundary, so similarity is a dot product everywhere.
- `JointEncoder::embed_text` owns the SigLIP 2 text recipe: lowercase the query (worth +3.7 recall@1
  in one independent test) and pad to the fixed token length the model was trained with. The exact
  recipe is confirmed by a parity test against the Python reference.
- `TextEncoder` keeps `embed_query` and `embed_passages` separate because some encoders need a
  query instruction (BGE v1.5 does, BGE-M3 does not); the profile says which.
- `Describer` and `Grounder` are separate traits served by the same Florence-2 sessions. The same
  two traits are what an API vision model implements (section 9a).
- There is one trait per role, whoever serves it. An API embedding space implements the same
  `JointEncoder` or `TextEncoder` trait as the local model; there are no separate "embedder"
  traits for APIs.
- The traits are blocking. Local calls run on the inference actor's thread and API calls on a
  small worker pool, so nothing blocks the UI thread.

### Model profile

A **profile** fixes the models, their preprocessing (input resolution, crop policy) and therefore
the vector dimensions. `pipeline_version` is a hash of the profile's model manifest (model file
hashes plus preprocessing parameters), never a hand-typed string. Each vector space records the
model that produced it, so changing one model re-embeds only that space.

| Role | Default (4 GB VRAM) | Licence | Alternatives |
|---|---|---|---|
| Detector | RF-DETR Small, **FP32 file** (115 MB; Phase 0 found the FP16 file fails on DirectML) | Apache 2.0 | D-FINE-S (Apache 2.0) if RF-DETR misbehaves under ONNX Runtime. No YOLO model: Ultralytics weights are AGPL-3.0 and cannot ship in closed-source freeware |
| Joint encoder | SigLIP 2 So400m/16, 256 px, 1152-d | Apache 2.0 | SigLIP 2 B/16-256 (768-d) if So400m is too slow or too large on this GPU; it scores 7 points lower on a multilingual benchmark and 2 lower on English |
| Instance encoder | DINOv2-base, 768-d | Apache 2.0 | DINOv3 ViT-B (58.5 vs 51.0 mAP on Oxford-Hard) once its custom gated licence has been read and accepted |
| Describer + grounder | Florence-2-base (caption, OCR, phrase grounding) | MIT | Florence-2-large; the optional in-app language model (section 9a) |
| Caption text encoder | BGE-M3, 1024-d, multilingual, on CPU | MIT | Qwen3-Embedding-0.6B (Apache 2.0); bge-base-en-v1.5 for an English-only profile |
| Query rewriter | rule-based | — | the optional in-app language model (Gemma 3 4B, ONNX, on CPU; 15 to 20 s per query in Phase 0) |
| Bengali query translator | opus-mt-bn-en, 8-bit, on CPU (36 ms per query in Phase 0; 12 to 28 ms as built in Phase 5b) | Apache 2.0 | IndicTrans2 distilled (MIT); the in-app language model; an API |
| Bengali text reader | PP-OCRv5 mobile detector + EasyOCR Bengali recogniser, on the CPU or on DirectML with fixed widths | Apache 2.0 | an API describer; Tesseract `ben` (Apache 2.0, C++ library) |

Excluded by the freeware requirement: all Ultralytics YOLO models (AGPL-3.0), DEIMv2 (non-commercial), the RF-DETR sizes outside Nano/Small/Medium/Large (Roboflow PML
licence), YOLOv9/v10/v12/v13 and YOLOE/YOLO-World (GPL or AGPL), Jina embedding models (CC BY-NC).

### English and Bengali

- **SigLIP 2** was trained on 109 languages, so a Bengali query is matched against pixels directly,
  with no translation step. The larger So400m model is the default because the gap to B/16 is
  mostly on non-English queries. Per-language results for Bengali were not found in the research,
  so Phase 0 compares the two sizes on Bengali queries before the default is fixed.
  Measured in Phase 0 (seven queries in each language against 38 images, so a direction and
  not a score): So400m put the right image first for 6 of 7 English queries and 4 of 7 Bengali
  ones; B/16 for 4 of 7 and 2 of 7. So400m stays the default. Bengali is weaker than English on
  both, with small winning margins, and one plain Bengali query failed outright on both.
- **English version of a Bengali query.** Phase 0 showed this is needed for good Bengali
  results, not a refinement. When query understanding runs through a language model
  (the in-app one or an API), a Bengali query also gets an English version, and both are
  searched and fused. The all-local default gets it from a small translation model:
  opus-mt-bn-en (Marian, Apache 2.0, 152 MB as 8-bit ONNX), which Phase 0 part B ran from Rust
  at a median of 36 ms per query on the CPU. It got 14 of 20 short queries right and lost a
  word in 5. On the 38-image set (32 queries) the top result was right for 24 Bengali queries,
  27 with the opus-mt translation and 32 with Gemma's. The Bengali original is still searched
  beside its English version, but not with equal weight: equal-weight reciprocal rank fusion
  of the two rankings gave 26, worse than either translation alone, because a Bengali
  ranking that fails badly pulls a good English one down. The English ranking therefore
  carries the larger weight (or the two are joined by the higher score for each photo, which
  did not lose anything); the weight is set on the gold set. The query text is lowercased
  and its closing punctuation removed before SigLIP 2 sees it, because a final full stop
  alone moved a target from rank 1 to rank 6. Gemma 3 4B translated better (32 of 32 against
  27) at 1.2 to 3.1 s per query on DirectML, 3 to 5 s on the CPU; IndicTrans2 (MIT, about 260 MB) is the upgrade if the gold set shows
  the misses matter, at the cost of porting its preprocessing.
- **BGE-M3** embeds Bengali and English into one space (it has the strongest Bengali retrieval
  evidence found), so a Bengali query can match an English caption. Phase 0 confirmed the
  direction on a small sample: four Bengali scene descriptions each found the right English
  caption with a wide margin, where SigLIP 2 B/16 had failed. It was weak when the Bengali
  query named one small detail inside a long caption; the English wording of the same query
  found it. So captions through BGE-M3 are the main Bengali route once pass 2 has reached a
  photo, and the English version of a Bengali query covers the detail case.
- **Captions are written in English** by Florence-2. An API describer can be asked for Bengali
  as well.
- **Text inside images:** Florence-2 reads English text well and does not read Bengali (Phase
  0: Bengali lines came out as meaningless Devanagari, the English line beside them correctly).
  Bengali text is read by a dedicated local pair found in Phase 0 part B: the PP-OCRv5 mobile
  text detector (4.8 MB) and EasyOCR's Bengali recogniser (215 MB as ONNX, also reads Latin
  letters and both sets of digits), both Apache 2.0. On rendered test images it read every
  word of ten lines and 7 lines exactly, at 0.3 to 0.4 s per line on the CPU, so it runs only
  on photos the image-type filter marks as containing text. The Rust port gives the same
  text on the CPU and on DirectML. On DirectML the recogniser is loaded for a few fixed
  widths (256, 512, 1024) and each line is padded to the next one: 25 to 94 ms a line,
  against no gain at all when the width is left free. The CPU keeps the free-width session.
  A region is stored only above a confidence cut-off and a minimum height, because icons,
  other scripts and tiny text otherwise come back as stray characters. On real screenshots
  it reads body text well and heavy display type badly; on real photos of Bengali signs it
  returned about half the words exactly (clean printed lettering yes; stencilled, painted, curved or
  small text no), so for those photos Bengali text needs an API describer and the UI says so. The
  in-app language model is not a route: in Phase 0 its image input took about 19 s per photo
  and misread words on a Bengali sign that the dedicated reader got right.
- **Keyword search:** the FTS5 tokenizer has to keep Bengali words intact (vowel signs and
  conjuncts). Phase 0 result: the default `unicode61` does not. It breaks words at every vowel
  sign, so কাল, কালো and কুল become the same token. With the mark categories added
  (`unicode61 categories 'L* N* Co Mn Mc'`) words stay whole, and Bengali query words are sent
  as prefix queries so that সৈকত finds সৈকতে. `trigram` also works and finds parts of compounds,
  at the cost of a larger index; it is kept as an option.
- **Query parsing** normalises Bengali digits (০–৯) and recognises Bengali month names; place
  names are matched through GeoNames alternate names, which include Bengali.
- The user interface is in English; Bengali is supported as input and in displayed text.

**GPU phasing.** The models are never all loaded at once:

| Phase | Loaded on GPU | Estimated VRAM |
|---|---|---|
| Indexing pass 1 | detector, SigLIP 2 So400m image tower, DINOv2 | ~1.5 to 2.5 GB depending on FP16 |
| Indexing pass 2 | Florence-2 image encoder on the GPU; its encoder and decoder on the CPU | under 1 GB |
| Search | SigLIP 2 text tower (image tower and DINOv2 for image queries); Florence-2 loaded on demand for grounding | ~1 to 2.5 GB |

The caption text encoder runs on CPU throughout. Phase 0 also measures the SigLIP 2 text tower
on the CPU: a query is one short text, and if it takes well under a second there, the text tower
stays on the CPU and a search never has to swap models on the GPU while indexing is running.

### Inference runtime

- **Engine:** ONNX Runtime through `ort`, pinned to `=2.0.0-rc.15` (there is still no stable 2.0,
  and each release candidate since rc.11 has had breaking changes). Linked with `load-dynamic` so
  the app chooses the ONNX Runtime library at startup.
- **Execution provider:** probed at startup in order DirectML → CPU (CUDA first only if Phase 0
  makes it the default), with `.error_on_failure()` so a provider that fails to register is
  reported instead of silently falling back to CPU; the result is saved. The ONNX Runtime DLL is
  loaded by its full path from the app's own folder: Windows keeps an older `onnxruntime.dll` in
  System32, and loading by name picks that one up and crashes (seen in Dobhashi's tests).
  DirectML and CUDA are separate builds of ONNX Runtime, so comparing them means two builds. The CUDA build needs the CUDA and
  cuDNN libraries beside it (2.4 GB with CUDA 12.9 and cuDNN 9.9, as tested), a multi-gigabyte download for every PC. DirectML needs no
  install and works on any graphics card, but Microsoft has moved it to "sustained engineering"
  (Windows ML labels it legacy). Dobhashi already ships DirectML on this laptop (Microsoft's
  ONNX Runtime 1.24.4 DirectML build, DLLs beside the exe): several models ran 8 to 16 times
  faster than on the CPU with the same output, two small ones ran slower, and Gemma gave wrong
  output. Phase 0 then ran all three providers over every model. DirectML is the GPU provider:
  CUDA (tested with CUDA 12.9 and cuDNN 9.9 libraries beside Microsoft's GPU build, no system
  install) was correct everywhere but no faster for pass 1, NVIDIA-only, and 2.4 GB of DLLs
  against 30 MB. Every default model is correct on DirectML once the merged decoder files
  (Florence-2, the translation model) are given to it as two files, first step and cached
  step, because DirectML runs the cached branch of a merged file wrongly. The CPU keeps using
  the merged or 8-bit files. A working GPU path is not always the faster one: the
  step-by-step decoders are as fast on the CPU, so with Graphics use on Auto the app picks
  GPU or CPU per model from the start-up self-test and a short timing. The app ships DirectML only
  (decided 2026-12-08): no CUDA build and no optional NVIDIA pack. The optional Gemma model's decoder
  gives no output on DirectML as downloaded, because DirectML computes its
  `GroupQueryAttention` operator wrongly. Its GPU path is a rewritten graph with that operator
  spelt out in plain operators (`spikes/py/rewrite_gqa.py --static`), which needs three things
  from the runtime: a cache of fixed size, one throw-away single-token run after loading
  (DirectML keeps its fast path for the shapes of a session's first run), and the cache kept
  on the card between steps. The GPU file is the `q4f16` variant (99 to 135 ms per token, about
  twice the CPU's speed), whose residual stream must also be kept in float32
  (`spikes/py/residual_f32.py`), because in float16 it overflows on DirectML; the CPU keeps
  the `q4` file. So the GPU rule has no exception. On a 4 GB card Gemma's decoder
  (2.6 to 3.0 GB) and image encoder (1.9 GB) cannot be loaded together, so they take turns:
  the image encoder runs first and its session is closed before the decoder is loaded. Only
  the image tokens (2.6 MB a photo) pass between them. The peak is then 3.0 GB. If the decoder
  is already loaded when a photo comes, it is closed and loaded again around the image
  encoder's turn: 9 to 11 s for the swap, measured in one run, against 28 to 37 s for the image
  encoder on the CPU. Image tokens are kept, so a photo is encoded once. The swap is halved
  by loading the decoder as two graph files over the same weights (`spikes/py/split_decoder.py`,
  cut after layer 24) and closing only the last one for a photo: 4.5 to 6.5 s, peak 3.5 GB.
  The decoder's first load (about 5 s) is bound by its 2.4 GB of weights and was not shortened.
  The image encoder's GPU file is also a rewritten graph (`spikes/py/rewrite_mha.py`, attention
  in plain operators worked through in 16 chunks): 1.0 GB of the card instead of 1.9 GB at the
  same speed, which brings the peak of a photo turn down to 2.9 GB. Settings → Processor can turn the
  graphics card off.
- **Platforms:** Windows first. The execution-provider probe, credential storage, file paths and
  installer live in one platform module. On macOS (later) the probe order becomes CoreML → CPU,
  keys go to the Keychain through the same `keyring` crate, and the bundle is a notarised `.dmg`.
  No Windows-only API (WIC, DirectML-specific code, registry) is used outside that module, and the
  workspace is kept compiling for macOS from the start.
- **Model code:** own thin pre- and post-processing on raw `ort` for the six models used, with
  `tokenizers` for text. The `usls` crate (MIT) implements most of them and is used as reference
  code, not as a dependency: its last crates.io release (0.2.0-alpha.3, February 2026) is on an
  older `ort` release candidate, its git main pins `=2.0.0-rc.13`, and two `ort` versions cannot be
  linked into one binary.
- **Parity tests:** every hand-written preprocessing path is checked against the Python reference
  output for the same image, and FP16 output against FP32.
- **FP16 or FP32 is chosen per model, not globally.** Phase 0 result on DirectML: DINOv2 and the
  SigLIP 2 B/16 towers are correct in FP16 (cosine 0.9999 or better against CPU FP32) and about
  twice as fast. RF-DETR Small in FP16 either fails to load or loads and returns wrong boxes
  with no error, so the detector ships in FP32. `models.toml` records the precision per model.
- **Self-test against stored reference outputs.** Because a model can run fast and be wrong
  without raising an error, each model is run once on a small built-in image when it is first
  used on a PC (and again after a driver or runtime change), and its output is compared with a
  reference output shipped in the manifest. On a mismatch that model falls back to its FP32
  file, then to the CPU, and the Engines screen says which one is in use.
- **Session settings found in Phase 0.** Every DirectML session uses fixed input shapes and the
  full graph optimisation level: at lower levels the So400m text tower ran without error but
  returned a different vector (cosine 0.98 against the CPU). Model files load in 1 to 4 s once
  read, but the first read of the 1.4 GB So400m text tower took 45 to 58 s from a hard disk,
  so the text tower starts loading in the background when the app starts, and the search box
  shows that it is getting ready.
- **Model files:** downloaded from inside the app (on first run, and from Settings → Models on
  this PC) into the app data directory, each pinned to a commit and verified by SHA-256, listed
  in a `models.toml` manifest; a stopped download continues. Never bundled into the installer (NSIS caps at ~2 GB).

### The inference actor

As built in Phase 2 there are two such threads, each the only owner of its sessions: one for
the three picture models, one for the query encoder. The query encoder runs on the processor
(Phase 0: its DirectML session is slower and takes card memory the picture models need), so a
text query never waits behind a picture being indexed on the card. Each thread has a search
queue, always served first, and a bounded indexing queue. A model is loaded at first use and
checked once per PC and device against a bundled reference output (`selftest.json`, cosine
≥ 0.998); a model that fails on the card runs on the processor, and the result is remembered.

The design as first drawn, with one thread:

All GPU sessions are owned by **one dedicated thread**. Other code sends it jobs over a channel:

```mermaid
flowchart LR
  S[Search request] -->|high priority| Q{{Job queue}}
  I[Indexing batches] -->|low priority| Q
  Q --> A[Inference actor\nowns all ort sessions]
  A --> R[oneshot reply]
```

- One GPU, one owner: no session contention, predictable VRAM.
- Two priority levels: an interactive search is served between indexing batches, so the UI stays
  responsive while a large folder is being indexed.
- The actor applies the GPU phasing above: it loads and unloads sessions as the workload changes.

---

## 4. Data model

There is no global library. Each selected folder is an independent index:

```
<app data>/
├─ app.db                         # folder registry, usage ledger
├─ settings.json                  # engine per role, spending limit, processor (section 9a)
└─ indexes/<folder-id>/
   ├─ index.db                    # everything known about that folder's images (WAL mode)
   ├─ thumbs/<hash[0..2]>/<hash>.jpg
   └─ cache/*.vec                 # vector matrices, memory-mapped; rebuilt from index.db if missing
```

- Adding a folder creates its index; removing a folder deletes the directory and nothing else.
- A folder is indexed recursively. Adding a folder that lies inside, or contains, an already
  added folder is refused with a pointer to the existing one, so no image has two indexes.
- Each index records its own model profile. Folders can be indexed with different profiles or
  engines; changing a profile re-embeds only that folder.
- File paths are stored relative to the folder, so a moved or re-lettered drive only needs the
  folder's path updated in `app.db`.
- Duplicates are detected within a folder, not across folders.
- By default indexes live in the app data directory, which works for read-only and network
  folders. Storing an index inside its folder (so it travels with an external drive) is a later option.

```sql
-- app.db
CREATE TABLE folders (
  id TEXT PRIMARY KEY,                     -- random id, names the index directory
  path TEXT UNIQUE NOT NULL, display_name TEXT, added_at INTEGER,
  profile TEXT NOT NULL,                   -- model profile this folder is indexed with
  cloud_opt_in INTEGER NOT NULL DEFAULT 0,
  last_indexed_at INTEGER, missing INTEGER DEFAULT 0
);

-- index.db (one per folder) --------------------------------------------------

-- content, keyed by hash: one row per distinct image, however many copies exist on disk
CREATE TABLE assets (
  id INTEGER PRIMARY KEY,
  file_hash TEXT UNIQUE NOT NULL,          -- BLAKE3
  phash INTEGER,                           -- 64-bit perceptual hash
  width INTEGER, height INTEGER, orientation INTEGER,
  taken_at INTEGER, camera_make TEXT, camera_model TEXT,          -- EXIF
  gps_lat REAL, gps_lon REAL, gps_alt REAL,
  place_city TEXT, place_region TEXT, place_country TEXT,         -- offline reverse geocoding
  canonical_asset_id INTEGER REFERENCES assets(id),   -- set = near-duplicate alias, not embedded
  caption TEXT, ocr_text TEXT, classes TEXT,          -- classes = distinct detector labels
  tags TEXT,                                          -- from an API describer, if any
  kind TEXT, kind_margin REAL,                        -- photo | screenshot | document | graphic (7a)
  event_id INTEGER REFERENCES events(id),             -- section 7a
  cap_vec BLOB,                                       -- caption embedding, float16
  text_model TEXT,                                    -- which model wrote caption / ocr
  visual_status TEXT NOT NULL DEFAULT 'pending',      -- pending | done | alias | error
  text_status   TEXT NOT NULL DEFAULT 'pending',
  pipeline_version TEXT, error TEXT, indexed_at INTEGER
);
CREATE INDEX assets_taken ON assets(taken_at);
CREATE INDEX assets_place ON assets(place_country, place_region, place_city);

-- locations on disk: moving or copying a file never re-embeds
CREATE TABLE files (
  id INTEGER PRIMARY KEY,
  rel_path TEXT UNIQUE NOT NULL, size INTEGER, mtime INTEGER,   -- relative to the folder
  asset_id INTEGER REFERENCES assets(id), missing INTEGER DEFAULT 0
);

-- visual units: the whole image (obj_idx = -1) and each detected object
CREATE TABLE items (
  id INTEGER PRIMARY KEY, asset_id INTEGER REFERENCES assets(id) ON DELETE CASCADE,
  obj_idx INTEGER NOT NULL,                -- -1 = whole_image
  class_name TEXT NOT NULL,                -- 'whole_image' or detector class
  det_conf REAL,
  x1 REAL, y1 REAL, x2 REAL, y2 REAL,      -- bbox, relative 0..1
  sem_vec BLOB,                            -- SigLIP 2, float32, L2-normalised
  inst_vec BLOB,                           -- DINOv2, float32, L2-normalised
  UNIQUE(asset_id, obj_idx)
);

CREATE VIRTUAL TABLE assets_fts USING fts5(caption, ocr_text, classes, tags, file_name, place,
    tokenize="unicode61 categories 'L* N* Co Mn Mc'");

-- vectors of optional API embedding spaces (section 9a); the local spaces use the columns above
CREATE TABLE extra_vecs (
  space TEXT NOT NULL REFERENCES spaces(name),
  owner_id INTEGER NOT NULL,               -- assets.id (as built in Phase 6: one vector per picture in both kinds of space)
  vec BLOB NOT NULL, PRIMARY KEY (space, owner_id)
);
CREATE TABLE spaces (name TEXT PRIMARY KEY, model TEXT, dim INTEGER, preprocessing TEXT);
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);   -- schema version, active profile
```

Design points:

- **Assets vs files** handles exact duplicates: byte-identical copies share one asset by construction.
- **`canonical_asset_id`** keeps the Python guard's alias idea for near-duplicates (pHash Hamming
  distance ≤ 3). An alias asset has no items of its own; a hit on the canonical asset also lists
  the alias files.
- **Text lives on the asset**, because only whole images are captioned and read for text.
- **Relative bounding boxes** only; absolute pixels are derived from width/height when drawing.
- **`assets_fts`** gives exact keyword search over caption, OCR text, object classes, file name and
  place. User input is sanitised before it reaches FTS5 so it cannot inject query operators.
- **`spaces`** records which model and preprocessing produced each vector column.
- **Vector precision.** Vectors are f16 everywhere: in `index.db`, which is the source of truth,
  and in the memory-mapped cache files search reads. Phase 0 found no recall loss from f16, and
  it halves both.
- **GPS storage** has an opt-out setting. Reverse geocoding is offline, from a bundled GeoNames table.
- **Thumbnails** are 512 px on the long edge, stored in the folder's index directory, outside the DB.

### Vector index

```rust
pub trait VectorIndex {
    fn len(&self) -> usize;
    /// The k best rows whose asset is in `allowed`. Hit { item_id, asset_id, obj_idx, score }
    fn search(&self, query: &[f32], k: usize, allowed: Option<&RoaringBitmap>) -> Vec<Hit>;
}
```

As built in Phase 2 (`crates/store/src/vectors.rs`): the trait only reads. Writing goes through
the database first and then to the cache file, and a deleted file is not removed from the
cache: its asset is simply absent from the `allowed` set of present assets.

Each folder has three spaces, each one contiguous matrix searched exactly with a `rayon`
dot product: `sem` and `inst` over items, `cap` over assets. Only the selected folders are loaded;
the matrices are memory-mapped cache files, so switching folders is fast and unused ones cost no RAM. SQL filters produce the `allowed`
set first, so filtering is exact and never shrinks the result list after ranking.

| Photos in a folder | Items (~7 per photo) | Memory, f32 (`sem` + `inst` + `cap`) | With f16 storage |
|---|---|---|---|
| 10 k | 70 k | ~0.6 GB | ~0.3 GB |
| 50 k | 350 k | ~2.9 GB | ~1.5 GB |
| 150 k | 1 M | ~8.3 GB | ~4.1 GB |

Disk use for a 50,000-photo folder, by the same arithmetic: about 2.7 GB of vectors in `index.db`,
about 1.5 GB of cache files and 1 to 2 GB of thumbnails, so roughly 5 to 6 GB in the app data
directory. The Folders screen shows each index's size.

As built, a space's cache is one append-only file, `cache/<space>.<generation>.vec`: a 16-byte
header, then one record per vector (item id, asset id, object number, the f16 numbers). An
indexing run appends to it after each database commit, and a search maps the file again when it
has grown, so a folder is searchable while it is being indexed, with no segments to merge. The
generation number is in the index's `meta` table. When the file's row count disagrees with the
database (a crash between commit and append, a deleted cache), whoever holds the folder's writer
lock rebuilds it under the next generation number, so a reader that still maps the old file is
never cut off.

Measured on the development laptop (`cli bench-vectors`, i7-11800H, AVX2 + F16C, 16 threads):
200,000 vectors of 1152 numbers (a 50,000-photo folder at four vectors a photo, 464 MB) are
searched in 50 ms; 450,000 (the cap of eight objects on every photo, 1.04 GB) in 116 ms.

A query scans one space at a time. A published measurement on an 8 GB M1 gives 41–89 ms for
500,000 × 960-d vectors, so scan time should stay interactive well past 50 k photos; `cli bench`
measures it on this CPU. The design size is a 50,000-photo folder, so vectors are stored as f16
from Phase 2 (about 1.5 GB loaded). Past that, the order of remedies is: a lower object cap, int8 or binary quantisation with float rescoring, and only then a graph index
(`usearch` or `hannoy`) behind the same trait.

---

## 5. Indexing pipeline

```mermaid
flowchart TD
  Scan[Scan the selected folder\nwalkdir] --> Guard{Guard\nsize+mtime known?\nhash known?}
  Guard -->|unchanged| Skip[Skip]
  Guard -->|known hash, new path| Link[Add files row only]
  Guard -->|new content| Dec[Decode + EXIF orientation\nthumbnail + pHash + reverse geocode\nCPU pool]
  Dec -->|pHash near-duplicate| Alias[Record alias of canonical asset]
  Dec --> Det[Detect objects\nbatched, conf ≥ 0.4]
  Det --> Crop[Whole image + up to 8 objects\nskip tiny boxes]
  Crop --> Enc[SigLIP 2 + DINOv2 embeddings\nbatched]
  Enc --> W1[(Write items, sem_vec, inst_vec, classes\nvisual_status = done)]
  W1 -.->|pass 2, whole image only| Desc[Florence-2: caption + OCR]
  Desc --> Txt[Caption embedding on CPU]
  Txt --> W2[(Write caption, ocr_text, cap_vec, FTS\ntext_status = done)]
```

- **Stages are threads connected by bounded channels.** A slow stage applies backpressure upstream,
  so memory stays flat regardless of folder size.
- **Guard** is three-level: unchanged `(path, size, mtime)` skips without reading the file; then
  BLAKE3 decides whether the content is already known; then, after decode, a pHash within Hamming
  distance 3 of an indexed asset under the same pipeline version makes the new asset an alias and
  skips embedding. The pHash comparison is a linear XOR-popcount scan held in memory.
- **Pass 1 is split so search starts early.** *Pass 1a* embeds only the whole image with SigLIP 2
  (the model's input is 256 px). When it finishes, search by text works over whole photos.
  *Pass 1b* then runs the detector on the full-resolution image and adds object crops and the
  DINOv2 vectors, which search by image and object-level matches need.
- **Pass 1a embeds from decoded pixels, never from the saved thumbnail file.** Phase 0 measured
  it: resizing to 512 px barely moves the vector (cosine 0.98 to 0.999 against the full image),
  but saving that thumbnail as a lossy file and reading it back does (0.92 to 0.95 at JPEG
  quality 85). So the decode stage decodes each photo once and, from that one decode, both
  writes the thumbnail file and hands the resized pixels to SigLIP 2. The thumbnail file is for
  display only. Anything that re-embeds later (a model change) decodes the original again.
- **Pass 1 is not quick at this size.** By rough arithmetic that Phase 0 must replace: 50,000
  photos are about 50,000 SigLIP 2 calls in pass 1a (tens of minutes) and about 400,000 SigLIP 2
  plus 400,000 DINOv2 calls in pass 1b. DINOv2 at 518 px costs about five times a 224 px call, so
  pass 1b is likely several hours. The knobs are the DINOv2 input size for crops, the object
  cap, and SigLIP 2 B/16 instead of So400m.
- When pass 1 finishes both search by image and search by text work. **Pass 2** adds captions, OCR text and keyword search. It makes one VLM caption and
  one OCR call per photo, not per object. The UI shows both progress bars.
- **Pass 2 is the slow pass, and it is planned that way.** Measured in Phase 0 (image encoder
  on DirectML at about 0.11 s, encoder on the CPU at 0.2 to 0.3 s, decoder on the CPU): the
  decoder file decides the speed. The FP16 decoder takes about 45 ms per generated token on
  the CPU, the FP32 one 15 to 20 ms with the same text, and the 8-bit one about 7 ms with
  identical short captions and text reading on the test images. A short caption therefore
  takes 0.6 to 0.7 s per photo with FP32 and about 0.5 s with 8-bit: about 9 and 7 hours for
  50,000 photos. Detailed captions roughly double that, and they invented details in every
  variant. So pass 2 runs in this order: a **short caption for every photo first**, then text
  reading only for photos the image-type filter marks as screenshots, documents or text-heavy,
  then detailed captions as an optional later sweep. It is a resumable background job behind
  search and never blocks anything. The standard profile uses the FP32 decoder; the light
  profile the 8-bit one. Every part has a GPU path and a CPU path. The text encoder is correct on
  DirectML as downloaded. The merged decoder file is not: DirectML runs its cached branch
  wrongly, in FP32 as well as FP16. The two branches cut into separate files
  (`dec_first.onnx`, `dec_cache.onnx`, made by `spikes/py/split_merged.py`) give the same text
  as the CPU, at 23 ms per token against the CPU's 15 to 20, so Auto may still pick the CPU
  for the decoder.
- **Florence-2 files.** The repository's FP16 merged decoder is malformed and ONNX Runtime
  refuses to load it; a repaired copy works (`spikes/py/fix_merged.py`), but the FP32 and 8-bit
  decoders load as downloaded and are faster on the CPU, so the FP16 decoder is not used. The merged decoder
  on DirectML (FP16 and FP32) loads and returns garbage text with no error, so it is among the files
  the self-test must catch; the GPU path uses the two cut files instead. The manifest therefore names an exact, tested variant per Florence-2
  part, and the product hosts its own copy of any repaired or derived file, the two cut decoder files included.
- **Decoding.** Greedy decoding with the model's no-repeat rule gave correct captions, text and
  boxes in Phase 0. The reference uses three beams; beam search is added only if the gold set
  shows greedy captions are worse, since it multiplies decoder cost.
- **Single writer** thread; one transaction per asset; the status flag is written last. A crash or
  a cancel leaves either a complete asset or a pending one. Restart resumes.
- **Bounding the object count:** detector confidence ≥ 0.4, at most 8 objects per image, boxes
  under ~2 % of the image area dropped, IoU de-duplication.
- **Errors are per-asset** (`status = error` with message) and never stop the run.
- Cancel and pause via a shared cancellation token checked between batches.

Supported formats: JPEG, PNG, BMP, WebP and HEIC. RAW comes later.

**The CPU side, measured in Phase 0** (one 12-megapixel JPEG, one thread): decode 69 ms, resize
to 512 px 15 ms and to 256 x 256 5 ms with the `fast_image_resize` crate, thumbnail encode 6 ms.
The `image` crate's own resize took 244 ms for the same job and is not used. Thumbnails are
**JPEG quality 85** (about 33 KB each): the pure-Rust WebP encoder writes only lossless files,
which are six to seven times larger. Decoding runs on a thread pool beside the GPU work; for
JPEG photos the GPU is the limit, not the decoder. A folder on a slow disk (a USB hard disk,
for example) is read at the disk's speed whatever the models do.

**HEIC** is decoded by the operating system's own codecs, inside the platform module: Windows
Imaging Component on Windows, ImageIO on macOS. Phase 0 proved the Windows route from Rust
(`spikes/heic`): a 12-megapixel HEIC decodes in about 430 ms, six times a JPEG, and a photo
stored sideways with a rotation flag comes out upright with no extra code, so EXIF orientation
must not be applied a second time to HEIC. The test files were made on the PC; real iPhone
files are still to be tested. That keeps the HEVC decoder, which is
patent-licensed, out of the installer. The cost on Windows is that the HEIF and HEVC extensions
are separate Store downloads that not every PC has, so the app detects a missing codec and says
what to install. Shipping `libheif` with `libde265` (LGPL, dynamically linked) is the
alternative if Phase 0 shows the system route is unreliable; its licence and patent position
would have to be accepted first. Rotation handling and multi-image files (bursts, Live Photos:
the primary image is used) are checked in Phase 0. None of this has been tested yet.

**Other people's hardware.** The development laptop is not the target. DirectML runs on any
DirectX 12 graphics card and the CPU is the fallback. At first run the app proposes the standard
profile or a light one (SigLIP 2 B/16, smaller downloads) from the graphics card and memory it
finds. Folders indexed with different profiles cannot be searched together (section 7).

---

## 6. Fusion

Both searches end the same way, in `core`:

1. **Collapse.** Each ranked list of items is reduced to one entry per asset: the asset's
   best-scoring item, remembering which item it was (and so its bounding box).
2. **Fuse.** The per-asset lists are combined behind one interface:

   ```rust
   pub trait Fusion { fn fuse(&self, lists: &[RankedList]) -> Vec<Fused>; }
   ```

   - `WeightedRrf` (default): `score = Σ wᵢ / (k + rankᵢ)`, `k = 60`.
   - `ScoreFusion`: per-list score normalisation, then a weighted sum. One study found this beat
     RRF on every dataset it tested, but for text-only hybrid search; here the gold set decides.
3. **Explain.** Every result carries `why_matched`: the lists it appeared in, its rank and score in
   each, the item that matched, and the caption or OCR snippet where relevant.

Lists are cut by rank, not by a similarity threshold. The Python threshold of 0.63 is not carried
over: a cosine threshold is specific to the encoder and gets calibrated per space on the gold set.

---

## 7. Search by text

```mermaid
flowchart TD
  U[User text] --> P[Parse: dates, places, camera → SQL filters\nresidual visual query]
  P --> A[Allowed asset set from filters]
  P --> S[SigLIP 2 text vector → sem space\nwhole images and objects]
  P --> R[Rewrites: original + keyword bag]
  R --> C[BGE query vectors → cap space]
  P --> K[FTS5: caption, OCR, classes, file name, place]
  A --> S
  A --> C
  A --> K
  S --> F[Collapse per asset, then fuse]
  C --> F
  K --> F
  F --> Out1[Return Top-K immediately]
  Out1 -.-> G[Localize visible results that matched as whole images\nFlorence-2 phrase grounding]
  G -.-> Out2[Stream boxes to UI]
```

- **Scope.** A search runs in the selected folder. Several folders can be selected at once: each
  list is retrieved from every selected index and merged by similarity score before fusion, which
  is valid because the scores come from the same model. Folders indexed with a different profile
  cannot be merged for that list and are shown as excluded.
- **English and Bengali.** The same query text goes to all three lists. SigLIP 2 and BGE-M3 take
  Bengali directly; the keyword list matches Bengali only against Bengali text (OCR, file names,
  place names), which is why the two embedding lists matter more for Bengali queries. When a
  language model has produced an English version of a Bengali query, that version is searched
  as well and fused in as extra lists, with more weight than the Bengali lists (section 3,
  English and Bengali).
- **Query parsing is rule-based by default.** It recognises years, months, date ranges, known place names
  from the library's own `place_*` values, and camera names. What it recognises becomes a filter
  chip the user can remove; the rest is the visual query. "beach 2023 cox's bazar" becomes
  `taken_at` in 2023, `place_city = Cox's Bazar`, visual query "beach".
- **Three lists.** SigLIP 2 carries recall and works after pass 1. The caption list adds precision
  on descriptive queries once pass 2 has reached a photo. FTS5 catches exact words: text inside the
  image, a file name, an object class. A missing list simply contributes nothing.
- **As built (Phase 4).** The lists are fused by rank with weights 1.0 for the pictures, 0.3
  for captions and 0.3 for keywords; `Tuning` in `crates/search` holds them and
  `smriti-cli eval-text` compares other settings, score fusion included. The numbers behind
  the choice, and why it should be made again on a real photo folder, are in PLAN.md under
  Phase 4. The keyword expression is built in `crates/core/src/keywords.rs`: nothing typed
  reaches FTS5 as syntax. A picture's text comes from two readers, Florence-2 for Latin
  script and the text reader for Bengali, merged in `crates/pipeline/src/describe.rs`.
- **Rewrites** apply to the caption list only and are deterministic: the normalized query plus a
  keyword bag. A language-model engine, if chosen in Settings, replaces them through
  `QueryRewriter` (section 9a), with the rule-based result used when it fails.
- **Free localization first.** When the SigLIP 2 match was an object item, its stored box is shown
  at once. Florence-2 grounding runs only for visible results that matched as whole images, off
  the critical path, cached per `(asset, query)`. Google made the same move with Ask Photos after
  latency complaints.
- **Localized-first re-sorting** (the notes' `LOCALIZED ++ SEMANTIC_ONLY`) is an option, off by
  default, since reordering results under the cursor is jarring.

Tunables: 100 hits per list, `k = 60`, Top-K 20, list weights (start equal).

---

## 7a. Compound queries, events and image type

Two additions adapted from the MeMo article (`no_chunking_no_vector.pdf`). Its main idea, keeping
knowledge inside a trained model instead of an index, is not used: photos have to be returned as
files, folders change, and the training cost is far beyond this machine. Neither addition below
has been tested for photo search; both are measured on the gold set in Phase 5 and can be
switched off.

- **Compound queries.** When an LLM engine is set for query understanding, it may return up to
  three sub-queries for a query with several parts. Each sub-query runs the normal text search;
  the resulting lists are collapsed per asset and fused, with a bonus for assets present in every
  sub-query's list. The rule-based parser does not split.
- **Events.** After pass 1, a folder's photos are grouped into events by gaps in capture time and
  distance. Two tables are added to `index.db`:

  ```sql
  CREATE TABLE events (
    id INTEGER PRIMARY KEY, start_ts INTEGER, end_ts INTEGER,
    place TEXT, n_assets INTEGER NOT NULL,
    summary TEXT, summary_model TEXT          -- 'template' or the engine and model
  );
  CREATE VIRTUAL TABLE events_fts USING fts5(summary, place, tokenize="unicode61 categories 'L* N* Co Mn Mc'");
  -- assets gains: event_id INTEGER REFERENCES events(id)
  ```

  The default summary is a template: date range, place, and the most frequent caption words and
  object classes of the event's photos, so it needs pass 2 for the caption part and no language
  model. An LLM engine can write a sentence instead. In text search, `events_fts` is not a list
  of its own, because one large event would fill it with hundreds of photos of equal rank.
  Instead, a matching event does two things: photos of that event that are already in another
  list get a small bonus, and the event itself is shown as a row above the results ("Wedding,
  12 March 2024, 310 photos") that opens the event. Photos without a capture time join no event.
- **Image type.** A third small addition, suggested by sorting images by kind (photograph,
  screenshot, poster) in an image-generator review (`seed_dream.pdf`). Each asset gets
  `kind TEXT` (photo, screenshot, document, graphic, or NULL) and `kind_margin REAL`, computed
  by comparing its stored whole-image SigLIP 2 vector with the text vectors of a few fixed label
  phrases. It needs no new model and no re-embedding. Assets with a small margin stay NULL. The
  label is only ever a filter in the allowed set (section 7), applied when the user or the
  parsed query asks for it; it never changes ranking. Untested: accuracy is checked on a
  hand-labelled sample in Phase 5.

---

## 8. Search by image

```mermaid
flowchart TD
  Q[Query image or selected region] --> D[Detect → top M=3 objects]
  D --> I[DINOv2: full + M crops → inst space]
  Q --> S[SigLIP 2 image vector → sem space]
  I --> IL[Collapse each list per asset\nbest rank across the DINOv2 lists]
  S --> SL[Collapse per asset]
  IL --> F[Fuse with the similarity weight]
  SL --> F
  F --> Top[Top-K, matched object's box, why_matched]
```

- **Two signals with opposite strengths.** DINOv2 finds the same object, building or
  near-duplicate; SigLIP 2 finds photos of the same kind of scene. One control in the UI,
  *Exact match ↔ Similar scene*, sets their fusion weights (default in the middle).
- **Modes, as in the Streamlit app.** *Whole Scene* runs the flow above. *Objects Only* shows the
  detections on the query image, the user picks one, and that crop alone becomes the query.
  Region select extends it: drag a box when the detector missed the thing that matters.
- **No caption at query time.** The Python flow captioned the query, rewrote the caption with an
  LLM and embedded the text. SigLIP 2 image-to-image gives the semantic signal directly, so a
  query is three encoder calls and a detector call.
- **The matched object's box is kept** and drawn on the result, which the Python app could not do.
- The same folder scope and filters as text search apply (date, place, camera).

Tunables: `M = 3`, 100 hits per list, `k = 60`, Top-K 30.

---

## 9. Tauri shell and UI

**Commands** (typed end-to-end with `tauri-specta`):

| Area | Commands |
|---|---|
| Folders | `add_folder`, `remove_folder`, `list_folders`, `select_folders`, `relocate_folder`, `folder_stats` |
| Indexing | `start_indexing(folder_id)`, `pause_indexing`, `cancel_indexing`, `indexing_status` |
| Search | `parse_query(text)`, `search_by_text(query, filters, opts)`, `search_by_image(path or bytes, region?, filters, opts)`, `localize(asset_id, query)` |
| Detail | `get_asset(asset_id)`, `reveal_in_explorer(path)`, `facets()` (years, places, cameras and image types present in the folder), `list_events`, `get_event` |
| Engines | `list_engines`, `test_engine`, `estimate_cost`, `key_status`, `save_key`, `delete_key` (a key goes in and never comes back out) |
| System | `get_settings`, `set_settings`, `models_status`, `download_models`, `hardware_info` |

**Events:** indexing progress, search stages and streamed localization boxes go over Tauri
channels, throttled to ~10 Hz.

**Security:** images are shown through the asset protocol, with scope limited to the thumbnail
directories and the user-added folders. No `fs` plugin exposure to the webview; no remote content;
strict CSP. Plugins needed: `dialog` (folder picker), `opener`.

**Screens:**

1. **Folders** — the list of added folders with their status, size and profile; add, remove,
   relocate; select one or more as the search scope; start/pause indexing with two progress bars
   (pass 1, pass 2) and a per-file error list. A folder switcher stays visible on every screen.
2. **Search by text** — query box, removable filter chips from the parsed query, virtualized result
   grid, boxes drawn as SVG overlays, "why it matched" panel.
3. **Search by image** — drop / paste / pick an image, Whole Scene or Objects Only, detected
   objects as selectable chips, region drag, the Exact match ↔ Similar scene control, same grid.
4. **Events** — the selected folder's events with their summaries; opening one shows its photos.
5. **Settings** — Engines (one picker per role, all "On this PC" by default), API keys
   (Anthropic, Gemini, OpenAI), Models on this PC (download, verify, delete), Processor (graphics
   card and threads, with the probe result), Spending limit, model profile, GPS storage.

Frontend stack: Vite + React + TypeScript, TanStack Virtual for the grid, Tailwind for styling.

### 9a. Engines: local and API

Each role has a local engine, and where a hosted API can serve it, an API engine. Settings choose
the engine per role; every default is local. This follows Dobhashi (`D:\MHossain\AutoDubbing`), a
Tauri 2 app on the same laptop that runs all its local models inside the process through
`ort` and ONNX Runtime, with no Ollama, no LM Studio and no Python.

| Role | On this PC (default) | API |
|---|---|---|
| Object detection | RF-DETR Small | none |
| Instance embedding | DINOv2-base | none: no such API exists |
| Joint image-text embedding | SigLIP 2 So400m/16 | Gemini multimodal embeddings, as an additional space |
| Caption text embedding | BGE-M3 | OpenAI or Gemini text embeddings, as an additional space |
| Describe: caption, OCR, tags | Florence-2-base | Claude, Gemini, GPT |
| Grounding | Florence-2-base | Gemini (native boxes); Claude and GPT approximate |
| Query understanding | rules; optionally the in-app language model | any of the three; only query text leaves the machine |
| Reranking the top results | off; optionally the in-app language model | a vision model from any of the three |

- **The optional in-app language model** covers the jobs that have no small specialised model:
  free-form query understanding, reranking by looking at results, and reading Bengali text in a
  photo. The candidate is Gemma 3 4B (ONNX, 4-bit, about 3 GB), which Dobhashi runs through the
  same `ort` version on the CPU. Its text use is proven there; its image input from Rust is not,
  and it gave wrong output under DirectML. Phase 0 decides whether it is offered and for which
  roles. If its image input fails, reranking and Bengali text reading are API-only.
- **Crate:** a `providers` crate holds the API implementations of the role traits (`Describer`,
  `Grounder`, `Reranker`, `QueryRewriter`, and `JointEncoder` / `TextEncoder` for API embedding
  spaces), an engine registry (kind, models, price,
  model files needed) and three small hand-written clients: Anthropic Messages, Gemini
  (Interactions) and OpenAI (Responses). There is no fourth provider and no custom endpoint.
  As built: the clients use `ureq`, the blocking library the model downloader already uses.
  Each API is one file holding its registry entry, its request and the reading of its reply;
  the prompts are shared, and `router.rs` turns a choice in Settings into an engine.
- **Settings:** a `settings.json` in the app's config folder holds one `{ engine, model }` choice
  per role, the spending limit, the graphics card switch (auto or off) and CPU threads. Out-of-range
  values are reset on load.
- **Routing:** a role runs with the engine set for it, and there is no silent switch. A failed API
  call during indexing pauses the job with a message. At search time only, a failed or slow API
  query-understanding or reranking call gives way to the local result, with a visible note.
  Detection and both embeddings are always local, so the local index is always complete.
- **Models** are downloaded from Settings → Models on this PC, never packed in the installer; each
  file is pinned to a commit and checked against its SHA-256, and a stopped download continues.
- **Embeddings from an API** go into separately named spaces beside the local ones. Query and
  index vectors must come from the same model, so such a space needs every photo sent once,
  cannot be searched offline, and must be rebuilt if the model is retired.
- **Privacy rules:** confirmation per folder (`folders.cloud_opt_in`) the first time its photos
  would be sent; a separate switch for sending query text; one function downscales, re-encodes
  and strips metadata, and nothing else may send image bytes; keys live in the OS credential store
  through `keyring`, and the UI can save, delete and check a key but never read it; every caption
  and vector records its engine and model.
- **Cost, by list prices:** captioning a 50,000-photo folder is about $5 to $20 on the cheapest
  models, a Gemini embedding space about $6, and reranking 20 thumbnails about $0.0006 per query.
  A paid run shows an estimate and asks first when it is over the spending limit. Retention
  matters more than cost: the cheapest batch routes are excluded from zero data retention at
  Anthropic and OpenAI, and the settings screen says so beside the key field.

---

## 10. Build plan

The phase-by-phase plan, with tasks, deliverables, exit checks and the local/API support added in
each phase, is in [PLAN.md](PLAN.md). In outline:

| Phase | Scope |
|---|---|
| 0 | Spikes and toolchain: every default model from Rust on `ort`, measured; the in-app language model; one request to each API; a 350 k-item index |
| 1 | Foundation: workspace, Tauri 2 shell, folder registry and per-folder index, scanner, guard, EXIF, thumbnails, gallery |
| 2 | Local index and both searches with the local models, sized for 50,000 photos; gold set |
| 3 | Settings, engines and API clients: per-role engine choice, three clients, key storage, model manager |
| 4 | Captions, OCR and keyword search, from Florence-2 on this PC or an API |
| 5 | Query understanding, compound queries, filters, events, localization and reranking |
| 6 | API embedding spaces (Gemini, OpenAI) beside the local ones |
| 7 | Hardening and packaging |
| 8 | Scale and tuning |
| 9 | macOS port |

---

## 11. What the research changed, and what is still unknown

Full evidence, sources and cost tables are in `reports/AI image search models and designs.md`.

**The finding that reshaped the design.** Every open-source photo app surveyed (Immich, Ente,
LibrePhotos, and small Tauri projects such as Lap) searches with one joint image-text embedding
per whole photo from the CLIP / SigLIP family. None indexes per-object crops, uses DINO as its
main embedding, or relies on caption embeddings. The original notes used the caption as the bridge
from text to image. This design uses the joint embedding as the bridge and keeps captions as a
second list.

**Where the evidence is thin.**

- Published studies disagree on whether captions or joint embeddings retrieve better, and none
  tests the two together on a personal photo library. Phase 4 runs that comparison.
- Object crops in the index have research support but no product precedent. They are kept because
  SigLIP 2 and DINOv2 vectors are cheap, unlike captions; Phase 8 decides whether they stay.
- Score fusion beating RRF was shown for text-only hybrid search.
- Whether SigLIP 2 handles Bengali queries well was not found; per-language results were not retrieved.
- RF-DETR's accuracy and speed figures are vendor-published and measured with TensorRT on a T4.

**Still to read, not measure:** the DINOv3 licence text; the Gemma terms of use (it is not
Apache-licensed); the GeoNames attribution requirement; NVIDIA's redistribution terms for CUDA
and cuDNN DLLs, only if CUDA is chosen.

---

## 12. Risks and open questions

| Risk | Impact | Handling |
|---|---|---|
| Six models on hand-written preprocessing | Subtle mismatch with the reference implementation gives silently worse results | Parity tests against Python outputs; verification inference at load; `usls` source as reference |
| GPU provider: DirectML is frozen and its speed and correctness for these models are unmeasured (it gave wrong output for one model in Dobhashi); CUDA needs CUDA 13.2+ and cuDNN 9.23+ installed | Slow indexing or CPU fallback | Phase 0 measures both; the probe reports which provider is active |
| DETR-family detector under ONNX Runtime on this GPU is unmeasured | Detector slower than expected or unsupported operators | D-FINE-S as second candidate; there is no AGPL fallback, and without a detector the app still searches whole photos |
| Florence-2 generation loop in Rust (encoder, decoder with cache, three task prompts) | Captions, OCR and grounding depend on it | **Retired in Phase 0:** the loop works from Rust for captions, English text and grounding. What remains is choosing file variants that are both correct and fast |
| Caption throughput: measured at 0.5 to 0.7 s per short caption depending on the decoder file, so about 7 to 9 hours for 50,000 photos, and about double for detailed captions | Captions, keyword search and the BGE-M3 list (the main Bengali route) arrive hours after pass 1 | Short captions first, text reading only where the image type calls for it, detailed captions optional; resumable and behind search; FP32 or 8-bit decoder instead of FP16; an API describer for users who want it sooner |
| Pass 1b throughput at 50,000 photos (about 400,000 crops through two encoders) is unmeasured | Hours before search by image and object matches are complete | Pass 1a makes text search available first; DINOv2 crop size, object cap and B/16 are the knobs; measured in Phase 0 |
| First-run model download is large: roughly 4 to 8 GB depending on FP16 or FP32 files, plus about 3 GB for the optional language model (estimates from parameter counts) | A long wait before first use | Models download in the order they are needed: detector, SigLIP 2 and DINOv2 first; Florence-2 and BGE-M3 before pass 2 |
| HEIC relies on Windows codecs that are not on every PC; RAW and video are not decoded | HEIC photos are skipped on a PC without the codec | The app detects the missing codec and says what to install; skipped files are counted by type and shown; `libheif` is the alternative |
| Users' PCs differ from the development laptop. Measured: on the CPU the image models are 25 to 45 times slower than on this GPU, so with no usable GPU the light profile needs about 3 hours for pass 1a on 50,000 photos and about two and a half days for pass 1b | Slow indexing, or models that do not fit | DirectML on any card, CPU fallback, a light profile in which pass 1b is optional or capped at fewer objects, published minimum requirements |
| Index memory grows with object count | ~2.9 GB for a 50 k-photo folder in f32, ~1.5 GB in f16 | f16 from Phase 2; only selected folders are loaded; object cap, then quantisation with rescoring |
| No local server to fall back on | If Florence-2 or the in-app language model fails in Rust, that role has no local engine | Phase 0 tests both first; the affected roles are API-only until fixed, and search itself is unaffected |
| `ort` is still a release candidate | Breaking changes on upgrade | Exact pin; own thin model code keeps the upgrade surface small |
| Bengali quality is unmeasured: no Bengali-specific SigLIP 2 results were found, and Florence-2 OCR is not known to read Bengali | Bengali queries may rank worse than English ones (already seen with B/16 in Phase 0); Bengali text in images may be unsearchable with the local models | Bengali queries in the gold set from Phase 2; So400m against B/16 in Phase 0; an English version of the query is searched too when a language model is in use; Bengali OCR route decided in Phase 0 |
| SigLIP 2 So400m is about four times the size of B/16 | Slower pass 1, more VRAM, 1152-d vectors | Measured in Phase 0; B/16 is the fallback |
| macOS comes later | Windows-only assumptions creep in | Platform module; the workspace is kept compiling for macOS |

Settled: Rust + Tauri 2; one index per folder; Windows first, macOS later; English and Bengali
queries; public KorpusTech freeware; HEIC support; every model inside the app and local by default, with no Ollama or LM Studio; Anthropic,
Gemini and OpenAI as the only API engines, chosen per role in Settings; a design size of about
50,000 photos per folder.

Still open, and answered by Phase 0 rather than by a choice now:

1. Whether the optional in-app language model is offered, and for which roles.
2. How Bengali text inside photos is read on this PC, if at all.
3. DirectML or CUDA; SigLIP 2 So400m or B/16; the DINOv2 input size for crops; f16 or f32.

Needed from the user (PLAN.md section 6): a test folder that includes HEIC files, Bengali
queries with judgements, and running the API checks with their own keys after the local tests.
