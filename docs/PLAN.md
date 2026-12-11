# Smriti (স্মৃতি) — AI-Driven Image Search: Phase-wise Development Plan

Date: 2026-12-07. Stack: **Rust + Tauri 2**. Companion to [ARCHITECTURE.md](ARCHITECTURE.md)
(the design) and `reports/AI image search models and designs.md` (the research behind it).

Fixed requirements that shape this plan:

1. **Rust + Tauri 2.** All logic, inference, storage and network calls are in Rust. The webview
   (React + TypeScript) only renders and sends commands. Tauri 3 is still alpha and is not used.
2. **Local by default, API by setting.** Every model runs inside the app itself, as in Dobhashi
   (`D:\MHossain\AutoDubbing`): no Ollama, no LM Studio, no Python, no separate server. Each role
   that a hosted API can serve also has an API engine, from **Anthropic, Google Gemini or OpenAI**
   only, with the user's own key. Settings decide which engine each role uses, and every default
   is the local one. The app is complete and fully usable with no network and no keys.
   **Each and every local model works on the GPU and on the CPU.** The CPU path is never
   optional: a PC with no graphics card still runs every model. The GPU path is required too;
   where Phase 0 finds a model that gives wrong output on the GPU, the work is to find a file
   variant or provider that is correct there, and an exception is recorded in `models.toml`,
   with its reason, only after that search has failed.
   **The app checks at start-up whether a graphics card is present**, and Settings → Processor
   → Graphics use is **Auto** by default: Auto uses the card when the check found a usable one
   and the CPU when it did not.
   **The app window opens maximized.**
3. **One index per folder.** The user selects a folder; each folder has its own database, vectors
   and thumbnails. Search runs within the selected folder or folders.
4. **Windows first, macOS later.** Phases 0 to 8 ship on Windows; Phase 9 is the macOS port. The
   code is kept portable throughout so that port is a phase, not a rewrite.
5. **English and Bengali queries.** The default models are the multilingual ones, and Bengali
   queries are part of the test set from the first search phase.
6. **Folders of about 50,000 photos.** The largest single folder is expected to hold about 50,000
   photos, which is about 350,000 indexed items. Memory, indexing time and search speed are
   designed and tested for that size from Phase 2, not left to the tuning phase.
7. **Public freeware.** The app will be distributed free of charge by KorpusTech at
   korpustech.com/tools, like Shruti and Dobhashi: closed source, an installer other people run
   on their own PCs. So every model and library must allow that (no AGPL, GPL or non-commercial
   licences, even as a fallback), the app must work on PCs unlike the development laptop (any
   graphics card, or none), and it ships with freeware terms and a third-party notices file as
   Dobhashi does.
8. **HEIC photos are supported** from the first version, alongside JPEG, PNG, BMP and WebP.

Nothing here has been measured on the target laptop (RTX 3050 Ti, 4 GB VRAM). Phase 0 exists to
replace the estimates in the architecture document with measurements.

---

## 1. Local and API support by role

Two kinds of engine, chosen per role in Settings:

| Engine | What it is | Network |
|---|---|---|
| **On this PC** (default for every role) | ONNX models run inside the app through `ort`, downloaded from Settings → Models on this PC | none |
| **API** | Anthropic, Google Gemini or OpenAI, with the user's own key | internet |

| Role | On this PC (default) | API | Phase |
|---|---|---|---|
| Object detection | RF-DETR Small | none | 2 |
| Instance embedding (same object) | DINOv2-base | none: no such API exists | 2 |
| Joint image-text embedding | SigLIP 2 So400m/16 (multilingual) | Gemini multimodal embeddings, as an extra space. Anthropic and OpenAI offer no image embedding | 2, 6 |
| Caption text embedding | BGE-M3 (multilingual) | OpenAI and Gemini text embeddings, as an extra space. Anthropic offers none | 4, 6 |
| Describe: caption, OCR, tags | Florence-2-base | Claude, Gemini, GPT (their small, cheap vision models) | 4 |
| Grounding: box for a phrase | Florence-2-base | Gemini documents native box output; Claude's and GPT's coordinates are approximate | 5 |
| Query understanding: rewrites and filter extraction | rules; optionally the in-app language model below | any of the three; only the query text leaves the machine | 5 |
| Reranking the top results | off; optionally the in-app language model below | a vision model from any of the three, over thumbnails | 5 |

**The optional in-app language model.** Three jobs have no small specialised model: understanding
a free-form query, reranking results by looking at them, and reading Bengali text inside a photo.
With no local server allowed, the local engine for these is a language model run inside the app.
The candidate is Gemma 3 4B (ONNX, 4-bit, about 3 GB), which Dobhashi already runs through the
same `ort` version for translation. What is proven there is text in, text out, on the CPU, at
several seconds per request; it gave wrong output under DirectML. Its image input from Rust is
not proven. Phase 0 tests both uses. The outcomes:

- Text use works (expected): query understanding gets a local model engine beside the rules.
- Image use works: reranking, richer captions and Bengali text reading get a local engine too.
- Image use fails: those three stay as rules or Florence-2 locally, and their better engine is an
  API. Bengali text in images is then searchable only with an API describer, or with a dedicated
  local OCR model if Phase 0 finds one that reads Bengali.

Where API support is deliberately absent:

- **Detection and instance embedding** stay local. No hosted service offers an instance embedding,
  and detection is fast locally and would cost one call per photo for nothing.
- **API embeddings are supported but never the default,** and come with a hard constraint: query
  and index vectors must come from the same model. An API embedding space therefore needs every
  photo sent once, cannot be searched offline, and has to be rebuilt if the provider retires the
  model. The local SigLIP 2 space is always built as well, so search never depends on the network.

### Rules that apply to every engine

These follow Dobhashi, so the two apps behave the same way.

- **Settings decide.** Settings → Engines has one picker per role (engine and model). Every
  default is "On this PC". A folder is indexed with the engines set at the time, and each caption
  and vector records which engine and model wrote it.
- **One engine per run, never a silent switch.** An indexing step runs with the engine chosen for
  it. If an API fails, the job pauses and says what happened and what to do; it does not quietly
  continue with another engine. The one exception is at search time: if API query understanding
  or reranking fails or times out, the local result is shown, with a visible note.
- **The local index is always complete.** Detection and both embeddings are always local, so a
  folder is searchable with no network whatever the other settings are.
- **Models are downloaded from inside the app** (Settings → Models on this PC), never packed in
  the installer. Each file is pinned to a commit and checked against its SHA-256; a stopped
  download continues. A role whose model is not yet downloaded offers the download.
- **Keys live in the OS credential store** (Windows Credential Manager through the `keyring`
  crate). The UI can save a key, delete it and ask whether one exists; it never reads a key back.
- **Spending limit.** A paid run shows the photo count and an estimate from list prices, and asks
  first when the estimate is over the limit set in Settings.
- **Confirmation per folder** the first time a folder's photos would be sent to an API. Query text
  sent for understanding is a separate switch.
- **Thumbnails only.** Images are downscaled and re-encoded before sending, which also removes
  EXIF and GPS.
- **Processor settings.** Settings → Processor has **Graphics use** (Auto, the default, or Off)
  and CPU threads, as in Dobhashi. At every start-up the app checks whether a graphics card is
  present and usable (the provider registers and the per-model self-test passes). With Auto,
  a usable card is used and the screen names it ("Auto: using NVIDIA GeForce RTX 3050 Ti");
  with no usable card, Auto means the CPU and the screen says so ("Auto: no graphics card
  found, using the processor"). Off always uses the CPU.
- **Retention stated at the key field.** The cheapest batch routes are excluded from zero data
  retention at Anthropic and OpenAI; the settings screen says so.

---

## 2. Phase overview

| Phase | Name | Outcome for the user | Size |
|---|---|---|---|
| 0 | Spikes and toolchain | Nothing visible; every risky piece proven or replaced | L |
| 1 | Foundation | Add folders, each with its own index; switch between them; see a thumbnail gallery with dates and places | M |
| 2 | Local index and both searches | Search the selected folder by text (English or Bengali) and by image, fully offline, sized for 50,000 photos | L |
| 3 | Settings, engines and API clients | Pick an engine per role in Settings; save an Anthropic, Gemini or OpenAI key and test it; manage downloaded models | M |
| 4 | Captions, OCR and keyword search | Text inside images and descriptions become searchable, written by a local model or an API | L |
| 5 | Filters, localization, query understanding, events, reranking (in two parts) | "beach 2023 cox's bazar" works; queries with several parts work; photos are grouped into events; boxes on results; optional smarter ranking | L |
| 6 | API embedding spaces | Optional Gemini or OpenAI embedding spaces alongside the local ones | S |
| 7 | Hardening and packaging | Installer, resume after crash, folder watching | M |
| 8 | Scale and tuning | Decisions from measurements; folders beyond 50,000 photos stay fast | M |
| 9 | macOS port | The same app on macOS | M |

Sizes are relative (S < M < L), not dates. Phases 0 to 2 depend on each other in order. Phase 3
can start as soon as Phase 1 is done and run alongside Phase 2. Phases 4 and 5 need 2 and 3.
Phase 6 needs 3 and 4. A gold set of labelled queries starts in Phase 2 and is re-run at the end
of every later phase.

```mermaid
flowchart LR
  P0[0 Spikes] --> P1[1 Foundation]
  P1 --> P2[2 Local index + searches]
  P1 --> P3[3 Settings, engines, API clients]
  P2 --> P4[4 Captions, OCR, keywords]
  P3 --> P4
  P4 --> P5[5 Filters, localization,\nquery understanding, events, reranking]
  P4 --> P6[6 API embedding spaces]
  P5 --> P7[7 Hardening + packaging]
  P6 --> P7
  P7 --> P8[8 Scale + tuning]
  P8 --> P9[9 macOS port]
```

---

## 3. Phases

### Phase 0 — Spikes and toolchain

**Goal:** prove each risky piece in isolation before any application code depends on it.

The phase has two parts. **Part A comes first and blocks Phase 1 and 2**: the runtime, the five
local models, parity, scale, HEIC decoding and the Tauri window. All of it is local and needs no keys. **Part B does not block them** and can run alongside Phase 1:
the in-app language model, the Bengali OCR search, the CUDA comparison, and the API requests,
which the user runs with their own keys. Part B must be finished before Phase 3 ends.

Tasks, part A:

- [ ] A development-only Python environment (conda) with PyTorch and transformers, for the ONNX
      exports and the reference outputs the parity tests compare against. Python is a build-time
      tool here; nothing of it ships.
- [ ] A test set: about 1,000 real photos from one of the user's folders, including phone
      photos, screenshots and a few images with Bengali and English text in them.
- [ ] Install `tauri-cli`; `git init` the project.
- [ ] `spike-ort`: load ONNX Runtime with `ort =2.0.0-rc.15` and `load-dynamic`, by full path
      from the app folder (an older `onnxruntime.dll` in System32 is otherwise picked up); probe
      DirectML and CPU with `.error_on_failure()` and print which one registered. Start from
      Dobhashi's working setup on this same laptop: Microsoft's DirectML build of ONNX Runtime
      1.24.4 with `DirectML.dll` shipped beside the exe. There, DirectML ran several models 8 to
      16 times faster than the CPU with the same output, ran two small models slower, and gave
      wrong output for Gemma. So every model here is checked on DirectML for both speed and
      correct output, not assumed.
- [ ] Obtain ONNX files for each default model (existing exports where they exist, a one-time
      Python export where they do not) and write a `models.toml` manifest with SHA-256.
- [ ] Run each model from Rust on raw `ort`, with pre- and post-processing written by hand:
      RF-DETR Small (and D-FINE-S as second candidate), DINOv2-base, SigLIP 2 So400m/16 and B/16
      image and text towers, BGE-M3, Florence-2-base caption, OCR and phrase grounding.
- [ ] Parity: compare every Rust output with the Python reference for the same image and text;
      compare FP16 with FP32; compare a SigLIP 2 vector made from the 512 px thumbnail with one
      made from the full image (this decides whether pass 1a can use thumbnails).
- [ ] Bengali checks on a small hand-made set: SigLIP 2 So400m against B/16 on Bengali and
      English queries; BGE-M3 matching Bengali queries to English captions; Florence-2 OCR on
      Bengali text in an image; FTS5 `unicode61` against `trigram` on Bengali words.
- [ ] Measure milliseconds per item and peak VRAM for each model under DirectML and CPU, and
      with the pass 1 set loaded together; DINOv2 at 518 px and at 224 px; the SigLIP 2 text
      tower on the CPU. From these, project pass 1a, pass 1b and pass 2 for 50,000 photos.
- [ ] `spike-scale`: a flat index of 350,000 random vectors per space (the size of a 50,000-photo
      folder) in f32 and f16: memory, load time and query time on this CPU.
- [ ] `spike-tauri`: minimal Tauri 2 window that calls one Rust command and shows a local image
      through the asset protocol, including a file with a Bengali name.
- [ ] `spike-heic`: decode iPhone HEIC files through Windows' own image codecs (Windows Imaging
      Component), inside the platform module. Check whether this laptop has the HEIF and HEVC
      extensions installed, whether rotation is applied, what a multi-image file (burst, Live
      Photo) returns, and how long a decode takes. If the codecs are missing on a PC, the app
      has to say so; the alternative of shipping the `libheif` decoder (LGPL, and HEVC is
      patent-licensed) is weighed here and decided before Phase 1.

Tasks, part B:

- [x] CUDA comparison: the CUDA build of ONNX Runtime 1.24.4 with CUDA 12.9 and cuDNN 9.9
      libraries beside it (no system install), every model repeated. *Result: every model is
      correct on CUDA; pass 1 is no faster than on DirectML; the libraries are 2.4 GB against
      30 MB. DirectML stays the GPU provider. CUDA's one clear win is Gemma's decoder (correct
      and 6 times the CPU, where DirectML gives no output).*
- [x] Every local model on the GPU and on the CPU. *Result: all have both paths. DirectML ran
      the cached branch of the merged decoders wrongly; giving it the two branches as separate
      files fixes Florence-2 and the translation model (`spikes/py/split_merged.py`). 8-bit
      files are CPU-only files. Gemma's decoder is wrong on DirectML as downloaded (its `GroupQueryAttention` operator);
      with the attention rewritten as plain operators (`spikes/py/rewrite_gqa.py --static`), a
      warm-up step and the cache kept on the card it is correct there, 137 to 230 ms per
      token against the CPU's 195 to 250. The `q4f16` file, rewritten the same way and with
      its residual stream kept in float32 (`spikes/py/residual_f32.py`; float16 overflows
      there on DirectML), is correct too and faster: 99 to 135 ms per token. On a 4 GB
      card the decoder and Gemma's image encoder take turns (image encoder first, closed before
      the decoder loads): peak 3.0 GB, 1.1 s a photo for the image encoder. With the decoder
      already loaded, swapping it out for one photo and back takes 9 to 11 s, or 4.5 to 6.5 s
      with the decoder in two parts and only the last one swapped (`spikes/py/split_decoder.py`).
      The image encoder's attention rewritten in chunks (`spikes/py/rewrite_mha.py`) takes 1.0 GB
      of the card instead of 1.9; the peak of a photo turn is then 2.9 GB. No model is left
      without a GPU path.*
- [x] `spike-llm`: the optional in-app language model. Run Gemma 3 4B (ONNX, 4-bit) through
      `ort` as Dobhashi does; ask it to turn English and Bengali queries into filters and a visual
      query as JSON; then try its image input on one thumbnail (caption, Bengali text reading,
      "does this photo match the query"). Record seconds per request and memory. *Result: Bengali
      to English 7 of 7 right in 3 to 5 s; query to JSON works in 15 to 20 s; 2.7 GB of memory.
      Image input works (good captions, correct yes/no matching, weak Bengali text) at about 19 s
      per photo with the vision encoder on DirectML, so it is not a bulk describer.*
- [x] Look for a small local Bengali-to-English translation model with a usable licence and an
      ONNX export, and test it on the Bengali queries that failed on SigLIP 2 (Phase 0 part A
      found Bengali queries clearly weaker than their English versions). *Result: opus-mt-bn-en
      (Apache 2.0, 152 MB, 8-bit) runs from Rust in 36 ms per query; 14 of 20 queries right, 5
      with a word lost. Ranked on the 38-image set with 32 queries (`spikes/py/rank_bn.py`):
      top result right for 24 Bengali queries, 27 with the opus-mt translation, 32 with
      Gemma's (1.2 to 3.1 s a query on DirectML) and 32 with hand-written English. Joining
      the Bengali and English rankings by equal-weight reciprocal rank fusion is worse than
      the translation alone (26); the higher of the two scores is not. A final full stop in
      the query costs ranks and is stripped.*
- [x] Look for a dedicated local OCR model that reads Bengali and has a usable licence and ONNX
      export; test one if found. *Result: EasyOCR's Bengali recogniser (Apache 2.0, 215 MB ONNX)
      with the PP-OCRv5 mobile detector read 7 of 10 rendered lines exactly and every word of
      all 10; 0.3 to 0.4 s per line on the CPU. Ported to Rust (`spikes/probe/src/ocr.rs`):
      same text as Python on the rendered images, same text on the CPU and on DirectML. On
      DirectML the recogniser must be loaded for fixed widths (25 ms a line at 256, 94 ms at
      1024; as downloaded it is as slow as the CPU). On ten real screenshots and posters it
      reads body text well and heavy display type badly. On 26 real photos of
      Bengali signs from Wikimedia Commons it returned 59 of 109 words exactly: clean printed
      lettering is read fully, stencilled, painted, curved and small text is not.*
- [ ] `spike-api` (written in `spikes/api`, builds, sends nothing without a key; **waits for
      the user's run**): a small Rust program with `reqwest` that sends one thumbnail and a caption
      prompt to Anthropic, Gemini and OpenAI, one image to Gemini's embedding endpoint and one
      text to OpenAI's, reading keys from environment variables. **The user runs it with their
      own keys** and passes back the output; the developer side writes the code and checks it
      against recorded responses only, and never handles a key.

Local and API in this phase: both are exercised once, outside the app, so Phase 3 starts from
working request code and a known answer on the in-app language model.

**Deliverables:** a `spikes/` workspace; `docs/PHASE0_RESULTS.md` with the timing and VRAM table,
parity results and a go or no-go for each default model.

**Exit check, part A:** one CLI run prints detections, both image vectors, a text vector, a
caption, OCR text and a grounded box for a test image, each matching the Python reference; the
350,000-item index answers a query within the memory and time recorded; the projected indexing
times for 50,000 photos are written down. **Part B:** the same caption request succeeds against
each API when the user runs it with their keys, and the in-app language model has a recorded yes or no per role.

**Decision points:** DirectML or CUDA as the default provider (measured: DirectML, because
CUDA is 2.4 GB of DLLs, NVIDIA-only and no faster for pass 1; **decided 2026-12-08: DirectML
only, no CUDA pack**, the optional Gemma model's decoder
runs on DirectML through a rewritten graph, so the GPU rule has no exception);
RF-DETR or D-FINE; SigLIP 2 So400m or B/16 as the default; the DINOv2 input size for object
crops; whether pass 1a can embed from thumbnails; f16 or f32 vectors; FP16 or FP32 for each
model; whether the in-app
language model is offered, and for which roles; how Bengali text in images will be read; whether
the Florence-2 generation loop is solid enough to be the local describer (if not, the local
describer slips, Phase 4 starts with API describers only, and "all local by default" then holds
for search but not for captions until it is fixed).

**Decided so far** (measurements in `PHASE0_RESULTS.md`): vectors are stored as f16 with exact
flat search; DINOv2 runs at 224 px on object crops; every session is created with fixed input
shapes; the detector uses its FP32 file and the DINOv2 and SigLIP 2 B/16 encoders their FP16
files; pass 1a embeds from the decoded pixels and not from the saved thumbnail file. Still
open: real iPhone HEIC files, and all of part B. HEIC decoding through Windows' own codecs
works from Rust (about 430 ms for 12 megapixels, six times a JPEG). The text tower is loaded in
the background at start-up, because its first read from a hard disk took most of a minute.
SigLIP 2 So400m stays the standard model: on 38 images it put the right one first for 6 of 7
English and 4 of 7 Bengali queries, against 4 and 2 for B/16. Bengali is weaker than English on
both, so the English-version step in Phase 5b is a necessity. Part B found the local model
for it: opus-mt-bn-en (Apache 2.0, 152 MB, 36 ms per query on the CPU), so the all-local
default translates Bengali queries too; Gemma translates better (7 of 7 against 5 of 7) but
takes 3 to 5 s and 3.2 GB.

Also decided: **the Florence-2 generation loop works from Rust**, so Florence-2 stays the local
describer and grounder and "all local by default" holds for captions too. All three of its
parts now run correctly on the GPU and on the CPU: DirectML went wrong only in the cached
branch of the merged decoder file, and the two branches cut into separate files give the
same text as the CPU. The image encoder is far faster on the GPU; the decoder is about as fast
on the CPU, so Auto chooses per part. Florence-2 does not read Bengali; part B found a local route for
Bengali text (EasyOCR's Bengali recogniser as ONNX behind the PP-OCRv5 text detector, both
Apache 2.0, 220 MB), which read rendered Bengali well and about half the words on real photos of signs (clean printed lettering yes; painted, curved or small text no). BGE-M3 matched Bengali scene descriptions to English captions with a wide margin and
is correct in FP16 on DirectML. The keyword tables use `unicode61` with the mark categories.
Pass 2 is the slow pass: about 9 hours of short captions for 50,000 photos with the FP32
decoder and about 7 with the 8-bit one (the FP16 decoder is three times slower on the CPU and is
not used). Detailed captions invent details in every variant. That sets
the order of work in Phase 4.

---

### Phase 1 — Foundation

**Goal:** the application skeleton, the system of record, and a gallery.

Tasks:

- [x] Cargo workspace: `core`, `platform`, `store`, `inference`, `providers`, `pipeline`, `cli`,
      `src-tauri`; `ui/` with Vite + React + TypeScript; typed commands with `tauri-specta`
      (`ui/src/bindings.ts` is generated). `providers` is empty until Phase 3.
- [x] `store`: `app.db` with the folder registry and migrations; one index directory per
      folder (`index.db`, thumbnails) with the schema from ARCHITECTURE.md section 4
      (`assets`, `files` with folder-relative paths, `items`, `assets_fts`, `spaces`, `meta`);
      WAL mode, single writer per index (a lock file refuses a second writer).
      `assets.event_id` is left to the migration that creates the events table (Phase 5).
- [x] Folder lifecycle: add (refusing a folder inside or containing an existing one), remove
      (deletes only that index directory), relocate (path changed, index kept), missing-folder state.
- [x] The main window opens **maximized** (`"maximized": true` in `tauri.conf.json`), and on
      later launches too unless the user left it at another size. The size is saved from a
      separate thread on each move or resize: asking the window for its size inside its own
      event callback deadlocks on Windows.
- [x] "Powered by KorpusTech" at the bottom of every screen; KorpusTech opens
      https://korpustech.com in the default browser. The bar belongs to the window's frame
      (`ui/src/App.tsx`), not to a screen, so every later screen has it; a second window, if
      one is ever added, must carry it too.
- [x] Graphics card check at start-up: is a card present, does the runtime carry its GPU
      provider, and the card's name and memory. The result is kept for the session and shown
      in Settings → Processor; **Graphics use** defaults to Auto and follows this check.
      Whether a session then computes correctly on the card is the per-model self-test of Phase 2.
- [x] A platform crate for paths, the system codecs and the graphics card list; no
      Windows-only API outside it. Credential storage joins it in Phase 3 with the API keys.
      A macOS compile check needs a Mac or a hosted macOS build
      runner (the Tauri crates cannot be checked for macOS from Windows), so it starts when the
      repository has a remote with CI; until then the crate boundary is the safeguard.
- [x] Scanner and three-level guard: path/size/mtime, BLAKE3, pHash near-duplicate alias. The
      alias test also requires the same shape (width / height within 2 %): the hash is taken
      from a square reduction, so a stretched copy otherwise passed as the same picture.
- [x] Decode JPEG, PNG, BMP, WebP and HEIC (HEIC through the platform crate; a multi-image
      HEIC yields its primary image). EXIF orientation applied once; EXIF date, camera and GPS;
      512 px JPEG thumbnails at quality 85 with the `fast_image_resize` crate. HEIC comes out
      of the Windows codec already upright, so orientation is not applied to it again.
- [x] Offline reverse geocoding from a bundled table cut down from GeoNames
      (`smriti-cli places` makes `places.tsv`, 9 MB: 172,371 places of 1,000 people or more).
      A photo gets the nearest place within 60 km: city, region and country in English, and
      the Bengali names go into the keyword index beside them. A scan also fills in pictures
      catalogued before the table was there. **Bengali names are thin:** GeoNames has a
      Bengali-script name for 5,574 of the places (34 of Bangladesh's 249 towns; all its
      divisions). Countries have English names only, because the full alternate-names file
      (190 MB) was not fetched: the server gave about 10 KB a second.
- [x] The scanner counts files it cannot decode (RAW, video, and HEIC on a PC without the
      codec) by type, and the Folders screen shows the count and, for HEIC, what to install.
- [x] Bounded-channel pipeline skeleton with pause, cancel and per-asset errors; progress is
      saved as it goes, so a 50,000-photo folder can be indexed over several sessions.
- [x] Tauri shell: asset protocol scoped to thumbnails and added folders, strict CSP, `dialog` and
      `opener` plugins only; progress over channels. Commands that read the disk run off the
      main thread.
- [x] UI: Folders screen (add, remove, relocate, per-folder status, progress, error list), a
      folder switcher visible on every screen, and a virtualized gallery of the selected folder.

Local and API in this phase: none; no model is involved.

**Deliverable:** an installable dev build that catalogues a folder.

**Exit check:** adding a 1,000-image folder shows thumbnails with date and place; a generated
50,000-file folder is catalogued and its gallery scrolls smoothly; a second run skips every file; a renamed file is recognised without re-processing; a rotated
phone photo shows upright, in JPEG and in HEIC; files with Bengali names and paths longer than 260 characters work; a second folder gets a separate index, and removing it leaves the first untouched.


**Exit check, as run on 2026-12-09** (development laptop; test folders in a scratch directory):

| Check | Result |
|---|---|
| 1,000-image folder shows thumbnails with date and place | Not run: no real photo folder yet. A 56-file mixed folder shows thumbnails and dates, and its one photo with coordinates shows "Gulshan, Bangladesh" and is found by the keywords Bangladesh and ঢাকা |
| Generated 50,000-file folder is catalogued | 113 s (441 small JPEGs a second, 15 decode threads) |
| Its gallery scrolls smoothly | 60 frames a second while scrolling 600 px a frame, worst frame 33 ms; a page of 200 is read in 26 to 72 ms |
| A second run skips every file | 50,000 unchanged in 0.3 s |
| A renamed file is recognised without re-processing | Yes: recorded as moved, not decoded |
| A rotated phone photo shows upright, in JPEG and in HEIC | Yes, with test files made on the PC; real iPhone files still to be tried |
| Bengali names and paths longer than 260 characters | Yes: a 467-character path, JPEG and HEIC |
| A second folder gets a separate index; removing it leaves the first untouched | Yes |
| Pause, resume, stop, and continuing a stopped scan | Yes, from the Folders screen |
| Window maximized on first launch; a changed size returns | Yes |
| Installable build | `Smriti_0.1.0_x64-setup.exe`, 18 MB, built; not installed or signed |

Real photos decode slower than the generated ones: the mixed folder ran at about 72 pictures a
second. The generated pictures are also too alike for the near-duplicate test to mean
anything on them (a third were recorded as aliases).

---

### Phase 2 — Local index and both searches

**Goal:** complete offline search with the local models only, at the size of a 50,000-photo
folder.

Tasks:

- [x] `inference`: the actor thread that owns all `ort` sessions, a two-level priority queue
      (search before indexing), lazy load and unload, model download on first run (pinned
      files, SHA-256 checked, resumable).
- [ ] Traits `Detector`, `InstanceEncoder`, `JointEncoder` with the local implementations.
      *Not done as traits: the local models are behind `inference::Engine` (`detect`,
      `embed_image`, `embed_instance`, `embed_text`). The traits are cut in Phase 3, when the
      API engines are the second implementation and show where the boundary belongs.*
- [x] Indexing pass 1a: whole-image SigLIP 2 vector for every photo, so text search over whole
      photos works first. One decode per photo feeds both the thumbnail writer and the model;
      the model never reads the saved thumbnail file (Phase 0: re-compression moves the vector).
- [x] Precision per model in `models.toml` (the detector is FP32, the encoders FP16), and the
      self-test: on first use of a model on a PC, run a built-in image and compare with the
      reference output in the manifest; on mismatch fall back to FP32, then to the CPU.
      *As built: the references are in `crates/inference/selftest.json`, and a model that fails
      on the card goes straight to the processor; no FP32 copies of the encoders are shipped.*
- [x] Indexing pass 1b: detect → up to 8 objects → SigLIP 2 vectors for the crops and DINOv2
      vectors for the whole image and the crops → write `items`, `sem_vec`, `inst_vec`, `classes`.
- [x] Models download in the order they are needed, with the total size shown before the
      download starts. *As built: the SigLIP 2 files first, so search by text works before the
      detector and DINOv2 have arrived.*
- [x] `VectorIndex` trait with the exact flat implementation for the `sem` and `inst` spaces,
      one set per folder, as memory-mapped cache files rebuilt from `index.db` when missing, with
      an allowed-set filter. Only the selected folders are loaded. Vectors are stored as f16
      (about 1.5 GB for a 50,000-photo folder against about 2.9 GB in f32), unless Phase 0
      showed a recall loss.
- [x] Object cap per photo as a setting, with its default chosen from the gold set and the
      memory numbers.
- [x] A folder is searchable while it is still being indexed (the vector cache is one
      append-only file per space that search maps again as it grows); results cover what is done so far and the UI says how
      much that is. Search by image is offered once pass 1b has started.
- [x] Search scope: one selected folder, or several merged by similarity score before fusion;
      folders on a different model profile are reported as excluded.
- [x] `core`: collapse per asset, `Fusion` trait with `WeightedRrf`, `why_matched`.
- [x] Search by text over the `sem` space (query lowercased); search by image with DINOv2 and
      SigLIP 2 lists, the Exact match ↔ Similar scene weight, Whole Scene and Objects Only modes.
      *As built: the slider is labelled "Same object or place ↔ Same kind of scene", and instead
      of an Objects Only mode any detected object of the query picture can be made the query.
      Text queries rank by the whole-picture vector only; object crops competing with whole
      pictures lowered the gold-set score (see the results below).*
- [x] UI: Search by text and Search by image screens, result grid, stored object boxes as overlays.
- [x] `eval/`: a gold set of 30 to 100 queries across types (object, scene, text-in-image, exact
      duplicate), each in English and in Bengali, with relevance labels; `cli eval` reporting recall@10 and MRR
      per type; `cli bench` for throughput.

Local and API in this phase: local only. The trait boundaries created here are the ones the API
engines plug into.

**Deliverable:** a working offline image search app.

**Exit check:** an indexed image returns itself at rank 1 in image search; text queries return
sensible results on the 1,000 images in English and in Bengali; a 50,000-photo folder (real, or
generated to that item count) loads and answers a text query, with memory, load time and query
time recorded; gold-set numbers and pass 1a and 1b throughput are recorded as the baseline every
later phase is compared against, with the projected times for 50,000 photos.

**Exit check, as run on 2026-12-09** (development laptop: RTX 3050 Ti 4 GB, i7-11800H; standard
profile unless said; models read from a local folder):

| Check | Result |
|---|---|
| An indexed image returns itself first in image search | 38 of 38; a copy at 60 % size, re-saved as JPEG quality 70, is also first for 38 of 38 |
| Text queries, English and Bengali, on 1,000 images | Not run: no real photo folder yet. On the 38-picture set, see the gold set below |
| A 50,000-file folder loads and answers a text query | Yes. 50,000 generated files, 33,929 distinct pictures (the rest recorded as near-duplicates) |
| Load time | First query after starting 37 s, nearly all of it loading the query encoder from a USB disk; the app starts that load at launch. Mapping the vector file takes about 10 ms |
| Query time | Text: median 495 ms, of which the query encoder (on the processor) about 400 to 455 ms. Image: median 74 ms with models loaded |
| Exact search alone (`cli bench-vectors`) | 200,000 vectors × 1152: 50 ms. 450,000 (eight objects on every photo): 116 ms |
| Memory | The process holds about 4.6 GB with the standard query encoder loaded on the processor. Vector files: 464 MB per 200,000 vectors, mapped, not counted in that |
| Searchable while indexing; several folders; another profile | Yes: two folders searched together while one was being indexed; with the light profile both are reported as left out |
| Self-test and fallback | All four models pass on the card and on the processor in both profiles. A forced failure on the card moves that model to the processor, and the next start remembers it |
| Model download | Run against a local stand-in server only: fresh download, a half-downloaded file continued, a damaged file detected, deleted and fetched again. Not run against the real host |
| Stopped mid-run | The indexing process was killed in the objects stage; the index opened and searched afterwards |

Gold set (`eval/gold.tsv`, 32 queries on 38 pictures: 20 scene, 5 object, 4 text-in-image,
3 kind-of-image; no exact-duplicate type yet):

| | Top result right | recall@10 | MRR |
|---|---|---|---|
| English, standard profile | 32 of 32 | 1.00 | 1.00 |
| Bengali, standard profile | 24 of 32 | 0.91 | 0.81 |
| English, object crops competing with whole pictures | 29 of 32 | 1.00 | 0.95 |
| Bengali, object crops competing with whole pictures | 19 of 32 | 0.88 | 0.70 |

Throughput on the generated 50,000-file folder, measured while other tests used the same PC,
so these are lower bounds:

| Stage | Measured | For 50,000 distinct photos |
|---|---|---|
| 1a: decode, thumbnail, whole-picture vector | 33,929 vectors in 3,184 s, 10.7 a second | about 78 minutes |
| 1b: objects | 10.8 pictures a second (few objects in generated pictures) | about 77 minutes, more with real photos |

Open after this phase:

- Pass 1a is about four times slower than the model alone (27 ms a picture) allows, and it slowed
  from about 22 to about 11 vectors a second during the run. Pictures go to the model one at a
  time; batching and the cause of the slowdown are not yet looked at.
- DINOv2 takes 22 ms a picture in the engine against 8.6 ms in Phase 0; not explained.
- The standard query encoder's 4.6 GB of memory is too much for a PC with 8 GB. The light
  profile, proposed where there is no usable graphics card, is not measured for this.
- A real photo folder, a download from the real host, and a run on a PC without a graphics card.

---

### Phase 3 — Settings, engines and API clients

**Goal:** one place where the engine for each role is chosen, keys are kept, models are managed
and API calls are made, before any feature depends on it. Can run alongside Phase 2.

Tasks:

- [x] Settings file (`settings.json` in the app's config folder, as Dobhashi's `prefs.json`): one
      `Choice { engine, model }` per role, the spending limit, graphics card (auto or off) and CPU
      threads, the switch for sending query text to an API (off), GPS storage and the object
      cap. Defaults are all `local`. Values from an older or hand-edited file are brought
      back into range on load.
      *As built: the file stays in the data folder beside `app.db`, where Phase 1 put it. An
      entry that is missing, of the wrong type or unknown is replaced by its default one at a
      time, so the rest of the file is kept; an engine choice this version does not know goes
      back to "On this PC". With GPS storage off the coordinates are dropped and the place
      name is still recorded.*
- [x] `providers` crate: API implementations of the role traits `Describer`, `Grounder`,
      `Reranker` and `QueryRewriter` (one trait per role, shared with the local models), each
      returning typed results plus provenance; an engine
      registry where each engine states its kind (local or API), its models, its price per unit
      and, for local engines, the model files it needs. A new engine is one file plus one
      registry line.
      *As built: the traits and result types are in `core::roles`. One API call returns the
      caption and the visible text together, so `Describer` has one method, `describe`. Each
      API is one file with its registry entry and a `Chat` implementation; the prompts and
      the reading of answers are shared (`providers::chat`). No local model implements a
      role trait yet (Florence-2 arrives in Phase 4), and the `Detector`, `InstanceEncoder`
      and `JointEncoder` traits left over from Phase 2 are still not cut.*
- [x] Three API clients on `reqwest`, hand-written and small: Anthropic Messages, Google Gemini
      (also its box output and multimodal embeddings) and OpenAI (also its text embeddings). No
      other provider and no custom endpoint.
      *As built: on `ureq`, not `reqwest`: it is the library the model downloader already
      uses, it blocks like the traits do, and the app carries no second HTTP stack or async
      runtime for it. Gemini goes through its Interactions API, OpenAI through Responses.
      The embedding requests and replies are written and tested; nothing calls them until
      Phase 6. Models offered: Claude Haiku 5.5 (default), Sonnet 5.5, Opus 5.5; Gemini 3.5
      Flash-Lite (default), 3.8 Flash; GPT-6 Luna (default), GPT-6.1 Terra.*
- [x] Routing: each role resolves to the engine in Settings. No silent switch; the search-time
      exception for query understanding and reranking is implemented here, with timeouts,
      bounded retries with backoff, and a concurrency limit per API.
      *As built: indexing calls wait 120 s and try up to 4 times (rate limit, overload, no
      answer), waiting what the provider asks or 0.5 s doubling to 8 s; search calls wait 8 s
      and try once; 4 requests in flight per API.*
- [x] Key storage in the OS credential store through `keyring`: save, delete, exists. Keys are
      never serialised to the UI or to files.
- [x] Outbound image policy in one function: downscale, re-encode, strip metadata, check the
      folder's confirmation. Nothing else in the codebase may send image bytes.
      *As built: `providers::outbound::prepare` is the only way to make an `OutboundImage`, and
      the clients take nothing else. The confirmation is stored per folder and checked; the
      dialog that asks for it comes with the first feature that sends pictures (Phase 4).*
- [x] Usage ledger: requests, tokens and estimated cost per API, per day; the spending-limit
      check before a paid run.
      *As built: the check is the `estimate_run` command; no run calls it yet.*
- [x] UI: Settings → Engines (picker per role), API keys (with the retention notice beside each
      field and a Test button), Models on this PC (size, download, verify, delete), Processor
      (Graphics use: Auto or Off, with the detected card's name or "no graphics card found";
      CPU threads), Spending.
- [x] Tests against recorded responses, so CI needs no keys or network.
      *As built: the stored replies (`crates/providers/tests/recorded`) were written by hand
      from each provider's published reference on 2026-12-09, not captured from a live call,
      because the developer side holds no key. They prove the clients against the documents,
      not against the services; the Test buttons, run by the user, prove the rest.*

Local and API in this phase: this is the phase that makes the choice possible. The Test button
beside each key sends a sample image shipped with the app and shows the reply.

**Deliverable:** engine selection that works end to end, with no feature using it yet.

**Exit check, as run on 2026-12-09:**

| Check | Result |
|---|---|
| With fresh settings every role shows "On this PC" | Yes, in the window with an empty data folder; the three fixed roles are listed with them |
| The API clients pass their tests against stored replies | Yes: 23 tests in `providers` (requests, replies, refusals, errors, retries, the limit of requests in flight, routing, the outbound rule, the key store). The replies were written from the providers' reference pages, not captured |
| A caption for the sample image from each API, with the user's keys | **Not run: this is the user's step.** Settings → API keys → Save, then Test, for each of the three |
| With the network disabled: starts, searches, reports the API as unreachable | Partly. Search uses no network and still works with APIs chosen for every role. A request to an address that does not answer is reported as unreachable, without the key in the message (unit test). Not run in the window with the PC offline, which needs a saved key |
| A key is kept only in the credential store | A made-up key saved in the window: shown as saved, the field emptied, not in the page, not in any file of the data folder; deleted again and gone from Credential Manager |
| A hand-edited settings file | An unknown engine went back to "On this PC", 99 objects became 16, the other entries were kept |
| Models on this PC: verify and delete | Verify read the 2.6 GB of the standard profile in 75 s and found it intact; a copy with one byte changed was reported and deleted; Delete removed the files of a scratch copy |

Open after this phase:

- No request has reached a real API. The request layouts come from the reference pages read on
  2026-12-09; two details could not be confirmed there and are read both ways: where Gemini's
  Interactions reply holds its text (`steps` of type `model_output`, or `outputs`) and whether
  its embedding reply says `embedding` or `embeddings`. OpenAI's pages give no picture-token
  factor for GPT-6 Luna and GPT-6.1 Terra, so their estimates assume 1.2.
- `spike-api` (Phase 0 part B) asks other models than the app now offers. The Test buttons do
  the same job from inside the app and replace it.
- The dialog that asks before a folder's pictures are first sent, and the spending question
  before a paid run, are built as checks and have no caller until Phase 4.
- The role traits have API implementations only; the local ones come with Florence-2.

**Exit check:** with fresh settings every role shows "On this PC"; the API clients pass their
recorded-response tests; the user, with their own keys saved in Settings, gets a caption for the
sample image back from each API; with the network disabled the app
starts, searches, and reports the API as unreachable without errors.

---

### Phase 4 — Captions, OCR and keyword search

**Goal:** the text side of the index, written by the describer set in Settings (Florence-2 on
this PC unless changed).

Tasks:

- [x] Local `Describer`: Florence-2-base caption and OCR in the inference actor, ported from
      the Phase 0 spike (`spikes/probe/src/florence.rs`): every part has a GPU path and a CPU path. On the
      GPU (DirectML) the decoder is the two cut files `dec_first.onnx` and `dec_cache.onnx`,
      because DirectML runs the merged file's cached branch wrongly; on the CPU it is the
      merged file. Auto picks per part: image encoder on the GPU, decoder wherever the
      start-up timing is faster. Greedy decoding with the no-repeat rule. The manifest names
      the exact tested file per part and per processor.
      *As built: `crates/inference/src/text_models.rs`. The image encoder runs on the graphics card when it is allowed; the word table and the encoder on the processor. The decoder is the merged file on the processor. The two cut files are optional in `models.toml`: when they are in the models folder and the card is in use, both ways are timed on the test picture at first load, and the card is kept only if it writes the same words faster; the answer is remembered per card. On the development laptop the processor won (15 ms a word against 23). The cut files are not hosted yet, so a download never fetches them. Self-test references for the describer, the text reader and the caption encoder are in `selftest.json`, and all seven models pass on the card and on the processor.*
- [ ] Decoder file: FP32 for the standard profile (same text as the reference, 15 to 20 ms per
      token), 8-bit for the light profile (about 7 ms per token). On the gold set, compare
      search quality with 8-bit captions against FP32 captions; if equal, 8-bit becomes the
      standard.
      *As built: the manifest gives the standard profile the FP32 decoder and the light profile the 8-bit one. **Open:** the gold-set comparison of 8-bit against FP32 captions has not been run.*
- [x] API `Describer` for Anthropic, Gemini and OpenAI: one structured prompt returning caption,
      visible text and tags as JSON, validated and repaired or rejected.
      *As built in Phase 3 (caption and visible text). **Tags are not asked for or stored yet**; the `tags` column stays empty. Indexing now uses the API describer when it is chosen in Settings and the folder's pictures were confirmed for sending. No call to a real API has been made from this code: that test is the owner's, with their keys.*
- [x] In-app language model as a second local describer: **dropped for CPU-only use** (Phase 0
      measured: about 19 s per photo). It may return as an opt-in action on one photo or a reranker
      of the top few results; revisit bulk use only for PCs with a GPU of 8 GB or more.
      *Dropped, as decided.*
- [x] Bengali text in images, by the route chosen in Phase 0: a dedicated local model (PP-OCRv5
      mobile text detector, then EasyOCR's Bengali recogniser, which also reads Latin letters),
      ported to Rust and run only on photos marked as containing text; or an API describer.
      Florence-2 OCR stays for Latin script. The model must first pass on real photos from the
      test folder; if it fails there, the UI says that Bengali text in photos needs an API
      describer.
      *As built: the PP-OCRv5 detector and the EasyOCR Bengali recogniser run from Rust, on the card (fixed widths 256, 512, 1024) or the processor. The detector runs on every picture, because it is fast and no image type exists yet (Phase 5). A line is kept when it is at least 70 % Bengali, has three Bengali letters and scores 0.8 or more; the bar was set on the 26 sign photographs of `spikes/data/bn_real`, where lines read right scored 0.85 and up. On those photographs clean printed words are read right (পার্কিং, পানীয় জল, ওভারটেকিং নিষেধ) and painted or small lettering still comes out as wrong words that pass the bar. Florence-2 is asked for text only when the reader saw a confident Latin line, and anything it writes outside Latin script is dropped: shown Bengali, it answers in meaningless Devanagari.*
- [x] Indexing pass 2, whole images only: describe → store `caption`, `ocr_text`, `tags` (API
      describers only), `text_model` →
      caption embedding on CPU → `cap` space → `assets_fts`.
      *As built: the Text stage of `index_folder`, after Objects. Captions go to `assets.caption`, text to `ocr_text`, the engine and model to `text_model`, the caption's BGE-M3 vector to `cap_vec` and the `cap` space. Captions are written even when the caption encoder's file is missing; a later scan adds their vectors. The keyword index also holds Florence-2's glued words cut apart ("storyMidjourney" is found by "story"), and Bengali letters with two Unicode spellings are folded to one in the index and in the query.*
- [ ] Pass 2 order, because it is the slow pass (Phase 0: 0.5 to 0.7 s per short caption, 7 to
      9 hours for 50,000 photos): a short caption for every photo first; text reading only for
      photos whose image type is screenshot, document or text-heavy; detailed captions as an
      optional later sweep. The UI shows the estimate and what each stage adds to search.
      *As built: one stage writes the caption and the text of a picture together. Text reading is not limited by image type (none exists yet); it is limited by what the text detector finds. Measured on the development laptop: about 1 s for a photo without text, and 3 to 3.4 s a picture on average over the two test folders, which are mostly signs and screenshots. **Not built:** the time estimate in the UI before the stage starts, and the detailed-caption sweep.*
- [x] `assets_fts` and `events_fts` use `unicode61 categories 'L* N* Co Mn Mc'`, and Bengali
      query words go in as prefix queries (Phase 0: the default tokenizer splits Bengali words
      at every vowel sign).
      *As built for `assets_fts` (`events_fts` comes with events in Phase 5). `crates/core/src/keywords.rs` cuts the query into words, drops English filler words, quotes every word and joins them with OR; a Bengali word is also a prefix.*
- [x] Job control: pass 2 over 50,000 photos takes hours on any engine, so it is resumable,
      pausable and runs behind search. For paid describers: cost estimate against the spending
      limit before start. Batch endpoints, with the retention trade-off shown, are the last
      task of the phase and are dropped if time is short.
      *As built: the stage pauses, stops and continues like the others, and search jobs go ahead of it. For an API the Folders screen shows how many pictures wait, the estimated cost and the limit, and asks before the first send; the run stops when it has spent the limit unless the user agreed to go over. Batch endpoints are dropped.*
- [x] Re-describe selected folders with a different engine without touching the vectors.
      *As built: "Describe again…" on the Folders screen and `smriti-cli redescribe`.*
- [x] Text search becomes three lists (SigLIP 2, caption embedding, FTS5 over caption, OCR,
      classes, file name, place) with sanitised FTS5 input.
      *As built: `words` (SigLIP 2), `caption` (BGE-M3, left out when no searched folder has caption vectors or the encoder cannot run) and `keywords` (FTS5 with BM25 weights: text and place 2, caption, classes and tags 1, file name 0.5).*
- [x] `ScoreFusion` as the second `Fusion` implementation.
      *As built, and compared below; not the default.*
- [x] UI: second progress bar, caption and OCR text in the detail panel with their source model,
      snippets in "why it matched".
      *As built: the Folders bar shows the Text stage with its own count; clicking a result opens a panel with the description, the text read in the picture, which engine wrote them and why the picture was found, with the matched words marked. Settings → Engines has a switch for describing, and Settings → Models lists the new files with their licences.*

Local and API in this phase: describing photos works on this PC with no setup (Florence-2, the
default), or through Anthropic, Gemini or OpenAI, which is faster and writes richer captions and
costs about $5 to $20 for a 50,000-photo folder on the cheapest models by list price.

**Deliverable:** searchable captions and text-in-image.

**Exit check:** a query for words printed inside a photo finds it; gold-set results recorded for
SigLIP 2 alone, plus captions, plus FTS5, with RRF and with score fusion, and separately for
local and API captions on the same sample of photos. Fusion method and list
weights are chosen from these numbers.

**Measured** (`smriti-cli eval-text`, the 38 pictures and 32 queries of `eval/gold.tsv`, each
query in English and in Bengali; "first" is the number of queries whose picture came first):

| Lists | English first | English MRR | Bengali first | Bengali MRR |
|---|---|---|---|---|
| Pictures alone (SigLIP 2) | 32 | 1.000 | 24 | 0.809 |
| + captions 0.5, by rank | 30 | 0.950 | 27 | 0.857 |
| + keywords 0.5, by rank | 30 | 0.964 | 24 | 0.809 |
| + captions 0.3 + keywords 0.3, by rank | 29 | 0.929 | 27 | 0.856 |
| + captions 0.5 + keywords 0.5, by rank | 28 | 0.914 | 27 | 0.857 |
| + captions 0.5, by score | 31 | 0.975 | 26 | 0.842 |
| + captions 0.3 + keywords 0.3, by score | 30 | 0.969 | 26 | 0.840 |
| + captions 0.5 + keywords 0.5, by score | 28 | 0.923 | 26 | 0.842 |
| Captions alone | 26 | 0.867 | 24 | 0.821 |
| Keywords alone | 24 | 0.780 | 0 | 0.000 |

What the numbers say. SigLIP 2 alone already puts every English query's picture first on this
set, so any added list can only lower the English score, and it does, by one to four queries.
Captions help Bengali (24 to 27 first): BGE-M3 carries a Bengali query to an English caption.
Keywords alone find nothing for Bengali scene queries, because the captions are in English;
their use is words printed in the picture, which this set barely tests (4 queries).

**Chosen:** fusion by rank (RRF), picture list 1.0, captions 0.3, keywords 0.3. Rank and score
fusion are within one query of each other here; rank fusion needs no assumption about how the
three kinds of score compare, and it is the better of the two for Bengali. **This choice
rests on 38 pictures and should be made again on a real photo folder**, where SigLIP 2 will
not be perfect in English and the added lists have room to help.

The local-against-API caption comparison has not been run: it needs real API calls.

Query time with the three lists, on the development laptop: 636 ms median, of which the
SigLIP 2 query encoder is 442 ms and the caption encoder most of the rest, both on the
processor. The first query after start-up waits for both to load: 57 s from a cold disk,
against 36 s before the caption encoder was added.

Exit check, on the 26 sign photographs and the 38 test pictures together: পার্কিং, পানীয় জল,
ওভারটেকিং নিষেধ, "drinking water", "difficulty level" and "only 48 hours left" each bring the
picture carrying those words to first place, and the result shows the matched words.

---

### Phase 5 — Filters, localization, query understanding, events and reranking

**Goal:** queries that mix what, when and where; boxes on results; events; optional
model-assisted ranking.

This phase grew with the additions from the two articles, so it is built in two parts. **5a**
needs no language model and ships first: the rule-based parser, filters, image type, grounding
and region select. **5b** follows: language-model query understanding, compound queries, events
and reranking. 5b can be cut or postponed without touching 5a.

Tasks (5a: the parser, image type, filters, `Grounder`, region select; 5b: the rest):

- [x] Rule-based query parser: years, months, date ranges, place names from the folder's own
      values, camera names → filters; the rest is the visual query. Bengali digits and month
      names are normalised, and place names match through GeoNames alternate names.
      *As built (5a): `crates/core/src/query.rs`. Years, a month beside a year, ranges ("2019 to 2021", "২০১৯ থেকে ২০২১"), "after", "before", "since", "last year", "this month", "yesterday" and their Bengali forms; Bengali digits and month names; places and camera models, but only those that pictures of the searched folders have, so "Paris" stays a word unless a picture was taken there. Bengali place names come from the line of names the keyword index already holds, and a Bengali name also matches with its case ending (ঢাকায়). A month without a year is not a date. Each filter read from the query is shown as a chip; removing the chip puts its words back into the query. With filters and no other words, the pictures that pass are listed newest first. **Limits:** country names in Bengali are a short fixed list; a camera is recognised by its full model name only.*
- [x] English version of a Bengali query: the `QueryRewriter` call below also returns an English
      version when the query is Bengali; both are searched and fused. Checked on the gold set:
      Bengali queries with and without it.
      *As built (5b): with the rules, the English comes from opus-mt-bn-en inside the app (8-bit, on the processor, 12 to 28 ms a query; 152 MB more to download); with an API chosen for reading the query, from the API. A picture keeps the higher of its two scores against the Bengali and the English wording. Gold set, 32 Bengali queries, right picture first / in the first ten / MRR / median time: as typed 27 / 0.91 / 0.856 / 742 ms; with the English against the pictures **26 / 1.00 / 0.885 / 1200 ms (the default)**; with the English against the captions and keywords too 26 / 1.00 / 0.887 / 1465 ms. So it is not a clean win: the bad misses go (place 23 to 2, 16 to 2, 12 to 1), every right picture is now in the first ten, and two queries lose first place to a wrong translation ("Science Conclusion", "brimming blue suit"); a Bengali query also takes about half a second longer, for the second run of the query encoder. Joining the two rankings by adding scores gave 27 / 1.00 / 0.876, by adding scores scaled to each ranking's best 26 / 1.00 / 0.859. The translator has no graphics-card path in the app: Phase 0 showed one works, with 920 MB of other files, and at this speed on the processor it was not wired.*
- [ ] LLM `QueryRewriter` (the in-app language model if Phase 0 kept it, or an API): one call returning filters, a cleaned visual
      query and up to two caption-style rewrites as JSON; constrained so it cannot add entities or
      numbers that were not in the query; rule-based result used on timeout or invalid output.
      *As built (5b), for the three APIs only: the in-app language model is not offered (Phase 0: 15 to 20 s a query). The API's wording becomes the query (or, for a Bengali query, its English version), its rewrites are compared with the captions, its filters are applied as in 5a. `guard` in `crates/providers/src/chat.rs` drops any wording with a number the query does not have, or, for a query in Latin letters, a capitalised word it does not have; names cannot be checked across scripts. On an error or a timeout the rules' reading is used, with a note. **Not run against a real API:** unit tests with recorded answers only.*
- [ ] Compound queries: the same call also returns up to three sub-queries when the query has
      several parts ("daughter in a red dress on the beach at sunset" → the person and dress, the
      beach, the sunset). Each sub-query is searched on its own, the lists are collapsed per
      photo and fused, and photos that match every part rank above photos that match one. With
      rules only there is no splitting. The idea comes from the MeMo article
      (`no_chunking_no_vector.pdf`), where a planning model breaks a question into smaller ones.
      *As built (5b): each part is searched on its own among the candidates, and a picture is placed by its mean rank over the parts (list "parts"). Parts come only from an API; none has been asked. Measured with parts written by hand (`eval/compound.tsv`, 14 queries on the 38 pictures, `smriti-cli eval-parts`): without parts 14 of 14 first; with the parts list at weight 0.5, 14; at weight 1 or 2, 13. The set is too easy to show a gain, so by the rule below **the parts list is off by default** (`Tuning::parts` = 0). A real folder with harder compound queries is needed to decide.*
- [x] Events: group a folder's photos by gaps in time and distance into events (a trip, a
      party, a day out), stored in `index.db` (`events`, `assets.event_id`). Each event gets a
      summary: by default built without a language model, from its date range, place and the
      most frequent caption words and object classes; with an LLM engine, one written sentence.
      Regrouping is incremental when photos are added or removed.
      *As built (5b): `crates/core/src/events.rs`. A gap of more than 6 hours, or a jump of more than 50 km within an hour or more, starts a new event; days of a trip are joined when both are away from the folder's commonest city, at most 36 hours and 200 km apart; fewer than four pictures are no event. The summary is made without a language model: dates, place, the commonest caption words and object classes. An event's id is the asset id of its first picture, so ids survive a regrouping. **Regrouping is not incremental:** the whole folder is grouped again at the end of a run when its dated pictures, places or captions changed (grouping 50,000 pictures took 6 ms; the writes were not timed at that size). **Not built:** the sentence written by a language model. Checked on a folder of 38 pictures given invented dates and places: the four events planned, the two-day trip joined into one.*
- [ ] Event summaries in search (FTS5 over the summaries): a matching event gives a small bonus
      to its photos that are already in another list, and is shown as a row above the results
      that opens the event. It is not a ranked list of its own, since one large event would fill
      it with hundreds of photos of equal rank. "Why it matched" names the event.
      *As built (5b): events whose title, summary or place names hold every word of the query (its English version for a Bengali query) are shown above the results, three at most, and open as that event's pictures. The bonus for their pictures is built (list "event") and **off by default** (`Tuning::event` = 0): no real folder with events and event-level queries was at hand to show that it helps.*
- [x] UI: an Events view of the selected folder, and "more from this event" on a result.
      *As built (5b): Gallery has Pictures and Events; an event opens in Search as a filter chip with its pictures in the order they were taken, and can be searched within. A result that belongs to an event has "More from this event".*
- [ ] Image type: label each image as photo, screenshot, document or graphic by comparing its
      stored whole-image SigLIP 2 vector with the text vectors of a few fixed label phrases, and
      store the label and its margin in `assets.kind`. No new model and no re-embedding; it runs
      over the vectors already in the index. Images with a small margin stay unlabelled. Exposed
      as a filter chip ("screenshots only", "hide documents") and understood by the query parser
      in English and Bengali. Accuracy is checked on a hand-labelled sample of a few hundred
      images before the filter is shown by default.
      *As built (5a): `crates/pipeline/src/kinds.rs`, a Kinds stage after the vectors, two phrases per kind, label kept when the best kind leads the second by 0.01 or more. The parser applies it only when the query says so outright ("only screenshots", "no documents", "স্ক্রিনশট ছাড়া"); in "a screenshot of a web page" the word stays a word. **The accuracy check is far short of the plan:** 64 test pictures, judged from their captions and not one by one by eye. 55 got a label and 9 stayed without; of the 55, three are wrong (a subway sign and a logo called screenshots, a quote card called a screenshot rather than a graphic) and one is arguable. The filter is in the UI because it acts only when asked for; the few-hundred-picture check on a real folder is still owed.*
- [x] Filters as SQL producing the allowed set; `facets()` for years, places and cameras; filter
      chips in the UI that the user can remove.
      *As built (5a): `IndexDb::allowed` and `facets`; the allowed set is intersected with the pictures whose file is still there and limits all three text lists and both image lists. The Search screen has a filter bar (year, place, camera, kind) fed by the facets of the searched folders; a list with nothing in it is not shown.*
- [ ] `Grounder`: local Florence-2 phrase grounding, plus a Gemini implementation (Claude and
      GPT only if their boxes prove usable); lazy, only for visible results that matched as whole images, streamed to
      the UI and cached per asset and query.
      *As built (5a), in part: Florence-2 phrase grounding runs from Rust (`Engine::ground`), and the Gemini, Claude and GPT grounders of Phase 3 are reached through the same command when one is chosen in Settings. **It points at one result, when the user opens it**, not at every visible result: a picture takes about two seconds (Phase 0), and results whose object vectors already matched the words have their box from Phase 2 at once. Answers are kept for the session, not in the index. On this PC the phrase must be in English. Whether Claude's and GPT's boxes are usable is untested (no API call has been made).*
- [ ] `Reranker`: an optional step, off by default, that gives the top 20 thumbnails and the
      query to a vision model (an API, or the in-app language model if its image input and speed
      allow) and reorders them; results appear first and reorder afterwards.
      *As built (5b), for the three APIs only (Phase 0: the in-app model takes about 19 s a picture). Off by default. The results are shown first; the first 20 thumbnails then go to the chosen model and the list moves when the answer comes, with the model's name and the seconds it took. Every folder the thumbnails come from must be confirmed for sending. **Not run against a real API,** so the gold-set numbers with and without reranking, and its latency, are still owed.*
- [x] Region select on the query image in search by image.
      *As built (5a): a rectangle dragged on the query picture becomes the query, beside the object boxes of Phase 2.*

Local and API in this phase: query understanding defaults to rules and grounding to Florence-2,
both on this PC; each can be switched to an API in Settings. Reranking is off by default; it has
a local engine only if the in-app language model passed Phase 0, and otherwise needs an API.
Event grouping and the default summaries need no language model. Compound-query splitting needs
an LLM engine (in-app or API).

**Deliverable:** natural queries with filters, and boxes that explain matches.

**Exit check:** "beach 2023" and "সমুদ্র সৈকত ২০২৩" restrict to 2023 with the rules alone and with an LLM engine; boxes appear on
visible results within a few seconds (end of 5a). For 5b: gold-set numbers with and without
reranking, with its added latency recorded, so the default can be decided. The gold set gains compound queries and
event-level queries, and results are recorded with and without sub-query splitting and with and
without the event bonus; each stays on by default only if it helps.

**State of the phase.** 5a and 5b are built. What a model on this PC can do is tested: the
English version of a Bengali query, events, the Events view. What needs an API is built and
tested only against recorded answers, because no API call has been made: query rewriting,
compound queries from the API's split, reranking. Two things are off by default under the
rule of the exit check ("on only if it helps"), because the test set could not show a gain:
the parts list of a compound query and the event bonus. Not built: event summaries written
by a language model, and incremental regrouping.

5a exit check: "beach 2023" and "সমুদ্র সৈকত ২০২৩" both read as the words plus the year 2023
(unit tests), and on the test folders "sign 2023" and "সাইনবোর্ড ২০২৩" return only the one
picture taken in 2023. With an LLM engine: not run, no API call has been made. A box on an
opened result: only the first call was timed in this build, 12 to 30 s with the model
loading; Phase 0 measured about 2 s a picture once it is loaded.

---

5b exit check: Bengali queries with and without the English version are in the task above.
Compound queries with and without their parts: 14 of 14 against 13 or 14 of 14. Reranking
and the event bonus: not measured (no API call; no real folder with events).

---

### Phase 6 — API embedding spaces

**Goal:** optional embedding spaces from an API, next to the local ones. This is the smallest
phase and the first to drop if time is short: it adds nothing the local index lacks except a
possible quality gain that has not been measured.

Tasks:

- [ ] A `JointEncoder` implementation for Gemini multimodal embeddings, as an additional joint
      space stored in `extra_vecs` (flat
      per-image price, about $6 for a 50,000-photo folder at list price). Anthropic and OpenAI
      have no image embedding, so there is nothing to build for them here.
      *As built: the space `gemini-pictures` (`crates/providers/src/spaces.rs`), gemini-embedding-2 at 768 numbers a vector, brought to length one here. One vector per picture, made from the stored thumbnail through the one function that may send a picture; objects get none, so the boxes of a text search still come from SigLIP. The vector is keyed by the picture (asset id), not by the item as first drawn, so it outlives a change of the local model profile. One request per picture, four in flight: the batch route was not used because it could not be checked without a key. **Not run against the real API.***
- [ ] `TextEncoder` implementations for OpenAI and Gemini text embeddings, as an additional
      caption space, each
      with its own name and dimension.
      *As built: `gemini-captions` (768), `openai-captions-small` (1536) and `openai-captions-large` (3072), each a space of its own. A caption that is written again loses its vector in these spaces, and the space counts as incomplete until "Build the rest". **Not run against the real APIs.***
- [x] Space management: create, build in the background, show coverage, switch the active space
      per search type, delete. The local spaces cannot be deleted.
      *As built: Settings → Embedding spaces. A build is a run of the folder like a scan (same progress, Stop, one run per folder at a time); a stopped or failed run keeps its vectors and the next one makes only what is missing. A picture the API declines gets a vector of zeros so that the space can be complete, and is never found through it. Deleting removes the vectors and the search file on this PC; the screen says nothing is deleted at the provider. The store refuses to delete `sem`, `inst` and `cap`. The active space is one setting for all folders, per list: query against the pictures, query against the descriptions. Search by image always uses the local models: it would have to send the query picture. Pictures added by a later scan are not sent on their own; the space shows as incomplete until it is built further.*
- [x] Search routing: the space chosen in Settings is used when it is complete and the API is
      reachable; otherwise the local space answers, with a visible note.
      *As built: `ask_spaces` in `src-tauri/src/space_commands.rs`. A space answers only if every folder searched has it, made with the model this version uses, with a vector for every picture, and query text may be sent, and the API answers in 8 seconds (one try). Otherwise the model on this PC answers that list and the note says which space did not and why. Folders are never mixed: scores of two spaces cannot be compared. When a space answers, the results say so by name.*
- [x] Stale-space handling when a provider retires or changes a model.
      *As built: a space records its model and vector size. If this version names another model for it, or does not know the space at all, it is shown as stale, is not searched, cannot be built further and can only be deleted. A reply of another size than the space's is refused ("the model may have been changed") and the local model answers. A model retired at the provider while this version still names it shows as the API's error in the search note; nothing marks the space by itself.*

Local and API in this phase: the constraints are shown when a space is created: every photo in
the folder is sent once, the space cannot be searched offline, and it is tied to one model.

**Deliverable:** selectable embedding spaces with honest status.

**Exit check:** a Gemini joint space builds for a confirmed folder and answers a text query; with
the network disabled the same query is answered from the local space with a visible note;
gold-set comparison of local against API spaces recorded.

---

**State of the phase.** Everything is built. What can be tested with no key is tested:
- the clients against stored replies (`embedding_spaces_through_the_router`): the request sent,
  length one, the ledger entry, an unconfirmed folder sends nothing, a reply of the wrong size,
  no key, no network;
- building, stopping, continuing and deleting a space with a stand-in encoder
  (`a_space_is_built_stopped_continued_and_deleted`);
- the whole path from the index to a ranked result without the API (`smriti-cli space-check`):
  the folder's own picture vectors are copied into a space, and all 64 gold queries come back
  with the same 20 pictures in the same order as from the local space;
- in the window: with `gemini-pictures` chosen and not built, a search is answered by the
  local model with the note "…has not been built in every folder searched, so the picture
  model on this PC answered"; with query text not to be sent, the note says that instead.

**Exit check: open.** No request has been made to Gemini or OpenAI, so three things are owed and
need a key: that a Gemini space builds in a confirmed folder and answers a query; the same
query with the network off (the fallback is tested with a stand-in for the network, not by
pulling the cable); and the gold-set comparison, for which there is `smriti-cli eval-spaces
<folder id>`: it prints the gold set with the local models and with each complete API space.
Until that comparison exists, nothing says an API space finds pictures better, and the
settings screen says so.

---

### Phase 7 — Hardening and packaging

**Goal:** something that can be installed on another Windows machine and trusted with real folders.

Tasks:

- [x] Crash safety: kill during pass 1, pass 2 and an API job; restart resumes with no
      half-written assets.
      *As built: `smriti-cli check <id>` (`IndexDb::check`) looks for anything half-written: the database's own integrity check, files without a picture and pictures without a file, pictures marked as done that lack a vector, objects of pictures not marked as done, descriptions marked as written that are missing, vectors of an API space that belong to no picture, and thumbnails. Checked by killing the process (not cancelling it) on a folder of 638 files, 624 distinct pictures: once while the pictures were being catalogued (192 written), once in the object pass (168 of 624 done), once while describing (14 of 624 done). After each kill the check found nothing, and the next run went on from there to 624 of 624 with nothing redone. **An API job was not killed** (no key here); what stands in for it is the test `an_api_that_fails_mid_run_stops_describing_and_loses_nothing` and the space build test of Phase 6, both with a stand-in for the API.*
- [x] Folder watching with `notify`; moved, deleted and modified files; missing-root handling.
      *As built: `src-tauri/src/watch.rs`. While the app is open each added folder is watched. A change to a picture, RAW or video file, or to a sub-folder, marks the folder; after 5 seconds without a further change (or 60 seconds of continuous change) the window is told and scans the folder again, and the scan works out new, moved, changed and deleted files as it always has. A change that arrives during a run causes one more scan when that run ends. A scan started this way uses the models on this PC only: it never sends pictures to an API. A folder whose root has gone is shown as not there within 3 seconds, and is scanned when it is back. The switch is on the Folders screen ("Keep the indexes up to date", on by default). Changes made while the app is closed are found by the next scan the user starts, not by the app at start-up. Checked in the window: a file added (1 new), a file renamed (1 moved), a file deleted, the folder renamed away and back, the switch off and on.*
- [x] Model profiles: switch profile and re-embed only the affected space (download, verify
      and delete are already in Settings from Phase 3).
      *As built: `IndexDb::clear_space`, `items_without`, `set_item_vectors`. A space whose model differs from the one in use has only its own vectors cleared. For the picture-and-text space (the one the two profiles differ in), the next scan embeds each whole picture again and then each stored object from its stored box; the detector does not run again, and the second vector set, the classes, the descriptions and every API space are kept. Checked on the 38-picture folder, standard to light and back: 84 vectors remade each way, the other 84 and the 38 captions untouched, the index check clean, the gold set as before.*
- [x] GPU runtime handling: ship the runtime chosen in Phase 0 beside the exe, list the graphics
      cards found, prefer the dedicated one, fall back to the CPU cleanly.
      *As built in Phases 1 to 3 and confirmed here: the installer carries `onnxruntime.dll`, `DirectML.dll` and `onnxruntime_providers_shared.dll`; Settings → Processor lists the cards, largest dedicated memory first; DirectML is asked for the high-performance card; a model that fails to load or fails its self-test on the card runs on the processor and Settings says so. The start of the app now writes the cards and the provider check to the log. Seen on one PC only (RTX 3050 Ti with Intel UHD).*
- [ ] NSIS installer, per user, no administrator rights; models are downloaded from inside the
      app, as in Dobhashi; app updater decision. Uninstall asks whether to keep the indexes and
      models.
      *As built: `tauri.conf.json` sets the per-user install mode, the licence page and the two text files; `cargo tauri build` makes the installer. Uninstall: the uninstaller's own box "Delete the application data" removes `%LOCALAPPDATA%\com.korpustech.smriti` (indexes, models, settings, log) when ticked and keeps it when not; `src-tauri/installer-hooks.nsh` makes the same box remove the three API keys from the Windows Credential Manager. Updater decision: none in this version, as in Dobhashi; a new version is a new installer from korpustech.com, installed over the old one, which keeps the data. **Not ticked because the installer was built and never run:** installing, uninstalling and the hook are untested.*
- [ ] Installer signing, done the way Dobhashi's and Shruti's installers are: an unsigned
      installer shows a Windows SmartScreen warning on other people's PCs.
      *Not done. Dobhashi's `tauri.conf.json` has no signing settings, so there was nothing to copy. Signing needs KorpusTech's certificate, which is the owner's to supply; the build is unsigned.*
- [x] Freeware terms (`LICENSE.txt`, modelled on Dobhashi's: free of charge, closed source,
      downloaded only from korpustech.com), shown by the installer and under Settings → About.
      *As built: `LICENSE.txt` at the repository root, shown by the installer (`licenseFile`), installed beside the program, and shown under Settings → About → Terms of use. The wording follows Dobhashi's with the clauses about videos replaced by ones about pictures and the optional APIs. It is a draft written without a lawyer.*
- [x] `THIRD-PARTY-NOTICES.txt` and Settings → About → Components and licences: every model and
      library with its licence, the Gemma terms of use if the language model is offered, and
      the GeoNames attribution. A licence audit of the full dependency tree (`cargo-deny` or
      similar) fails the build on AGPL, GPL or non-commercial terms.
      *As built: the notices file lists what the installer carries, the models downloaded, the GeoNames attribution (also in a line on the About page) and the three APIs; Gemma is not offered, so its terms are not there. The audit is a test, `crates/cli/tests/licences.rs`: it reads the licence of all 608 packages in the dependency tree (every platform, build and test dependencies included) from `cargo metadata` and fails on any that cannot be met with the accepted list (MIT, Apache 2.0, BSD, ISC, Zlib, BSL, Unicode, CC0, Unlicense, MPL 2.0, CDLA-Permissive). It passes. It reads what each package declares; the JavaScript packages (React, TanStack Virtual, Tailwind, all MIT) and the model licences were checked by hand and are not covered by the test.*
- [ ] Hardware fit for other people's PCs: at first run the app reads the graphics card and
      memory and proposes a profile: the standard one (SigLIP 2 So400m) or a light one (SigLIP 2
      B/16, smaller downloads) for PCs with a weak or no graphics card. Tested on at least one PC
      with integrated graphics only, and the minimum requirements are written on the download page.
      *As built: the proposal (Phase 3) now reads the PC's memory as well: standard needs a usable graphics card with 3 GB or more and 12 GB of memory, anything else gets light. The requirements for the download page are in the README ("What it needs"). **Open:** no PC with integrated graphics only was available; the nearest check is the light profile with Graphics use Off on this PC.*
- [ ] A full run on a real 50,000-photo folder: both passes, pause and resume, search during
      indexing, memory and disk use recorded (thumbnails alone are expected to take 1 to 2 GB).
      *Open. No real folder of that size is on this PC; the generated 50,000-file folder of Phases 1 and 2 has small synthetic pictures and says nothing about hours, memory or thumbnail size for real photos.*
- [x] Security review of the Tauri capability set, the asset-protocol scope and the outbound image
      policy; logging with keys and image data redacted.
      *Review: the window has `core:default` and `dialog:allow-open` only; no shell, file-system or HTTP permission, and the page's policy allows connections to the app itself alone, so the page cannot reach the network. Files are reached through commands that check the path against the index, and through the asset protocol, whose scope is the indexes, the cache and the added folders. One thing found and left: a folder removed in the app stays readable by the page until the app is closed (forbidding it would also block adding it again in the same session). Outbound pictures: unchanged from Phase 3 (resized, metadata stripped, per-folder confirmation); a scan the app starts by itself sends nothing. Logging: `src-tauri/src/log.rs` writes `logs/smriti.log` in the data folder (start, hardware, each scan's start and outcome, space builds, watching, a crash's reason; 1 MB, one older file kept). Every line passes a filter that removes anything shaped like a key, the word after `Bearer` or `x-api-key`, a `key=` in an address, and any run of 40 or more letters and digits (encoded data, checksums); file paths of failed pictures do appear. Settings → About opens the log folder.*
- [ ] Confirm the workspace still compiles for macOS (run-time testing is Phase 9).
      *Not done: this PC has no macOS target or Apple toolchain, and SQLite and the other C parts need one to cross-compile. The licence audit does cover the macOS-only dependencies.*

Local and API in this phase: API failure modes are exercised deliberately (revoked key, rate
limit, no network mid-job), and each one pauses the job with a clear message.
*As built: exercised with a stand-in for the API, not a real one. A describer that fails after five pictures with a refused key, the rate limit, no credit, no network or an overloaded server stops the describing stage with the API's message, keeps all five descriptions (an answer that arrives as the stage stops is now written too, since it is paid for), leaves the scan itself done, and the next run asks only about the seven pictures still waiting. The client's mapping of HTTP 401, 402, 403, 429 and 5xx to these cases is tested in Phase 3. With real keys this is the owner's to run.*

**State of the phase:** built and checked on the development PC. Open: the installer has not
been run, it is unsigned, no second PC and no integrated-graphics PC was used, no real
50,000-photo folder was indexed, and nothing was sent to a real API.

**Deliverable:** a signed-off installer build.

**Exit check: open.** A fresh Windows machine installs, downloads models, indexes and searches with no
developer tools present, with every engine local; a PC without a dedicated graphics card does the
same on the light profile; pulling the network cable during an API job
loses nothing.

---

### Phase 8 — Scale and tuning

**Goal:** settle the open design questions with numbers, and look past the 50,000-photo size.

Tasks:

- [x] Benchmark flat search at 350 k and 1 M items on this CPU (f16 is already in from Phase 2);
      int8 or binary quantisation with rescoring, with recall measured on image embeddings.
      *As measured: 54 ms at 350,000 vectors and 162 ms at 1,000,000 (standard profile). 8-bit
      and 1-bit vectors with a second look lose nothing from a shortlist of 100 on 33,929 real
      vectors, and are not adopted: there is nothing to gain at these times. Recall at 350,000
      or more real vectors was not measured; no such index exists here.*
- [x] Decide from the gold set whether object vectors stay in text search; revisit the object cap.
      *As measured: with objects in the ranking 29 English queries are right instead of 32
      (picture list alone); they stay out. The cap stays at 8 without evidence either way: no
      test picture has more than 6 objects.*
- [ ] Compare DINOv2-base with DINOv3 ViT-B (after its licence is read and accepted) and SigLIP 2
      B/16 with So400m; adopt only on a measured gain.
      *SigLIP 2 done: So400m alone puts 32 English and 27 Bengali queries right, B/16 30 and
      26, at 416 ms against 118 ms for the query encoder; both stay where they are. DINOv3
      not done: its licence has not been read and accepted, so nothing was downloaded.*
- [x] Calibrate per-space similarity cut-offs; tune list weights per query type.
      *As built: a caption counts from a similarity of 0.55, a picture from 0.02 (standard) or
      0.04 (light). Gold set on the standard profile: English 29 to 30, Bengali 26 to 28, and
      5.6 pictures instead of 38 for a query about something no picture shows. The weights
      stay at 1, 0.3 and 0.3 and there are none per type of query: on these 38 pictures every
      added list lowers the score, and the set has too few queries of the kind those lists are
      for to decide against them.*
- [x] Graph index (`usearch` or `hannoy`) behind `VectorIndex`, only if the benchmarks require it.
      *Not required: see the first task.*

**Deliverable:** `docs/TUNING_RESULTS.md` and the resulting default profile.

**State of the phase.** Measured and recorded in `docs/TUNING_RESULTS.md`. Every quality
number rests on the 38 gold pictures; none on a real photo folder. Open: DINOv3 (licence), and
the list weights, which are to be measured again on a real folder.

**Exit check: open.** Every default in the profile is backed by a recorded measurement, except
the object cap (nothing here reaches it) and the instance model (DINOv3 not compared).

---

### Phase 9 — macOS port (postponed)

> **Postponed on 11 December 2026.** Smriti ships for Windows only for now; there is no Mac to
> build or test on. Nothing in this phase was started. The platform module stays as it is,
> so the port remains a phase and not a rewrite.

**Goal:** the same app on macOS, without changing anything above the platform module.

Tasks:

- [ ] Execution providers: CoreML → CPU probe; measure every default model on Apple Silicon;
      check that each model's operators run on the GPU or Neural Engine and that outputs match
      the Windows reference.
- [ ] Credential storage through the macOS Keychain; app data and index paths; folder access
      permissions and security-scoped bookmarks for user-selected folders.
- [ ] Bundle as a signed and notarised `.dmg`; model download on first run as on Windows.
- [ ] Re-run the gold set and the crash-safety checks on macOS.
- [ ] Decide whether an index built on Windows can be opened on macOS (vectors are portable;
      a different execution provider can change them slightly).

Local and API in this phase: the API clients are plain HTTP and need no changes. The local
engines are the work: each model is re-checked on CoreML or the CPU.

**Deliverable:** a notarised macOS build.

**Exit check:** a fresh Mac installs, indexes a folder and passes the gold set within a small
margin of the Windows numbers.

---

## 4. After the planned phases

In rough order of value:

1. "Similar photos" and burst grouping from the existing embeddings and pHash (events are
   already in Phase 5). **Done** as "Similar shots" in the Gallery: pictures taken within two
   minutes that look alike. Measured on simulated repeat shots only; see TUNING_RESULTS.md.
2. People search: face detection, embeddings and clustering, as its own pipeline.
3. Ask-style search: an LLM plans the query, retrieval runs locally, a vision model reads the top
   results and answers. Built on the engine layer; slow, so it sits beside normal search.
4. RAW decoding, after its licence questions are decided.

---

## 5. Risks carried by the plan

| Risk | Phase it surfaces | What happens if it goes wrong |
|---|---|---|
| Pass 2 with Florence-2 is slow: 7 to 9 hours of short captions for 50,000 photos as measured, about double for detailed ones (the generation loop itself works, Phase 0) | 0, 4 | Short captions first, text reading only where the image type calls for it, detailed captions optional; FP32 or 8-bit decoder, never FP16 on the CPU; resumable and behind search; an API describer for users who want it sooner |
| Upstream model files can be malformed (seen: the Florence-2 FP16 merged decoder) | 0, 2, 4 | Every file is pinned by commit and SHA-256 and tested before it enters the manifest; KorpusTech hosts its own copy of any file that needed a repair |
| Neither GPU provider runs a model well | 0 | That model runs on CPU or is swapped for its listed alternative |
| DETR-family detector misbehaves under ONNX Runtime | 0 | D-FINE-S. The YOLO models are AGPL and cannot ship in closed-source freeware, so there is no third fallback; without a detector the app still searches whole photos |
| Hand-written preprocessing differs subtly from the reference | 0, 2 | Caught by parity tests; a failing model does not ship |
| The in-app language model is too slow, too large, or cannot take images from Rust | 0 | It is not offered, or offered for query understanding only; reranking and Bengali text reading are then API-only |
| A 50,000-photo folder takes too long to index or too much memory | 0, 2 | Pass 1a gives text search first; f16 vectors and the object cap from Phase 2; a smaller DINOv2 input for crops; indexing is resumable and the folder is searchable meanwhile; pass 2 can be skipped or sent to an API |
| First-run model download is roughly 4 to 8 GB (an estimate from model sizes), and a 50,000-photo index takes roughly 5 to 6 GB of disk | 2, 7 | Sizes shown before download; models fetched in the order needed; index size shown per folder |
| Phase 5 is the largest phase after the additions | 5 | Split into 5a and 5b; 5b can be postponed |
| HEIC decoding depends on codecs that not every Windows PC has (the HEVC extension is a separate, sometimes paid, Store download) | 0, 1 | Checked in Phase 0; the app detects the missing codec and says what to install; shipping `libheif` is the alternative, with its LGPL and patent questions |
| Users' PCs are weaker than the development laptop (measured: with no usable GPU, pass 1a on 50,000 photos takes about 3 hours on the light profile and pass 1b about two and a half days) | 2, 7 | DirectML works on any graphics card; CPU fallback; a light profile in which pass 1b is optional or capped at fewer objects per photo; minimum requirements published |
| RAW files and videos in a folder are not decoded | 1 | Skipped files are counted and shown |
| Sub-query splitting or the event list makes ranking worse, not better (neither is tested for photo search) | 5 | Each is measured on the gold set and can be switched off; neither changes the index |
| Image-type labels are wrong often enough to hide wanted photos | 5 | Untested; checked on a labelled sample first; low-margin images stay unlabelled; the filter is never applied unless the user or the query asks for it |
| Vision LLMs return malformed JSON or invented text | 4, 5 | Schema validation, one repair attempt, then the item is marked failed and listed for retry |
| API prices, model names and retention terms change | 3 onward | Model lists and prices are data, not code; estimates are labelled as estimates |
| `ort` is still a release candidate | all | Exact version pin; thin own model code keeps upgrades small |
| Bengali retrieval or Bengali OCR is weaker than English (seen with SigLIP 2 B/16 in Phase 0; So400m not tested yet) | 0, 2, 4, 5 | So400m and BGE-M3 are already the defaults; an English version of the query is searched too when a language model is in use (5b); Bengali OCR route decided in Phase 0 |
| A model runs on the GPU without error but gives wrong output (seen: RF-DETR Small FP16 on DirectML) | 0, 2, 7 | Precision chosen per model; self-test against stored reference outputs on each PC, falling back to FP32 and then the CPU |
| SigLIP 2 So400m is too slow or too large on 4 GB | 0 | Fall back to B/16; its Bengali cost is real (Phase 0), so the English-version step matters more there |
| Windows-only assumptions block the macOS port | 1 onward | Platform module and a macOS compile check from Phase 1 |

## 6. Decisions made, and what is still open

Decided:

- The largest folder is about **50,000 photos**. f16 vectors, the object cap and a test at that
  size are in Phase 2; a full real run is in Phase 7.
- **No Ollama, no LM Studio, no local server.** Local models run inside the app, as in Dobhashi.
- API providers are **Anthropic, Gemini and OpenAI** only.
- **Settings decide** the engine for each role, and **every default is local**.
- **Each and every local model works on the GPU and on the CPU.**
- **The app checks for a graphics card at start-up; Graphics use in Settings is Auto by
  default** and follows that check.
- **The window opens maximized.**
- The app is **KorpusTech freeware** for public download, like Shruti and Dobhashi.
- **HEIC is supported** from the first version.
- **Testing order:** local models first, by the developer side; API checks by the user with
  their own keys.

Still open, and answered by Phase 0 rather than by a choice now:

1. Whether the optional in-app language model (about 3 GB) is worth offering, and for which roles.
2. How Bengali text inside photos is read on this PC, if at all.
3. DirectML or CUDA; SigLIP 2 So400m or B/16; the DINOv2 input size for crops; f16 or f32.

Needed from the user:

1. **A test folder** of about 1,000 real photos for Phase 0 and the gold set, and later a real
   folder near 50,000 photos for the full run in Phase 7.
2. **Bengali and English test queries with judgements.** About 30 to 100 queries, and for each
   one which photos are right answers. Only the user can write the Bengali ones as they would
   really type them, and judge the results.
3. **A few HEIC files in the test folder,** straight from an iPhone, including a portrait one
   and a Live Photo or burst if available.
4. **Running the API checks.** The user runs `spike-api` (Phase 0 part B) and the Phase 3 Test
   buttons with their own Anthropic, Gemini and OpenAI keys and reports what came back. Local
   testing comes first and does not wait for this.
5. **How Dobhashi's and Shruti's installers are signed,** so this one is done the same way.
