# Smriti (স্মৃতি)

AI-driven image search for your own photo folders, as a desktop app. Everything runs on your
PC by default: no account, no server, no photos uploaded.

Smriti is being built by KorpusTech in Rust and Tauri 2. The app so far (Phases 1 and 2) adds
folders, indexes their pictures with models that run inside the app, and searches them by
text, in English or Bengali, and by image. Captions, text inside pictures, the optional API
engines and the installer's finishing come in later phases. The repository also holds the
design, the plan and the Phase 0 experiments that test the design on real hardware.

## What it will do

- **Search by text**, in English or Bengali: "a woman sitting on a rooftop", "ছাদে বসে থাকা একজন নারী".
- **Search by image:** find the same object, place or scene in other photos.
- **Filters:** date, place, camera, and type of image (photo, screenshot, document).
- **One index per folder.** Each folder you add gets its own index, sized for folders of
  about 50,000 photos.
- **JPEG, PNG, BMP, WebP and HEIC.**
- **Local by default.** The models run inside the app through ONNX Runtime; there is no
  Ollama, LM Studio or other local server to install. Anthropic, Gemini and OpenAI can be
  chosen per task in Settings by users who want them and supply their own key.
- **Windows first,** macOS later.

## How it works

Indexing runs in passes, so search is usable early:

| Pass | What it adds | Models |
|---|---|---|
| 1a | Text search over whole photos | SigLIP 2 |
| 1b | Object-level matches and search by image | RF-DETR, SigLIP 2, DINOv2 |
| 2 | Captions, text inside images, keyword search | Florence-2, BGE-M3 |

A query is answered from several lists (image-text similarity, caption similarity, keywords,
filters) that are fused into one ranking. Vectors are stored as 16-bit floats and searched
exactly; no approximate index is needed at this size.

The full design is in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Status

| Phase | Content | State |
|---|---|---|
| 0, part A | Run every default model from Rust, measure speed and correctness | Done, apart from real iPhone HEIC files |
| 0, part B | Optional in-app language model, Bengali translation and text reading, API checks | Local tests done; API check and real-photo tests open |
| 1 | App skeleton, folder indexes, scanner, gallery | Done, apart from tests on a real photo folder |
| 2 | Local models in the app, indexing with them, search by text and by image | Done on the test sets; a real photo folder and the model download from the server are untested |
| 3 | Engine per role in Settings, API keys, the Anthropic, Gemini and OpenAI clients, usage ledger | Built and tested against stored replies; no call to a real API has been made yet |
| 4 | Descriptions, text in pictures (English and Bengali), keyword search, three-list text search | Built and tested with the local models on the test sets; the API describers and a real photo folder are untested |
| 5a | Dates, places, cameras and kinds read out of the query (English and Bengali), filters, picture kinds, pointing at a phrase, region select | Built and tested with the local models on the test sets; picture kinds are checked on 64 pictures only |
| 5b | A Bengali query also searched in English, events, and (with an API) query rewriting, compound queries and reranking | Built. The English version and events are tested with the local models; everything that needs an API is tested against recorded answers only |
| 6 | Embedding spaces from an API (Gemini for pictures; Gemini and OpenAI for captions) beside the local ones | Built. Tested without a key only; no request has been made to an API, and whether such a space finds pictures better is not measured |
| 7 | Hardening and packaging: folder watching, a profile switch that re-embeds one space, crash checks, log, terms and licences, installer | Built; the installer is unsigned and has not been run on another PC, and no real 50,000-photo folder was indexed |
| 8 | Scale and tuning: search timed at 1,000,000 vectors, smaller vectors, objects in text search, the two picture models, similarity floors, list weights | Measured on the 38 gold pictures, not on a real folder; DINOv3 not compared (its licence is unread) |
| 9 | macOS | Postponed: Windows only for now |

- [docs/USER_MANUAL.md](docs/USER_MANUAL.md): how to use the app. The same text is the Help screen (F1). In Bengali: [docs/USER_MANUAL.bn.md](docs/USER_MANUAL.bn.md); the Help screen switches between the two.
- [docs/PLAN.md](docs/PLAN.md): the phase-by-phase plan.
- [docs/PHASE0_RESULTS.md](docs/PHASE0_RESULTS.md): what was measured, including what failed.
- [docs/TUNING_RESULTS.md](docs/TUNING_RESULTS.md): the defaults of search and the measurement behind each.
- [models.toml](models.toml): the model files that were tested, each pinned to a commit and a
  SHA-256 checksum.

Some Phase 0 results on the development laptop (RTX 3050 Ti 4 GB, i7-11800H), for a folder of
50,000 photos, model time only:

- Text search over whole photos is ready after about 20 minutes.
- All of pass 1 takes about four and a half hours.
- Short captions take about nine hours in the background.
- A query over 350,000 stored vectors takes about 20 ms.

## Repository layout

```
docs/             plan, architecture, Phase 0 results
crates/           the application's libraries
  core/           pure types and rules, no I/O
  platform/       what differs between Windows and macOS: data folder, system codecs, graphics cards
  store/          app.db (folder registry) and one index.db per folder
  pipeline/       scan, guard, decode, thumbnail, vectors, objects, write
  inference/      ONNX Runtime: the model threads, self-test, model files and their download
  search/         search by text and by image over one or several folders
  providers/      engine registry, API keys, routing, and the Anthropic, Gemini and OpenAI clients
  cli/            smriti-cli: the same store and pipeline without a window
src-tauri/        the Tauri 2 app: state, commands, window
ui/               Vite + React + TypeScript
models.toml       tested model files with checksums
spikes/           Phase 0 experiments
  probe/          Rust: image and text encoders, detector, Florence-2, decode benchmark,
                  Gemma text, Bengali to English translation
  scale/          Rust: flat search benchmark at 350,000 vectors
  heic/           Rust: HEIC decoding through Windows' own codecs
  api/            Rust: one test request to Anthropic, Gemini and OpenAI (keys from the environment)
  tauri-spike/    a minimal Tauri 2 window
  py/             Python reference and comparison scripts
  get_models.sh   resumable model download
reports/, research_notes/   the model survey behind the design
```

## Running from source

On a Windows PC, from the repository folder in PowerShell.

**Once:**

1. Install [Rust](https://rustup.rs) (stable), [Node.js](https://nodejs.org) (LTS) and the
   Tauri CLI:

   ```powershell
   cargo install tauri-cli
   ```

2. Put Microsoft's DirectML build of ONNX Runtime 1.24 in `third_party/onnxruntime-directml/`:
   the three files `onnxruntime.dll`, `DirectML.dll` and `onnxruntime_providers_shared.dll`.
   Without them the app opens, and no model runs.
3. Install the window's packages:

   ```powershell
   npm install --prefix ui
   ```

4. Optional: make the place table, so photos with GPS get a place name. The steps are under
   "Building the app" below. Without it everything else works.

**Each time:**

```powershell
cd src-tauri; cargo tauri dev
```

The first build takes several minutes. The window then opens, and a change to a file under
`ui/src` shows at once.

**First start.** The model files are not in the repository. The Search screen offers to
download them (4.9 GB for the standard profile, 3.1 GB for the light one) and checks each
against its SHA-256. A run from source uses the repository's own `models` folder when it is there. If the files are somewhere else on the disk, point the app at their folder
before starting it, and nothing is downloaded:

```powershell
$env:SMRITI_MODELS_DIR = "D:\models"; cd src-tauri; cargo tauri dev
```

Then add a folder of pictures on the Folders screen and let the scan run.

**Other settings, all optional.** Each is an environment variable set the same way:

| Variable | What it does |
|---|---|
| `SMRITI_MODELS_DIR` | A folder that already holds the model files |
| `SMRITI_DATA_DIR` | Where indexes and settings are kept, in place of `%LOCALAPPDATA%\com.korpustech.smriti` |
| `SMRITI_ORT_DLL` | Full path of `onnxruntime.dll`, if it is not in `third_party/onnxruntime-directml/` |
| `SMRITI_PLACES` | Full path of the place table `places.tsv` |

**Without the window.** The same engine runs from the command line; with no arguments it
lists its commands:

```powershell
cargo run --release -p smriti-cli
```

## Building the app

On a Windows PC with Rust (stable), Node.js and the Tauri CLI (`cargo install tauri-cli`):

1. Put Microsoft's DirectML build of ONNX Runtime 1.24 (`onnxruntime.dll`, `DirectML.dll`,
   `onnxruntime_providers_shared.dll`) in `third_party/onnxruntime-directml/`. The installer
   carries these three files. Put the four Visual C++ runtime files ONNX Runtime needs (`msvcp140.dll`,
   `msvcp140_1.dll`, `vcruntime140.dll`, `vcruntime140_1.dll`, from Visual Studio's
   `VC\Redist\MSVC\<version>\x64\Microsoft.VC143.CRT`) in `third_party/vcruntime/`: the installer
   carries them too, so a PC without the Visual C++ Redistributable can run the models.
2. Make the place table. From <https://download.geonames.org/export/dump/> put
   `cities1000.txt` (from the zip), `admin1CodesASCII.txt` and `countryInfo.txt` in
   `third_party/geonames/raw/`, and the unpacked `alternatenames/BD.zip` and `IN.zip` in
   `third_party/geonames/raw/alt/`. Then `cargo run --release -p smriti-cli -- places
   third_party/geonames/raw third_party/geonames/places.tsv`. The installer carries the table.
3. `npm install --prefix ui`
4. From `src-tauri`: `cargo tauri build` for the installer
   (`target/release/bundle/nsis/`).

The installer is per user (no administrator rights), shows `LICENSE.txt`, and is not signed:
Windows SmartScreen warns about it on other PCs until it is signed with KorpusTech's
certificate. Uninstalling keeps the indexes and models unless "Delete the application data" is
ticked.

`cargo test --workspace` runs the tests, among them the licence audit of every library
(`crates/cli/tests/licences.rs`), which fails on AGPL, GPL, LGPL or non-commercial terms.
`smriti-cli check <folder id>` looks for anything half-written in a folder's index.
`cargo test -p smriti export_bindings` rewrites
`ui/src/bindings.ts` after a command or a type changes. `target/release/smriti-cli` catalogues
a folder without the window; run it with no arguments for its commands. Both keep their data
in `%LOCALAPPDATA%\com.korpustech.smriti`, or in `SMRITI_DATA_DIR` when that is set.

The model files (4.9 GB for the standard profile, 3.1 GB for the light one) are not in the repository or the
installer: the app downloads the ones listed in `models.toml` on first use and checks each
against its SHA-256. `SMRITI_MODELS_DIR` points the app and the CLI at a folder that already
holds them. `smriti-cli eval <folder id>` runs the gold set in `eval/gold.tsv`.

## Running the spikes

These are experiments, not a product, and they expect a Windows PC.

1. Install Rust (stable) and, for the reference scripts, Python 3.11.
2. Put Microsoft's DirectML build of ONNX Runtime 1.24 (`onnxruntime.dll`, `DirectML.dll`,
   `onnxruntime_providers_shared.dll`) in `third_party/onnxruntime-directml/`.
3. Download the models (about 7 GB with every variant): `bash spikes/get_models.sh`
4. Build: `cargo build --release --manifest-path spikes/Cargo.toml`
5. Run a probe, for example the DINOv2 image encoder on the GPU:

```
spikes/target/release/probe <full path to onnxruntime.dll> models/dinov2-base/onnx/model_fp16.onnx <image> dml out.json --dim batch_size=1 --dim num_channels=3 --dim height=224 --dim width=224
```

Each spike's options are described at the top of its source file. Model files, test images
and build output are not in the repository.

## What it needs

For the download page:

- Windows 10 (version 1903 or later) or Windows 11, 64-bit.
- Standard profile: a graphics card with 3 GB of memory or more that supports DirectX 12, and
  12 GB of memory. 4.9 GB of model downloads.
- Light profile: any 64-bit processor and 8 GB of memory; a graphics card is used when there
  is one. 3.1 GB of model downloads. Indexing is slow without a graphics card, and Bengali
  queries are weaker than on the standard profile.
- Disk: the downloads above, and an index for each folder (measured only on small and
  generated folders so far).
- HEIC pictures need the "HEIF Image Extensions" and "HEVC Video Extensions" from the
  Microsoft Store.
- Internet for the model download only. Searching and indexing work offline unless an API is
  chosen in Settings.

The light-profile figures are not yet confirmed on a PC with integrated graphics only.

## Licence

Smriti will be distributed as freeware by KorpusTech at <https://korpustech.com/tools>, under
the terms in [LICENSE.txt](LICENSE.txt); the components it uses are listed in
[THIRD-PARTY-NOTICES.txt](THIRD-PARTY-NOTICES.txt). No
open-source licence is granted for the contents of this repository at this time.

Place names come from [GeoNames](https://www.geonames.org/), licensed under CC BY 4.0.

The models it uses are the work of their authors and keep their own licences (Apache 2.0 and
MIT for the defaults); see `models.toml` for the repositories.

## Earlier version

The `master` branch holds an earlier Python prototype of the same idea.
