# Smriti (স্মৃতি)

AI-driven image search for your own photo folders, as a desktop app. Everything runs on your
PC by default: no account, no server, no photos uploaded.

Smriti is being built by KorpusTech in Rust and Tauri 2. **It is not usable yet.** This
repository currently holds the design, the plan and the Phase 0 experiments that test the
design on real hardware. The application code starts in Phase 1.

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
| 1 to 9 | The application | Not started |

- [docs/PLAN.md](docs/PLAN.md): the phase-by-phase plan.
- [docs/PHASE0_RESULTS.md](docs/PHASE0_RESULTS.md): what was measured, including what failed.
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

## Licence

Smriti will be distributed as freeware by KorpusTech at <https://korpustech.com/tools>. No
open-source licence is granted for the contents of this repository at this time.

The models it uses are the work of their authors and keep their own licences (Apache 2.0 and
MIT for the defaults); see `models.toml` for the repositories.

## Earlier version

The `master` branch holds an earlier Python prototype of the same idea.
