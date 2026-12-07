# Local (open-weight) small VLMs, detectors, open-vocabulary grounding models and small text LLMs for an image search pipeline — state as of December 2026

Research date: 2026-12-07. Target hardware: RTX 3050 Ti (4 GB VRAM), 32 GB RAM, Windows, ONNX Runtime or llama.cpp from Rust.

Reading conventions used below:
- "Verified" = read on a primary page (model card, repo README, licence file) during this session (Dec 2026).
- "Secondary" = blog / aggregator / search-snippet only; treat with caution.
- Anything I could not confirm on a page in this session is listed under **Gaps**, not as a finding. Several Gaps entries carry a "researcher recollection" note; those are NOT sourced and must not be cited as facts.

---

## 1. Captioning / small VLMs: which give best caption quality per GB of VRAM, which fit 4 GB, which have working ONNX or GGUF runtimes?

### Takeaway
The 2026 small-VLM field has moved past the list in the brief: Qwen3.5 (0.8B/2B/4B, natively multimodal, Apache-2.0), Gemma 4 E2B/E4B (Apache-2.0 per the HF card), LFM2.5-VL-3B, MiniCPM-V 4.6 (1.3B, Apache-2.0) and InternVL 3.5 are the current generation, and llama.cpp's official multimodal list (GGUF + mmproj) is the most reliable local runtime; Florence-2 (0.23B/0.77B, MIT, ONNX exports) remains the only very small model with first-class ONNX files and built-in caption + detection + phrase grounding. For a 4 GB card, realistic choices are Florence-2 base/large via ONNX, or a ≤2B-class VLM at Q4 via llama.cpp (MiniCPM-V 4.6, Qwen3.5-0.8B/2B, SmolVLM2, Moondream 2, InternVL3-1B/2B); 4B-class models (Gemma 3 4B: 2.49 GB Q4_K_M + 0.85 GB mmproj) only just fit and leave no room for other models.

### Cited Findings

**llama.cpp official multimodal support (verified, HEAD of docs/multimodal.md, Dec 2026)**
- llama.cpp's multimodal doc lists these pre-quantised vision repos usable with `-hf`: gemma-3-4b/12b/27b-it; SmolVLM-Instruct, SmolVLM-256M/500M-Instruct, SmolVLM2-2.2B-Instruct, SmolVLM2-256M/500M-Video-Instruct; pixtral-12b; Qwen2-VL-2B/7B; Qwen2.5-VL-3B/7B/32B/72B; Mistral-Small-3.1-24B; InternVL2_5-1B/4B; InternVL3-1B/2B/8B/14B; Llama-4-Scout; moondream2-20250414; gemma-4-E2B-it, gemma-4-E4B-it, gemma-4-26B-A4B-it, gemma-4-31B-it (all under `ggml-org/*-GGUF`) — [llama.cpp docs/multimodal.md](https://raw.githubusercontent.com/ggml-org/llama.cpp/HEAD/docs/multimodal.md)
- That list does NOT include Qwen3-VL, Qwen3.5, LFM2-VL, MiniCPM-V, PaliGemma, Florence-2, Phi multimodal or Moondream 3 (they may still work via vendor GGUF repos; see below) — [llama.cpp docs/multimodal.md](https://raw.githubusercontent.com/ggml-org/llama.cpp/HEAD/docs/multimodal.md)
- Multimodal in llama.cpp needs two GGUF files, the language model and a separate multimodal projector (mmproj) — [llama.cpp multimodal docs (search summary of official doc)](https://github.com/ggml-org/llama.cpp/blob/master/docs/multimodal.md)
- `ggml-org/gemma-3-4b-it-GGUF` file sizes: Q4_K_M 2.49 GB, Q8_0 4.13 GB, f16 7.77 GB, mmproj-model-f16 851 MB — [ggml-org/gemma-3-4b-it-GGUF files](https://huggingface.co/ggml-org/gemma-3-4b-it-GGUF/tree/main)

**Florence-2 (Microsoft)**
- Licence MIT; Florence-2-base 0.23B params, Florence-2-large 0.77B; `-ft` fine-tuned variants exist — [microsoft/Florence-2-large](https://huggingface.co/microsoft/Florence-2-large)
- Task prompts on the card: `<CAPTION>`, `<DETAILED_CAPTION>`, `<MORE_DETAILED_CAPTION>`, `<CAPTION_TO_PHRASE_GROUNDING>` (takes text input), `<OD>`, `<DENSE_REGION_CAPTION>`, `<REGION_PROPOSAL>`, `<OCR>`, `<OCR_WITH_REGION>` — [microsoft/Florence-2-large](https://huggingface.co/microsoft/Florence-2-large)
- Zero-shot (large): COCO caption test CIDEr 135.6, NoCaps val CIDEr 120.8, TextCaps 72.8, COCO det val2017 mAP 37.5. Fine-tuned large-ft: COCO caption Karpathy CIDEr 143.3, COCO det mAP 43.4, RefCOCO val acc 93.4, RefCOCO RES mIoU 80.5 — [microsoft/Florence-2-large](https://huggingface.co/microsoft/Florence-2-large)
- Base: zero-shot COCO caption CIDEr 133.0; base-ft Karpathy CIDEr 140.0 — [microsoft/Florence-2-base card via search](https://huggingface.co/microsoft/Florence-2-base); base NoCaps 116.7 — [Roboflow blog](https://roboflow.com/blog/local-vision-language-models)
- Card is still tagged `custom_code` and examples still pass `trust_remote_code=True`; no deprecation or licence-change note is on the card as of Dec 2026 — [microsoft/Florence-2-large](https://huggingface.co/microsoft/Florence-2-large)
- ONNX exports exist as `onnx-community/Florence-2-base`, `-base-ft`, `-large`, `-large-ft` (MIT, converted for Transformers.js) — [onnx-community/Florence-2-large](https://huggingface.co/onnx-community/Florence-2-large), [onnx-community/Florence-2-base](https://huggingface.co/onnx-community/Florence-2-base/tree/main)
- A third-party ONNX export of Florence-2-large totals 3.3 GB (vision encoder 1.45 GB, decoder 1.02 GB), i.e. fp32 — [TensorStack/florence2-large-onnx](https://huggingface.co/TensorStack/florence2-large-onnx/tree/68532cf44efaeebe7c897bc82771f5ead7e69bcc)
- Secondary: Florence-2-base needs ~1.2 GB VRAM — [botmonster blog](https://botmonster.com/ai/run-vision-models-locally-florence-2-qwen-vl/)

**Moondream 2**
- Latest Moondream 2 revision is 2025-06-21 (no newer revision in 18 months); 2B params (~1.9B), Apache-2.0; skills: caption (short/normal/long), query, detect, point, open-vocabulary tagging — [vikhyatk/moondream2](https://huggingface.co/vikhyatk/moondream2)
- Changelog: 2025-06-21 added grounded reasoning, 20–40% faster generation via "superword" tokenizer, ScreenSpot F1@0.5 60.3→80.4; 2025-03-27 raised COCO object detection score 30.5→51.2 and added long captions and tagging — [vikhyatk/moondream2](https://huggingface.co/vikhyatk/moondream2)
- The only official llama.cpp GGUF is the older `ggml-org/moondream2-20250414-GGUF` (pre-dates the 2025-06-21 tokenizer change) — [llama.cpp docs/multimodal.md](https://raw.githubusercontent.com/ggml-org/llama.cpp/HEAD/docs/multimodal.md)
- Benchmarks (secondary): VQAv2 82.9, GQA 65.5, TextVQA 76.3, DocVQA 78.8 — [Roboflow blog](https://roboflow.com/blog/local-vision-language-models)

**Moondream 3 preview and Moondream 3.1**
- Moondream 3 Preview (released 2025-09-18): 9B-parameter mixture-of-experts, ~2B active; 24 layers, first four dense, rest MoE FFNs with 64 experts / 8 active, hidden dim 2048 — [moondream/moondream3-preview](https://huggingface.co/moondream/moondream3-preview), [Moondream blog](https://moondream.ai/blog/moondream-3-preview)
- Preview licence: Business Source License 1.1 with an Additional Use Grant ("No Third-Party Service"); free for personal, research and most commercial use, but offering it to outsiders as a hosted service needs an agreement; reported to convert to Apache-2.0 two years after release — [moondream3-preview README](https://hf-2025.pages.dev/moondream/moondream3-preview/raw/main/README.md), [HN thread](https://hn.svelte.dev/item/45391444)
- No official GGUF or ONNX for the Preview was found; a community INT4 PyTorch build cuts ~18 GB to ~6 GB (still above 4 GB VRAM) — [alecccdd/moondream3-preview-4bit](https://huggingface.co/alecccdd/moondream3-preview-4bit/blob/main/README.md)
- Moondream 3.1 "9B A2B" (v3.1.0, release date 2026-07-07): SigLIP2-so400m/14 vision encoder + MoE decoder, 9.0B total / 2.0B active, 8 experts top-2 + 1 shared expert, 32,768-token context, licence "Moondream License 1.0 (open weights)". Skills: query, caption, detect (open-vocab boxes, up to 200), point (up to 64), segment (COCO RLE masks, up to 50) — [Moondream 3.1 model page](https://moondream.ai/models/moondream_3-1_9B_A2B)
- Moondream 3.1 runtimes: Transformers ≥4.52, Photon (moondream ≥0.3.0), MLX, and "GGUF for x86/ARM CPU"; needs ~10 GB VRAM for the fp8 GPU build; the same page also says there are no separate int8/int4/GGUF variants (internally inconsistent); ONNX not mentioned — [Moondream 3.1 model page](https://moondream.ai/models/moondream_3-1_9B_A2B)
- Moondream 3.1 self-reported, marked "PRELIMINARY": COCO detect F1@0.5 81.46, ODinW-13 93.94, LVIS 67.4, RefCOCO-M F1@0.5 87.1, CountBench 90.35, ChartQA 86.01, DocVQA 88.6 — [Moondream 3.1 model page](https://moondream.ai/models/moondream_3-1_9B_A2B)

**SmolVLM / SmolVLM2 (Hugging Face)**
- SmolVLM2 256M / 500M / 2.2B, Apache-2.0; the 2.2B needs 5.2 GB GPU RAM for video inference (unquantised) — [HuggingFaceTB/SmolVLM2-2.2B-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM2-2.2B-Instruct)
- SmolVLM2-2.2B: MathVista 51.5, MMMU 42, OCRBench 72.9, MMStar 46, TextVQA 73.21, DocVQA 79.98 — [HuggingFaceTB/SmolVLM2-2.2B-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM2-2.2B-Instruct)
- SmolVLM-256M uses less than 1 GB GPU memory at inference — [SmolVLM paper, arXiv 2504.05299](https://arxiv.org/html/2504.05299v1)
- All SmolVLM/SmolVLM2 sizes have official llama.cpp GGUF repos — [llama.cpp docs/multimodal.md](https://raw.githubusercontent.com/ggml-org/llama.cpp/HEAD/docs/multimodal.md)

**Qwen3-VL and Qwen3.5 (Alibaba)**
- Qwen3-VL-2B-Instruct: Apache-2.0, 2B params, card advertises "stronger 2D grounding"; 113 community quantised versions linked for llama.cpp/Ollama/LM Studio; benchmark tables on the card are images only — [Qwen/Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct)
- Qwen3.5-2B (Feb 2026): Apache-2.0, "Causal Language Model with Vision Encoder" (natively multimodal, early-fusion training), 262,144-token context, thinking and non-thinking modes; MMMU 64.2, MathVista 76.7/73.9, OCRBench 84.5/85.4, RefCOCO avg 84.8/84.3; ~392 quantised variants linked — [Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B)
- Qwen3.5 dense sizes: 0.8B, 2B, 4B, 9B, 27B (plus MoE 35B-A3B and larger), Apache-2.0 — [Roboflow blog](https://roboflow.com/blog/local-vision-language-models)
- Secondary: Qwen3.5-0.8B Q4 footprint ~1.6 GB — [NYU Shanghai RITS post](https://rits.shanghai.nyu.edu/ai/qwen-3-5-small-models-9b-parameters-that-beat-120b/)
- In Liquid AI's (vendor-run) comparison, average over 28 vision benchmarks: Qwen3.5-4B 70.1, LFM2.5-VL-3B 69.4, InternVL3.5-4B 69.4, InternVL3.5-2B 64.6, Qwen3.5-2B 63.7, Gemma 4 E4B 59.7, LFM2-VL-3B 57.2, Gemma 4 E2B 52.0 — [Liquid AI LFM2.5-VL-3B blog](https://huggingface.co/blog/LiquidAI/lfm2-5-vl-3b)

**Gemma 3 / Gemma 4 (Google)**
- Gemma 4 sizes: E2B (2.3B effective, 5.1B with embeddings), E4B (4.5B effective, 8B with embeddings), 12B Unified, 26B A4B (MoE, 3.8B active), 31B; E2B/E4B take text, image and audio; context 128K for E2B/E4B; configurable image token budgets 70/140/280/560/1120 (low budgets recommended for captioning/classification); card lists object detection and pointing among image capabilities — [google/gemma-4-E2B-it](https://huggingface.co/google/gemma-4-E2B-it)
- Gemma 4 licence is stated as Apache 2.0 on the Hugging Face model card — [google/gemma-4-E2B-it](https://huggingface.co/google/gemma-4-E2B-it); contradicted by Roboflow's blog table, which lists "Gemma Terms of Use" — [Roboflow blog](https://roboflow.com/blog/local-vision-language-models). The primary card should win, but verify the LICENSE before distribution.
- Gemma 4 E2B: MMMU Pro 44.2%, MATH-Vision 52.4%; E4B: MMMU Pro 52.6%, MATH-Vision 59.5% — [google/gemma-4-E2B-it](https://huggingface.co/google/gemma-4-E2B-it)
- Gemma 3 4B and Gemma 4 E2B/E4B have official llama.cpp GGUF + mmproj repos — [llama.cpp docs/multimodal.md](https://raw.githubusercontent.com/ggml-org/llama.cpp/HEAD/docs/multimodal.md)

**PaliGemma 2 mix (Google)**
- `google/paligemma2-3b-mix-448`: licence tag "gemma" (Gemma Terms of Use, gated); 3B params; prompts `cap {lang}`, `caption {lang}`, `describe {lang}`, `ocr`, `answer {lang} {question}`, `detect {object} ; {object}`, `segment {object}`; outputs include bounding-box coordinates or segmentation codewords — [google/paligemma2-3b-mix-448](https://huggingface.co/google/paligemma2-3b-mix-448)
- 3B @448 mix: COCOcap 143.4, RefCOCO val 76.3 / testA 78.6 / testB 73.5, RefCOCO+ val 72.1, RefCOCOg val 72.3, TextVQA 75.2, DocVQA 73.6 — [google/paligemma2-3b-mix-448](https://huggingface.co/google/paligemma2-3b-mix-448)
- PaliGemma 2 also exists in 10B and 28B — [Roboflow blog](https://roboflow.com/blog/local-vision-language-models)

**MiniCPM-V 4.6 (OpenBMB, 2026)**
- ~1.3B params total: SigLIP2-400M vision encoder + Qwen3.5-0.8B LLM; Apache-2.0 for weights and code; mixed 4x/16x visual token compression; LLaVA-UHD v4 techniques claimed to cut visual-encoding FLOPs >50% — [openbmb/MiniCPM-V-4.6](https://huggingface.co/openbmb/MiniCPM-V-4.6), [search summary](https://huggingface.co/openbmb/minicpm-v-4.6)
- Vendor claims: beats Qwen3.5-0.8B on most vision-language tasks, reaches Qwen3.5-2B level on OpenCompass, RefCOCO, HallusionBench, MUIRBench, OCRBench; ~1.5x token throughput of Qwen3.5-0.8B. Exact numbers are in images only — [openbmb/MiniCPM-V-4.6](https://huggingface.co/openbmb/MiniCPM-V-4.6)
- Official GGUF repo `openbmb/MiniCPM-V-4.6-gguf` with Q4_K_M, Q4_K_S, Q5_K_M, Q5_K_S, Q6_K, Q8_0, F16; runs on llama.cpp and Ollama; ONNX not mentioned — [openbmb/MiniCPM-V-4.6-gguf](https://huggingface.co/openbmb/MiniCPM-V-4.6-gguf), [openbmb/MiniCPM-V-4.6](https://huggingface.co/openbmb/MiniCPM-V-4.6)
- Other current MiniCPM models named on the card: MiniCPM-V 4.5, MiniCPM-o 4.5 — [openbmb/MiniCPM-V-4.6](https://huggingface.co/openbmb/MiniCPM-V-4.6)

**LFM2.5-VL-3B (Liquid AI, published 2026-08-12)**
- ~3.1B params; SigLIP2 400M NaFlex encoder + LFM2.5-2.6B backbone; "day-one support" for llama.cpp, MLX, vLLM, SGLang and ONNX; fits in ~3 GB memory; 228 tok/s on M5 Max, 116 tok/s on Ryzen AI Max+ 395 — [Liquid AI blog](https://huggingface.co/blog/LiquidAI/lfm2-5-vl-3b)
- Vendor numbers: MMStar 63.3, MMBench 81.0, RealWorldQA 73.1, OCRBench v1 84.2, TextVQA 84.3, RefCOCO-avg 87.9 (previous LFM2-VL-3B: 57.1), POPE 88.7 — [Liquid AI blog](https://huggingface.co/blog/LiquidAI/lfm2-5-vl-3b)
- Licence not stated in the blog; Liquid's text models use "LFM Open License v1.0", with a commercial-use limitation reported for organisations above US$10M annual revenue (reported by a third-party conversion repo) — [litert-community/LFM2.5-1.2B-Instruct](https://huggingface.co/litert-community/LFM2.5-1.2B-Instruct)

**Dedicated taggers**
- RAM / RAM++ (Recognize Anything): official repo Apache-2.0; RAM++ improves open-set uncommon-category OpenImages mAP by +5.0 over CLIP and +6.4 over RAM — [recognize-anything repo](https://github.com/xinyu1205/recognize-anything), [RAM++ paper arXiv 2310.15200](https://arxiv.org/abs/2310.15200v2)
- Community RAM++ ONNX exports exist: input [1,3,384,384], output 4,585 tag logits; FP32 ~1,859 MB, dynamic INT8 873 MB (Apache-2.0; third-party, self-reported) — [benjaminjonard/ram-plus-onnx](https://huggingface.co/benjaminjonard/ram-plus-onnx), [anakhiu/ram-plus-onnx-int8](https://huggingface.co/anakhiu/ram-plus-onnx-int8)

### Inferences
- **Fit on 4 GB**: Gemma 3 4B at Q4_K_M needs 2.49 GB + 0.85 GB mmproj = 3.34 GB of weights before KV cache and image activations, so it is at the edge of a 4 GB card and cannot share VRAM with a detector or embedder; a 4B-class VLM would have to be loaded alone or partly offloaded to CPU. 0.8B–2B-class models (Qwen3.5-0.8B at ~1.6 GB Q4, MiniCPM-V 4.6, SmolVLM2-500M, Florence-2) are the size class that can sit alongside a detector and a CLIP-style embedder.
- **Best quality per GB (inferred from vendor tables, no independent caption benchmark found)**: MiniCPM-V 4.6 (1.3B) and Qwen3.5-2B appear to be the strongest general VLMs under ~2 GB at Q4; LFM2.5-VL-3B and Qwen3.5-4B lead the ~3 GB class. These are VQA-style benchmarks, not caption-quality benchmarks; Florence-2 and PaliGemma 2 are the only ones here with published COCO CIDEr (135.6 / 143.4), and CIDEr rewards short COCO-style captions rather than search-useful detail.
- **ONNX-from-Rust path**: Florence-2 is the lowest-risk option (official-community ONNX files, MIT, encoder/decoder split that the `ort` crate can drive), plus RAM++ ONNX for tags. Everything in the general-VLM class is realistically a llama.cpp (GGUF + mmproj) path.
- Moondream 3 / 3.1 are out of reach for 4 GB VRAM (≥6 GB even at community INT4; ~10 GB official) and carry non-OSI licences (BSL 1.1 / Moondream License 1.0). Moondream 2 (Apache-2.0) is the only Moondream that fits, and its official GGUF lags the latest revision.
- Gemma 4's adjustable image token budget (70–1120) is directly useful for bulk captioning: a low budget shortens prompt processing per image.

### Gaps
- No independent, like-for-like caption-quality benchmark (e.g. detailed-caption human eval, CAPTURE/DCScore) across these 2026 small VLMs was found; all cross-model numbers above are vendor-reported VQA/OCR/grounding scores.
- Not verified this session (no page read): Gemma 3n E2B/E4B details, Phi-3.5-vision / Phi-4-multimodal, FastVLM, BLIP/BLIP-2, WD taggers (SmilingWolf), InternVL3/3.5 licence and sizes, Qwen2.5-VL-3B licence, Qwen3-VL-4B card, exact GGUF sizes for MiniCPM-V 4.6 / Qwen3.5 / Gemma 4 E2B / SmolVLM2, ONNX exports for SmolVLM/Qwen/Gemma under `onnx-community`. Researcher recollection (unsourced, pre-mid-2026, must be re-checked): Phi-4-multimodal is ~5.6B and MIT; FastVLM uses an Apple research-style licence; BLIP is BSD-3; Qwen2.5-VL-3B had a non-Apache "Qwen research" licence unlike the 2B/7B siblings; Gemma 3 and 3n are under Gemma Terms of Use; `onnx-community` hosts SmolVLM ONNX exports for Transformers.js.
- Whether Florence-2 gained native (non-`trust_remote_code`) Transformers support: the Microsoft card still shows custom code; a `florence-community` port could not be confirmed.
- VRAM figures per quantisation are mostly unpublished; file size + ~0.5–1 GB overhead is the only available estimate.
- LFM2.5-VL-3B licence text and GGUF file sizes not read directly.
- Gemma 4 licence conflict (Apache-2.0 on HF card vs "Gemma Terms" in Roboflow's table) not resolved against the LICENSE file itself.

---

## 2. Which small VLMs natively support grounding / bounding-box output, and how accurate is it?

### Takeaway
Native box output exists in Florence-2 (`<OD>`, `<CAPTION_TO_PHRASE_GROUNDING>`), PaliGemma 2 mix (`detect …`), Moondream 2/3 (`detect`, `point`), Qwen3-VL/Qwen3.5, InternVL 3.5, Gemma 4, LFM2.5-VL-3B and MiniCPM-V 4.6; on referring-expression grounding (RefCOCO) the 2026 2–4B general VLMs reach 84–89 average, whereas their closed-set COCO detection quality is far below dedicated detectors (Florence-2-large zero-shot COCO mAP 37.5).

### Cited Findings
- Florence-2-large-ft: RefCOCO val accuracy 93.4 (fine-tuned), COCO det mAP 43.4 fine-tuned / 37.5 zero-shot — [microsoft/Florence-2-large](https://huggingface.co/microsoft/Florence-2-large)
- Florence-2's card lists phrase grounding, OD, dense region caption and region proposal, but does not list open-vocabulary detection or referring-expression segmentation prompts — [microsoft/Florence-2-large](https://huggingface.co/microsoft/Florence-2-large)
- PaliGemma 2 3B mix-448: RefCOCO val 76.3, RefCOCO+ val 72.1, RefCOCOg val 72.3; `detect {object} ; {object}` and `segment {object}` prompts — [google/paligemma2-3b-mix-448](https://huggingface.co/google/paligemma2-3b-mix-448)
- RefCOCO-avg in Liquid AI's table (non-reasoning mode): InternVL3.5-4B 88.8, LFM2.5-VL-3B 87.9, Qwen3.5-4B 86.6, InternVL3.5-2B 82.9, Qwen3.5-2B 78.5, Gemma 4 E4B 72.1, Gemma 4 E2B 67.3, LFM2-VL-3B 57.1 — [Liquid AI blog](https://huggingface.co/blog/LiquidAI/lfm2-5-vl-3b)
- Qwen's own card reports Qwen3.5-2B RefCOCO avg 84.8 (thinking) / 84.3 (non-thinking) — [Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B); this differs from the 78.5 in Liquid's table — [Liquid AI blog](https://huggingface.co/blog/LiquidAI/lfm2-5-vl-3b)
- MiniCPM-V 4.6 (1.3B) claims Qwen3.5-2B-level RefCOCO — [openbmb/MiniCPM-V-4.6](https://huggingface.co/openbmb/MiniCPM-V-4.6)
- Moondream 2: `detect` and `point` skills; COCO detection score 30.5→51.2 in the 2025-03-27 revision; "sharper object detection" in 2025-06-21 — [vikhyatk/moondream2](https://huggingface.co/vikhyatk/moondream2)
- Moondream 3.1 (9B, needs ~10 GB): COCO detect F1@0.5 81.46, LVIS 67.4, ODinW-13 93.94; known weaknesses: objects under ~12 px, counts above ~50, thin structures — [Moondream 3.1 model page](https://moondream.ai/models/moondream_3-1_9B_A2B)
- Gemma 4 card lists object detection and pointing as image capabilities but gives no box format or accuracy — [google/gemma-4-E2B-it](https://huggingface.co/google/gemma-4-E2B-it)
- Qwen3-VL-2B card claims "stronger 2D grounding" and 3D grounding; coordinate format not stated on the card — [Qwen/Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct)

### Inferences
- For "find 'blue sedan' and return a box" on 4 GB, a ~2B general VLM with RefCOCO ≈ 80–85 (Qwen3.5-2B, MiniCPM-V 4.6, InternVL3.5-2B) or Florence-2 phrase grounding is a viable single-object grounding route, and it reuses the captioning model (no extra VRAM).
- RefCOCO measures locating ONE referred object; it says little about exhaustive multi-instance detection. For "all instances of X", dedicated open-vocabulary detectors (section 4) are the right tool; VLM detectors generate boxes token by token, so latency grows with the number of objects.
- The 6-point gap between Qwen's own RefCOCO number for Qwen3.5-2B (84.3) and Liquid's rerun (78.5) shows cross-vendor grounding numbers are prompt/harness sensitive.

### Gaps
- No verified COCO/LVIS AP for PaliGemma 2 `detect`, Qwen3-VL/3.5, or Gemma 4 detection was found; Moondream's "COCO" metric is F1@0.5 / its own protocol, not standard mAP50:95, so it is not comparable to detector tables.
- Output coordinate conventions (0–1000 relative vs absolute pixels vs `<loc####>` tokens) were not confirmed on any card read this session. Researcher recollection (unsourced): PaliGemma emits four `<locNNNN>` tokens (y_min, x_min, y_max, x_max, 0–1023 bins); Qwen2.5-VL used absolute pixels while Qwen3-VL returned to 0–1000 relative coordinates; Florence-2 uses `<loc_N>` 0–999 bins.
- Whether grounding quality survives Q4 quantisation in GGUF is unmeasured in any source found.

---

## 3. Closed-set detectors: COCO mAP, latency, licence, ONNX; best permissive replacement for Ultralytics YOLO

### Takeaway
Ultralytics YOLO26 (latest; NMS-free, 40.9–57.5 mAP) is AGPL-3.0 with a paid Enterprise licence required for any closed-source or commercial distribution, including the trained weights; the best permissively licensed replacements are RF-DETR N/S/M/L (Apache-2.0, 48.4–56.5 AP at 2.3–6.8 ms on T4) and D-FINE (Apache-2.0, 42.7–59.3 AP, only 4–62M params, ONNX export script). DEIMv2 is NOT permissive (custom non-commercial licence), and the smallest/largest RF-DETR sizes (Atto/Femto/Pico, XL/2XL) are under Roboflow's PML 1.0, not Apache.

### Cited Findings

**Ultralytics licensing**
- "All Ultralytics YOLO trained models fall under the AGPL-3.0 License by default"; AGPL covers both the training code and the models produced; an Enterprise licence is required for commercial products, proprietary software, SaaS/API, embedded/edge deployments, internal business tools and non-open R&D; no public pricing (quote on request; annual-fee row in comparison table) — [Ultralytics licence page](https://www.ultralytics.com/license)
- The Enterprise licence covers "YOLO26 and earlier YOLO versions" listed in the order — [Ultralytics licence page](https://www.ultralytics.com/license)
- Roboflow is an authorised licensor; commercial self-hosting of YOLO26 is an Enterprise add-on there — [Roboflow YOLO26 licensing](https://roboflow.com/model-licenses/yolo26)

**YOLO26 (Ultralytics docs, verified Dec 2026; paper arXiv 2606.03748)** — COCO val, 640 px, T4 TensorRT10 / CPU ONNX
| Model | mAP50-95 | mAP (e2e) | CPU ONNX ms | T4 TRT ms | Params M | FLOPs B |
|---|---|---|---|---|---|---|
| YOLO26n | 40.9 | 40.1 | 38.9 | 1.7 | 2.4 | 5.5 |
| YOLO26s | 48.6 | 47.8 | 87.2 | 2.5 | 9.5 | 20.9 |
| YOLO26m | 53.1 | 52.5 | 220.0 | 4.7 | 20.4 | 68.4 |
| YOLO26l | 55.0 | 54.4 | 286.2 | 6.2 | 24.8 | 86.8 |
| YOLO26x | 57.5 | 56.9 | 525.8 | 11.8 | 55.7 | 194.4 |
- Source: [Ultralytics YOLO26 docs](https://docs.ultralytics.com/models/yolo26/). Features: optional one-to-one NMS-free head, DFL removed (simpler export), MuSGD optimiser, ProgLoss, STAL. Licence AGPL-3.0 / Enterprise — same source.
- Roboflow's independent re-measurement gives slightly lower YOLO26 numbers (40.3 / 47.7 / 52.5 / 54.1 / 56.9 AP50:95 for n/s/m/l/x) — [roboflow/rf-detr README](https://github.com/roboflow/rf-detr)

**RF-DETR (Roboflow; README verified Dec 2026)** — COCO, T4 TensorRT FP16 batch 1
| Model | AP50 | AP50:95 | Latency ms | Params M | Resolution | Licence |
|---|---|---|---|---|---|---|
| RF-DETR Atto | 49.4 | 30.5 | 1.0 | 7.4 | 380 | PML 1.0 |
| RF-DETR Femto | 55.9 | 37.8 | 1.4 | 7.9 | 384 | PML 1.0 |
| RF-DETR Pico | 60.2 | 41.6 | 1.7 | 8.4 | 560 | PML 1.0 |
| RF-DETR Nano | 67.6 | 48.4 | 2.3 | 30.5 | 384 | Apache 2.0 |
| RF-DETR Small | 72.1 | 53.0 | 3.5 | 32.1 | 512 | Apache 2.0 |
| RF-DETR Medium | 73.6 | 54.7 | 4.4 | 33.7 | 576 | Apache 2.0 |
| RF-DETR Large | 75.1 | 56.5 | 6.8 | 33.9 | 704 | Apache 2.0 |
| RF-DETR XL | 77.4 | 58.6 | 11.5 | 126.4 | 700 | PML 1.0 |
| RF-DETR 2XL | 78.5 | 60.1 | 17.2 | 126.9 | 880 | PML 1.0 |
- Source: [roboflow/rf-detr README](https://github.com/roboflow/rf-detr). The `rfdetr` package, N/S/M/L detection, all segmentation sizes (Seg-N…Seg-2XL, 40.3–49.9 mask AP) and the keypoint preview are Apache-2.0; Atto/Femto/Pico/XL/2XL and NAS models need `rfdetr[plus]` under PML 1.0, where commercial self-hosting requires a Roboflow Enterprise add-on — same source.
- RF-DETR paper (arXiv 2511.09554) reports nano at 48.0 AP (slightly different from the README's 48.4) — [arXiv 2511.09554](https://arxiv.org/html/2511.09554v2)

**Same Roboflow-measured table, other families** — [roboflow/rf-detr README](https://github.com/roboflow/rf-detr)
| Model | AP50:95 | Latency ms | Params M | Licence |
|---|---|---|---|---|
| YOLO11 n/s/m/l/x | 37.4 / 44.4 / 48.6 / 49.9 / 50.9 | 2.5 / 3.2 / 5.1 / 6.5 / 10.5 | 2.6 / 9.4 / 20.1 / 25.3 / 56.9 | AGPL-3.0 |
| LW-DETR T/S/M/L/X | 42.9 / 48.0 / 52.6 / 56.1 / 58.3 | 1.9 / 2.6 / 4.4 / 6.9 / 13.0 | 12.1 / 14.6 / 28.2 / 46.8 / 118.0 | Apache 2.0 |
| D-FINE N/S/M/L/X | 42.7 / 50.6 / 55.0 / 57.2 / 59.3 | 2.1 / 3.5 / 5.4 / 7.5 / 11.5 | 3.8 / 10.2 / 19.2 / 31.0 / 62.0 | Apache 2.0 |
(The D-FINE row here uses the Objects365-pretrained checkpoints' higher AP; the D-FINE repo's COCO-only numbers are lower, see next.)

**D-FINE (official repo)**
- COCO-only training: N 42.8 AP / 4M / 2.12 ms; S 48.5 / 10M / 3.49 ms; M 52.3 / 19M / 5.62 ms; L 54.0 / 31M / 8.07 ms; X 55.8 / 62M / 12.89 ms (T4, TensorRT 10.4, fp16) — [Peterande/D-FINE](https://github.com/Peterande/D-FINE)
- Licence Apache-2.0; README warns that Objects365-pretrained checkpoints may be subject to Objects365 dataset terms; ONNX export via `tools/deployment/export_onnx.py --check`, ONNX inference script included — [Peterande/D-FINE](https://github.com/Peterande/D-FINE)

**DEIM / DEIMv2**
- DEIMv2 COCO AP / params / latency: Atto 23.8 / 0.5M / 1.10 ms; Femto 31.0 / 1.0M / 1.45; Pico 38.5 / 1.5M / 2.13; N 43.0 / 3.6M / 2.32; S 50.9 / 9.7M / 5.78; M 53.0 / 18.1M / 8.80; L 56.0 / 32.2M / 10.47; X 57.8 / 50.3M / 13.75 (latency hardware not stated on the page; FLOPs corrected 2026-10-22); ONNX export script provided — [Intellindust-AI-Lab/DEIMv2](https://github.com/Intellindust-AI-Lab/DEIMv2)
- DEIMv2 is under a custom "DEIMv2 License" that is non-commercial: "Commercial Use of the DEIMv2 Materials is not permitted under this License"; weights are included in the restriction; DINOv3 backbone material stays under its own licence — [DEIMv2 LICENSE.md](https://raw.githubusercontent.com/Intellindust-AI-Lab/DEIMv2/main/LICENSE.md)
- The original DEIM (v1) is listed by Roboflow as Apache 2.0 (secondary) — [search result citing Roboflow listing](https://github.com/Intellindust-AI-Lab/DEIM)

**RT-DETR family and other YOLOs**
- RT-DETRv2-L 53.4 AP, RT-DETRv2-X 54.3 AP (official repo, via search snippet) — [lyuwenyu/RT-DETR](https://github.com/lyuwenyu/RT-DETR)
- RT-DETRv4 (arXiv 2510.25257): L 55.4 AP at 124 FPS, X 57.0 AP; authors report it beating YOLOv13-L (53.4) and DEIM-L (54.7); a Hugging Face repackaging states Apache-2.0 — [arXiv 2510.25257](https://arxiv.org/pdf/2510.25257), [LibreYOLO/LibreRTDETRv4x](https://huggingface.co/LibreYOLO/LibreRTDETRv4x)
- YOLOv9: GPL-3.0; YOLOv9-C 53.0 AP — [Roboflow model listing via search](https://playground.roboflow.com/models/thu-mig/yolov10), [arXiv 2510.09653](https://arxiv.org/html/2510.09653v3)
- YOLOv10: AGPL-3.0 — [Roboflow playground listing](https://playground.roboflow.com/models/thu-mig/yolov10)
- YOLOv12: AGPL-3.0 (Roboflow licensing table) — [Roboflow licensing](https://roboflow.com/licensing)
- YOLOv13 (iMoonLab): AGPL-3.0 — [ecosyste.ms listing](https://awesome.ecosyste.ms/projects/github.com%2Fimoonlab%2Fyolov13)
- Florence-2 as a detector for comparison: zero-shot COCO mAP 37.5, fine-tuned 43.4 — [microsoft/Florence-2-large](https://huggingface.co/microsoft/Florence-2-large)

### Inferences
- **Best permissive YOLO replacement**: RF-DETR Nano/Small/Medium (Apache-2.0) gives the highest accuracy per ms among permissive models in Roboflow's own table (e.g. RF-DETR-S 53.0 AP @3.5 ms vs YOLO26s 47.7 @2.6 ms, YOLO11s 44.4 @3.2 ms). D-FINE (Apache-2.0) is the alternative when model size matters (D-FINE-S ~10M params vs RF-DETR-S 32M) or when a non-Roboflow-benchmarked source is preferred; D-FINE's best numbers depend on Objects365 pretraining, which carries a dataset-terms caveat. Note the RF-DETR table is published by RF-DETR's vendor.
- All detectors here are tiny relative to 4 GB VRAM (≤62M params ≈ ≤250 MB fp32), so the detector is not the VRAM constraint; CPU ONNX inference is also feasible (YOLO26n 38.9 ms/img CPU; DETR-family CPU numbers unpublished).
- For a distributed closed-source desktop app, every Ultralytics model (v8/11/12/26, and YOLOE, YOLO-World-in-Ultralytics) plus YOLOv9/v10/v12/v13 are copyleft (AGPL/GPL) and would force source release or a paid licence; DEIMv2 is unusable commercially without a separate licence.
- T4 TensorRT FP16 latencies will not transfer directly to ONNX Runtime CUDA/DirectML on a 3050 Ti; DETR-style models with deformable attention/`grid_sample` also need care with ONNX opsets and execution-provider support.

### Gaps
- Licences of YOLOX (Megvii), RT-DETR/RT-DETRv2 (lyuwenyu) and RT-DETRv3 were not confirmed on a primary page this session. Researcher recollection (unsourced): YOLOX is Apache-2.0; lyuwenyu/RT-DETR is Apache-2.0; LW-DETR is Apache-2.0 (the latter is corroborated by Roboflow's table above).
- RT-DETRv3 numbers and YOLOX mAP not retrieved. YOLOv8 detection mAP table not retrieved (YOLOv8-seg numbers only).
- RF-DETR ONNX export instructions and latest release version/date not captured from the README; no ONNX Runtime (non-TensorRT) latency for RF-DETR or D-FINE found.
- No measurements on an RTX 3050 Ti for any detector.
- Text of Roboflow's "PML 1.0" licence was not read.

---

## 4. Open-vocabulary detection / phrase grounding: sizes, licences, ONNX, zero-shot LVIS/COCO, feasibility on 4 GB

### Takeaway
Permissive options that fit 4 GB are the Grounding-DINO-tiny lineage — MM-Grounding-DINO-T (41.4 LVIS minival AP) and LLMDet-T (44.7; Apache-2.0, in Transformers ≥4.55) — plus OWLv2 (Apache-2.0, ~0.2B base) and OmDet-Turbo-T (30.3 LVIS minival, real-time); the fast YOLO-style models are copyleft (YOLOE AGPL-3.0, YOLO-World GPL-3.0), and SAM 3 / 3.1 (848M params, custom "SAM License", gated) is the accuracy leader (48.5 LVIS AP zero-shot) but heavy for a 4 GB laptop and has no confirmed ONNX release.

### Cited Findings
- **LLMDet** (Apache-2.0; fine-tuned from MM-Grounding-DINO; merged into `transformers==4.55.0`, e.g. `iSEE-Laboratory/llmdet_tiny`): zero-shot LVIS minival AP / LVIS val AP — Swin-T 44.7 / 34.9; Swin-B 48.3 / 38.5; Swin-L 51.1 / 42.0 (52.4 / 43.2 with chunk size 80); rare-class APr on minival 37.3 (T), 40.8 (B), 45.1 (L) — [iSEE-Laboratory/LLMDet](https://github.com/iSEE-Laboratory/LLMDet)
- **MM-Grounding-DINO-Tiny**: zero-shot 50.6 mAP on COCO and 41.4 mAP on LVIS minival — [MM-Grounding-DINO paper, arXiv 2401.02361](https://arxiv.org/pdf/2401.02361)
- **Grounding DINO 1.5 Edge**: 36.2 AP on LVIS minival at 75.2 FPS under TensorRT — [Grounding DINO 1.5 paper, arXiv 2405.10300](https://arxiv.org/pdf/2405.10300)
- **OmDet-Turbo**: OmDet-Turbo-T (Swin-T, trained on O365+GoldG) 42.5 COCO AP zero-shot, 30.3 LVIS minival AP, 21.5 FPS PyTorch / 140.0 FPS TensorRT; OmDet-Turbo-Base 53.4 COCO AP zero-shot, 100.2 FPS TensorRT; available in Transformers as `omlab/omdet-turbo-swin-tiny-hf` — [OmDet-Turbo paper, arXiv 2403.06892](https://arxiv.org/html/2403.06892v2), [Transformers docs](https://huggingface.co/docs/transformers/main/en/model_doc/omdet-turbo)
- **OWLv2** `google/owlv2-base-patch16-ensemble`: Apache-2.0, 0.2B params, CLIP ViT-B/16 backbone, zero-shot text-conditioned detection — [google/owlv2-base-patch16-ensemble](https://huggingface.co/google/owlv2-base-patch16-ensemble)
- **SAM 3** (Meta): 848M params; unified detector + tracker with a presence head; accepts short noun-phrase "concept" prompts and image exemplars and returns all matching instances with masks; licensed under the "SAM License" (custom); HF repo gated, licence tag "other", 0.9B params, Safetensors only — [facebookresearch/sam3](https://github.com/facebookresearch/sam3), [facebook/sam3](https://huggingface.co/facebook/sam3), [SAM 3 paper arXiv 2511.16719](https://arxiv.org/html/2511.16719v2)
- SAM 3 zero-shot: LVIS mask AP 48.8 vs previous best 38.5 (paper); repo table lists SAM 3 at 37.2 LVIS cgF1 and 48.5 LVIS AP versus OWLv2 29.3 / 43.4 (OWLv2 marked as partially trained on LVIS) and DINO-X 38.5 LVIS AP — [SAM 3 paper](https://arxiv.org/html/2511.16719v2), [facebookresearch/sam3](https://github.com/facebookresearch/sam3)
- SAM 3 requires Python 3.12+, PyTorch 2.7+, CUDA 12.6+ GPU; input resolution 1008×1008; **SAM 3.1 (Object Multiplex) released 2026-03-27** (faster multi-object video tracking) — [facebookresearch/sam3](https://github.com/facebookresearch/sam3), [roboflow/rf-detr README](https://github.com/roboflow/rf-detr)
- **YOLOE** (THU-MIG): AGPL-3.0; YOLOE-v8-S beats YOLO-Worldv2-S by 3.5 LVIS AP with 3× less training cost and 1.4× faster inference — [Roboflow YOLOE licensing](https://roboflow.com/model-licenses/yoloe), [YOLOE paper arXiv 2503.07465](https://arxiv.org/html/2503.07465v2)
- **YOLOE-26** (Ultralytics, AGPL-3.0/Enterprise): YOLOE-26x LVIS minival 40.6 AP (text prompt), 38.5 (visual prompt), 31.1 (prompt-free); end-to-end head trails by 1.1 / 2.3 / 1.2 AP — [Ultralytics YOLO26 docs](https://docs.ultralytics.com/models/yolo26/)
- **YOLO-World** (Tencent AI Lab): GPL-3.0; 35.4 LVIS AP at 52.0 FPS on V100 (paper) — [Roboflow playground listing](https://playground.roboflow.com/models/tencent%20ai%20lab/yolo-world), [YOLO-World paper arXiv 2401.17270](https://arxiv.org/html/2401.17270v3)
- **Florence-2 grounding**: `<CAPTION_TO_PHRASE_GROUNDING>` with text input; RefCOCO val 93.4 for large-ft; ONNX exports under `onnx-community` (MIT) — [microsoft/Florence-2-large](https://huggingface.co/microsoft/Florence-2-large), [onnx-community/Florence-2-large](https://huggingface.co/onnx-community/Florence-2-large)
- **Moondream 3.1** as OV detector: LVIS 67.4 / COCO F1@0.5 81.46 by its own protocol, ~10 GB VRAM — [Moondream 3.1 model page](https://moondream.ai/models/moondream_3-1_9B_A2B)

### Inferences
- Ranking by zero-shot LVIS minival among sources read: LLMDet-L 51.1 > LLMDet-B 48.3 > LLMDet-T 44.7 > MM-GDINO-T 41.4 ≈ YOLOE-26x 40.6 > GDINO 1.5 Edge 36.2 > YOLO-World 35.4 > OmDet-Turbo-T 30.3. SAM 3's 48.5 is box/mask AP on full LVIS (different split), so it is not directly comparable but clearly state-of-the-art.
- For a distributable app on 4 GB: LLMDet-tiny (Apache-2.0, Swin-T + BERT-base, same footprint class as Grounding-DINO-T, roughly 170–180M params by lineage) is the best accuracy/licence combination found; OmDet-Turbo-T is the speed option; OWLv2-base is the simplest architecture to export (two CLIP towers, text embeddings cacheable). All three run comfortably under 2 GB at fp16 by parameter count.
- Grounding-DINO-family models fuse text and image in the encoder, so text prompts cannot be pre-embedded and cross-attention must be recomputed per query; OWLv2/YOLOE-style models allow caching text embeddings and re-querying cheaply — relevant if grounding is run at query time over many candidate images.
- SAM 3 at 848M params is ~3.4 GB in fp32 / ~1.7 GB fp16 by arithmetic, so it might load on 4 GB in half precision, but activations at 1008×1008 and the lack of an official ONNX/low-VRAM path make it a risky fit; no source confirms it running in 4 GB.
- A practical design is to use open-vocabulary detection at index time with a broad vocabulary only sparingly, and reserve phrase grounding for query time on the top-K retrieved images (few images, so even ~1 s/image is acceptable).

### Gaps
- OWLv2 zero-shot LVIS AP / APr and OWLv2-large parameter count not retrieved from a primary source (only the SAM 3 repo's comparison row: OWLv2 43.4 LVIS AP, partially LVIS-trained).
- Licences of the original IDEA-Research/GroundingDINO, MM-Grounding-DINO (mmdetection) and OmDet-Turbo not confirmed this session. Researcher recollection (unsourced): GroundingDINO and mmdetection are Apache-2.0; Grounding DINO 1.5/1.6 Pro and Edge weights are API-only (not open-weight), which would exclude them from a local pipeline; OmDet repo is Apache-2.0.
- Parameter counts for LLMDet / MM-GDINO / OmDet-Turbo not stated on the pages read.
- ONNX availability: no official ONNX export was confirmed for LLMDet, MM-GDINO, OmDet-Turbo, OWLv2, YOLOE or SAM 3 on the pages read (community `onnx-community` exports of OWLv2 / Grounding-DINO-tiny likely exist but were not verified). Ultralytics exports YOLOE/YOLO-World to ONNX (unverified here, and AGPL anyway).
- Text of the "SAM License" (commercial-use and redistribution terms) not read; HF page is gated.
- YOLOE-26 small-size LVIS numbers, and YOLO-World per-size table, not retrieved.

---

## 5. Small text LLMs (≤ 4B) for query rewriting / keyword extraction

### Takeaway
Permissive, well-supported choices in GGUF are Qwen3 (0.6B/1.7B/4B, Apache-2.0; 4B Q4_K_M = 2.5 GB), Qwen3.5-0.8B/2B/4B (Apache-2.0, also multimodal, so one model can serve both captioning and query rewriting), Phi-4-mini (3.8B, MIT, ~2.5 GB Q4_K_M), SmolLM3 (Apache-2.0, ~2 GB at 4-bit) and Gemma 4 E2B/E4B (Apache-2.0 per HF card); Gemma 3 (270M/1B/4B) is under Gemma Terms of Use and LFM2/LFM2.5 under the LFM Open License with a reported US$10M revenue threshold. Query rewriting is a light task, so a ≤1–2B model on CPU is sufficient and avoids competing for the 4 GB of VRAM.

### Cited Findings
- **Qwen3-4B**: Apache-2.0; 4.0B params (3.6B non-embedding), 36 layers; native context 32,768 (validated to 131,072 with YaRN); official GGUF sizes Q4_K_M 2.5 GB, Q5_0 2.82 GB, Q5_K_M 2.89 GB, Q6_K 3.31 GB, Q8_0 4.28 GB; `/think` and `/no_think` soft switches; non-thinking sampling T=0.7, TopP=0.8, TopK=20; presence penalty 1.5 recommended for quantised models — [Qwen/Qwen3-4B-GGUF](https://huggingface.co/Qwen/Qwen3-4B-GGUF)
- **Qwen3.5-0.8B / 2B**: Apache-2.0, natively multimodal, thinking and non-thinking modes, 262,144-token context; Qwen3.5-2B MMLU-Pro 55.3 (non-thinking) / 66.5 (thinking) — [Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B)
- Qwen3.5-0.8B: Apache-2.0, multimodal (secondary) — [BentoML SLM overview](https://bentoml.com/blog/the-best-open-source-small-language-models); MMLU-Pro 29.7% (secondary) — [tech-insider comparison](https://tech-insider.org/gemma-4-vs-phi-4-mini-vs-qwen3-5-2026/); Q4 footprint ~1.6 GB (secondary) — [NYU Shanghai RITS](https://rits.shanghai.nyu.edu/ai/qwen-3-5-small-models-9b-parameters-that-beat-120b/)
- **Gemma 4 E2B / E4B**: Apache 2.0 (HF card); MMLU Pro 60.0% / 69.4%; 128K context; official llama.cpp GGUF repos — [google/gemma-4-E2B-it](https://huggingface.co/google/gemma-4-E2B-it), [llama.cpp docs/multimodal.md](https://raw.githubusercontent.com/ggml-org/llama.cpp/HEAD/docs/multimodal.md)
- Instruction-following in Liquid's table (text-only IFEval): Gemma 4 E4B 87.9, Qwen3.5-4B 86.2, Gemma 4 E2B 83.0, LFM2.5-VL-3B 82.3, Qwen3.5-2B 73.6, InternVL3.5-2B 32.4 — [Liquid AI blog](https://huggingface.co/blog/LiquidAI/lfm2-5-vl-3b)
- **Gemma 3 270M**: released Aug 2025, 32K context, Gemma Terms of Use (not OSI) (secondary) — [tech-insider comparison](https://tech-insider.org/phi-4-mini-vs-gemma-3-vs-llama-3-2-2026/)
- **Gemma 3 4B** GGUF: Q4_K_M 2.49 GB, Q8_0 4.13 GB — [ggml-org/gemma-3-4b-it-GGUF](https://huggingface.co/ggml-org/gemma-3-4b-it-GGUF/tree/main)
- **Phi-4-mini**: 3.8B params, 128K context, MIT, ~2.5 GB at GGUF Q4_K_M (secondary) — [dev.to 2026 lightweight models list](https://dev.to/jaipalsingh/15-best-lightweight-language-models-worth-running-in-2026-297g)
- **SmolLM3**: Apache-2.0, fully open (weights, data mixture, training configs); ~2 GB GGUF at 4-bit (secondary) — [plainenglish.io](https://ai.plainenglish.io/5-tiny-language-models-you-need-to-know-in-2026-part-2-cafb5b04a022), [PremAI blog](https://blog.premai.io/best-lightweight-language-models-worth-running)
- **LFM2.5-1.2B**: LFM Open License v1.0; commercial-use limitation reported for organisations above US$10M annual revenue; community GGUF sizes Q2_K 0.45 GB, Q4_K_S 0.65 GB, Q5_K_M 0.79 GB; official Liquid GGUF repos exist (e.g. `LiquidAI/LFM2-1.2B-GGUF`, `LiquidAI/LFM2.5-1.2B-Thinking-GGUF`) — [litert-community/LFM2.5-1.2B-Instruct](https://huggingface.co/litert-community/LFM2.5-1.2B-Instruct), [DhruvalLabs GGUF](https://huggingface.co/DhruvalLabs/LFM2.5-1.2B-Instruct-GGUF), [LiquidAI/LFM2-1.2B-GGUF](https://huggingface.co/LiquidAI/LFM2-1.2B-GGUF); one community repo labels it Apache-2.0, contradicting the others — [SandLogic GGUF](https://huggingface.co/SandLogicTechnologies/LFM2.5-1.2B-Instruct-GGUF)

### Inferences
- If the captioner is already a Qwen3.5 or Gemma 4 E-series model, reusing it (text-only) for query rewriting avoids loading a second LLM — the simplest VRAM plan on 4 GB.
- For a dedicated rewriter kept on CPU, Qwen3-1.7B/Qwen3.5-0.8B/2B or LFM2.5-1.2B class models (≤1.6 GB Q4) are adequate for keyword extraction with a constrained JSON grammar (llama.cpp GBNF); disable thinking mode (`/no_think`) for latency.
- Licence ordering for distribution: Apache-2.0/MIT (Qwen3, Qwen3.5, SmolLM3, Phi-4-mini, Gemma 4 per card) > Gemma Terms (Gemma 3) > LFM Open License (revenue threshold) > Llama community licence.

### Gaps
- Not verified this session: Qwen3-0.6B / 1.7B cards and GGUF sizes, Gemma 3 1B GGUF size, Llama 3.2 1B/3B (licence and sizes), SmolLM2 (135M/360M/1.7B), Phi-4-mini primary card, ONNX builds (e.g. `onnx-community/*`, Phi ONNX GenAI builds). Researcher recollection (unsourced): Qwen3 0.6B/1.7B are Apache-2.0; Llama 3.2 is under the Llama 3.2 Community License (with an EU-related restriction on its multimodal variants, not the text 1B/3B); SmolLM2 is Apache-2.0; Microsoft publishes ONNX builds of Phi-4-mini.
- No benchmark specific to search-query rewriting / keyword extraction for these models was found; quality notes above are general (MMLU-Pro, IFEval).
- LFM Open License text not read on Liquid's own page.

---

## 6. Throughput reality: captions per second on low-end hardware and the cost of indexing 50,000 photos

### Takeaway
Published throughput for small VLMs on 4 GB-class GPUs is nearly non-existent; the few data points (Florence-2-base ≈ 0.65 s per 128-token caption on an L4; SmolVLM ≈ 1.3–1.75 img/s on an RTX 3090; Florence-2 ONNX ≈ 100–300 ms per detailed caption on "mid-range" CUDA, 1–3 s on CPU) imply that captioning 50,000 whole images takes on the order of several hours to a day on a 3050 Ti with a Florence-2/sub-1B-class model, and multiple days with a 2–4B VLM or if every object crop is captioned too; detection is negligible by comparison (tens of minutes).

### Cited Findings
- Florence-2-base on 1× NVIDIA L4, batch 1, `<CAPTION>`, greedy, exactly 128 generated tokens: 652 ms latency, 198 tokens/s; latency scales with output length — [Roboflow Inference docs, Florence-2](https://docs.roboflow.com/models/supported-models/florence-2)
- A .NET ONNX Runtime port of Florence-2 gives rough figures for a 768×768 detailed caption: CPU (modern Xeon/Ryzen) 1–3 s; CUDA mid-range NVIDIA 100–300 ms; DirectML on recent integrated GPU 200–500 ms; `<CAPTION>` outputs ~10–20 tokens, `<DETAILED_CAPTION>` ~30–50 tokens — [Florence2-Sharp performance docs](https://docs.curiosity.ai/florence2-sharp/advanced/performance)
- Secondary: Florence-2-large ~150 ms per image on an RTX 5070 — [botmonster blog](https://botmonster.com/ai/run-vision-models-locally-florence-2-qwen-vl/)
- SmolVLM single-image captioning on an RTX 3090: ~1.3 samples/s, ~1.75 images/s with batching (+30%); 10–20% variance between 3090 pods — [Medium, "Image captioning on multiple GPUs"](https://medium.com/@geronimo7/image-captioning-on-multiple-gpus-0a50cecbdcc4)
- LFM2.5-VL-3B: 116 tokens/s on Ryzen AI Max+ 395, 228 tokens/s on M5 Max (vendor) — [Liquid AI blog](https://huggingface.co/blog/LiquidAI/lfm2-5-vl-3b)
- Moondream 2 (2025-06-21) generation 20–40% faster than prior revision (relative only) — [vikhyatk/moondream2](https://huggingface.co/vikhyatk/moondream2)
- MiniCPM-V 4.6 claims ~1.5× the token throughput of Qwen3.5-0.8B (relative only) — [openbmb/MiniCPM-V-4.6](https://huggingface.co/openbmb/MiniCPM-V-4.6)
- Detector speed: YOLO26n 38.9 ms/img on CPU ONNX, 1.7 ms on T4 TensorRT; RF-DETR-S 3.5 ms and D-FINE-S 3.5 ms on T4 TensorRT FP16 — [Ultralytics YOLO26 docs](https://docs.ultralytics.com/models/yolo26/), [roboflow/rf-detr README](https://github.com/roboflow/rf-detr)

### Inferences (arithmetic on the cited figures; hardware scaling is an assumption, not a measurement)
- Florence-2-base at the L4 figure (0.65 s per 128-token caption): 50,000 images ≈ 32,500 s ≈ 9.0 h. With short `<CAPTION>` outputs (~20 tokens at 198 tok/s ≈ 0.1 s + encoder time) it could be ~2–4 h; with `<MORE_DETAILED_CAPTION>` (100+ tokens) closer to 9 h+. A 3050 Ti laptop GPU is roughly comparable to or slower than an L4, so 3–12 h is a reasonable planning range for whole-image captions.
- At the Florence2-Sharp "mid-range CUDA" figure (0.1–0.3 s per detailed caption): 50,000 images ≈ 1.4–4.2 h; on CPU (1–3 s): 14–42 h.
- SmolVLM at the RTX 3090 figure (1.3–1.75 img/s): 50,000 images ≈ 7.9–10.7 h on a 3090; a 3050 Ti is several times slower than a 3090, suggesting roughly 1–2 days.
- 2–4B GGUF VLMs via llama.cpp: no published 4 GB numbers. If generation ran at ~30–60 tok/s with ~80-token captions plus ~1 s image encoding/prompt processing (assumed, unmeasured), that is ~2.5–4 s per image → 50,000 images ≈ 35–55 h. Treat as an order-of-magnitude placeholder only.
- Captioning object crops multiplies cost by the average number of crops per photo (e.g. 5 crops → 6× the VLM calls). Tagging crops with a classifier/tagger (RAM++, CLIP zero-shot) or captioning only the top few crops is far cheaper than a VLM caption per crop.
- Detection for 50,000 images is minor: YOLO26n-class on CPU at ~39 ms ≈ 33 min; RF-DETR/D-FINE small on GPU likely ~10–30 ms each under ONNX Runtime (assumed) ≈ 8–25 min.
- Because indexing dominates, the pipeline should be resumable/incremental, and the VLM should be the only model on the GPU during the caption pass (run detector and embedder passes separately) given 4 GB.

### Gaps
- No published or community benchmark of any small VLM on an RTX 3050 / 3050 Ti 4 GB was found; nothing for llama.cpp image-encode + caption time for Gemma 3 4B / Gemma 4 E2B / Qwen3.5 / MiniCPM-V 4.6 on low-end GPUs or CPU.
- No tokens/s for Moondream 2 on 4 GB GPUs found.
- Batch-inference throughput for Florence-2 in ONNX Runtime (batched decoder) is undocumented.
- A direct on-device benchmark (100–200 representative photos per candidate) is the only way to replace the estimates above.

---

## 7. Newer notable 2026 releases that supersede the models named in the brief

### Takeaway
Several items in the brief are a generation old by December 2026: Qwen3.5 (Feb 2026) supersedes Qwen2.5-VL/Qwen3-VL at small sizes, Gemma 4 E2B/E4B supersedes Gemma 3 4B / Gemma 3n (and is Apache-2.0 per its card), MiniCPM-V 4.6 and LFM2.5-VL-3B (Aug 2026) are new small-VLM leaders, Moondream 3.1 (Jul 2026) and SAM 3.1 (Mar 2026) update their lines, and YOLO26 plus the expanded RF-DETR family (Atto→2XL) and RT-DETRv4 update the detector field.

### Cited Findings
- Qwen3.5 small series (0.8B, 2B, 4B, 9B; Feb 2026; Apache-2.0; natively multimodal with early-fusion training; 262K context) — [Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B), [Roboflow blog](https://roboflow.com/blog/local-vision-language-models)
- Gemma 4 (E2B, E4B, 12B Unified, 26B A4B, 31B; technical report published Jul 2 2026 per the card; Apache 2.0 on card; E-models add audio; official llama.cpp GGUFs) — [google/gemma-4-E2B-it](https://huggingface.co/google/gemma-4-E2B-it), [llama.cpp docs/multimodal.md](https://raw.githubusercontent.com/ggml-org/llama.cpp/HEAD/docs/multimodal.md)
- MiniCPM-V 4.6 (1.3B, Apache-2.0, 2026; public API news dated 2026-05-17) and MiniCPM-o 4.5 (arXiv 2604.27393) — [openbmb/MiniCPM-V-4.6](https://huggingface.co/openbmb/MiniCPM-V-4.6)
- LFM2.5-VL-3B (2026-08-12); an author comment mentions a future "LFM3-VL-2B", and the post references LFM3 and LFM2.5-24B-A2B — [Liquid AI blog](https://huggingface.co/blog/LiquidAI/lfm2-5-vl-3b)
- InternVL 3.5 (2B, 4B) appears as a baseline in 2026 comparisons (RefCOCO-avg 82.9 / 88.8) — [Liquid AI blog](https://huggingface.co/blog/LiquidAI/lfm2-5-vl-3b)
- Moondream 3.1 9B A2B (2026-07-07, Moondream License 1.0, adds `segment`) — [Moondream 3.1 model page](https://moondream.ai/models/moondream_3-1_9B_A2B)
- SAM 3.1 Object Multiplex (2026-03-27) — [facebookresearch/sam3](https://github.com/facebookresearch/sam3)
- YOLO26 (Ultralytics; Roboflow lists release Oct 2025, press release Jan 14 2026, paper arXiv 2606.03748) and YOLOE-26 — [Ultralytics YOLO26 docs](https://docs.ultralytics.com/models/yolo26/), [Roboflow playground](https://playground.roboflow.com/models/ultralytics/yolo26), [BusinessWire](https://www.businesswire.com/news/home/20260114168538/en)
- RF-DETR line now spans Atto/Femto/Pico (PML 1.0), N/S/M/L (Apache-2.0), XL/2XL (PML 1.0), segmentation N–2XL and a keypoint preview (Apache-2.0) — [roboflow/rf-detr README](https://github.com/roboflow/rf-detr)
- RT-DETRv4 (arXiv 2510.25257; distillation from vision foundation models; L 55.4 AP, X 57.0 AP) — [arXiv 2510.25257](https://arxiv.org/pdf/2510.25257)
- DEIMv2 (DINOv3-based, Sep 2025; FLOPs table corrected 2026-10-22; non-commercial licence) — [Intellindust-AI-Lab/DEIMv2](https://github.com/Intellindust-AI-Lab/DEIMv2), [DEIMv2 LICENSE.md](https://raw.githubusercontent.com/Intellindust-AI-Lab/DEIMv2/main/LICENSE.md)
- LLMDet merged into Transformers 4.55.0 (2025-08-06) — [iSEE-Laboratory/LLMDet](https://github.com/iSEE-Laboratory/LLMDet)
- Moondream 2 has had no new revision since 2025-06-21; Florence-2's card is unchanged (MIT, custom code) — [vikhyatk/moondream2](https://huggingface.co/vikhyatk/moondream2), [microsoft/Florence-2-large](https://huggingface.co/microsoft/Florence-2-large)

### Inferences
- A December-2026 shortlist for this laptop, by role: (1) captioning/tagging — Florence-2-base/large (ONNX, MIT) as the fast baseline, MiniCPM-V 4.6 or Qwen3.5-2B (GGUF, Apache-2.0) for richer captions, RAM++ ONNX for tags; (2) closed-set crops — RF-DETR-N/S or D-FINE-S/M (Apache-2.0, ONNX); (3) open-vocabulary/grounding — LLMDet-tiny or OWLv2-base (Apache-2.0), or grounding via the captioning VLM / Florence-2 phrase grounding at query time; (4) query rewriting — reuse Qwen3.5-0.8B/2B, or Qwen3-1.7B/4B, Phi-4-mini on CPU.
- Since Moondream 2 and Florence-2 have been static since mid-2025, their main remaining advantages are size, permissive licences and mature runtimes rather than accuracy.

### Gaps
- Exact release dates for Gemma 4, YOLO26 (Oct 2025 vs Jan 2026 sources differ) and MiniCPM-V 4.6 were not pinned down on primary pages.
- Could not reach one 2026 roundup (tinyweights.dev, DNS failure); other 2026 releases may exist that were not surfaced (e.g. "MiniCPM5", "DeepSeek-VL2-Tiny", "VisionPsy-Nano", "AuroraEdge-V-2B" appeared only as search-result titles and were not examined).
- Whether Qwen3.5 / MiniCPM-V 4.6 / LFM2.5-VL vision support is fully merged in upstream llama.cpp (they are absent from the official `ggml-org` list, though vendor GGUF repos claim llama.cpp support) should be tested with the Rust bindings' `mtmd` API before committing.
