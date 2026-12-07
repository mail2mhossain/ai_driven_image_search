# Local (self-hosted, open-weight) embedding models for image search — state as of December 2026

Scope: open-weight models runnable locally on an RTX 3050 Ti (4 GB VRAM) / 32 GB RAM / Windows via ONNX Runtime from Rust. Research date: 2026-12-07. All numbers below are quoted from the linked source; anything not confirmed in this session is listed under "Gaps" or explicitly marked "unverified". VRAM figures are my own arithmetic (parameter count x bytes per weight) and are placed under "Inferences", never under "Cited Findings".

Reading note on tool reliability: page contents were extracted by an automated fetcher; where it warned that table rows were matched by inference, that is flagged inline.

## DINOv2 vs DINOv3: what changed, sizes, licence/gating, ONNX exports, instance retrieval

### Takeaway
DINOv3 (Aug 2025) is clearly stronger than DINOv2 for image-to-image instance retrieval at every size (e.g. ViT-B Oxford-Hard 58.5 vs 51.0), and official-looking ONNX exports of every distilled size exist under `onnx-community`; the cost is a custom, gated "DINOv3 License" instead of DINOv2's Apache 2.0. Vision-language encoders (SigLIP 2, PE-Core) are far behind both DINO versions on classic instance-retrieval benchmarks.

### Cited Findings

**What changed**
- DINOv3 teacher grows from ViT-giant (1.1B) to ViT-7B (6.7B); patch size 14 -> 16; learnable position embeddings -> RoPE; teacher embedding dim 1536 -> 4096; 4 register tokens kept; new "Gram anchoring" regulariser to keep dense features stable over long training; constant LR/weight-decay/EMA schedules; pretraining set LVD-1689M curated from ~17 billion Instagram images. — [DINOv3 paper, arXiv 2508.10104](https://arxiv.org/html/2508.10104v1)
- Meta describes DINOv3 as a 7x larger model trained on a 12x larger dataset than DINOv2. — [Meta AI blog](https://ai.meta.com/blog/dinov3-self-supervised-vision-model/?asuniq=8e20b91a)

**Sizes (DINOv3)**
- Parameter counts: ViT-S/16 21M, ViT-S+/16 29M, ViT-B/16 86M, ViT-L/16 300M, ViT-H+/16 840M, ViT-7B/16 6,716M; ConvNeXt Tiny 29M, Small 50M, Base 89M, Large 198M. ViT-L and ViT-7B also have satellite (SAT-493M) variants. — [facebookresearch/dinov3 README](https://github.com/facebookresearch/dinov3)
- Embedding dimensions: ViT-S 384, ViT-S+ 384, ViT-B 768, ViT-L 1024, ViT-H+ 1280, ViT-7B 4096 (ConvNeXt dims not stated on the card). — [facebook/dinov3-vits16-pretrain-lvd1689m model card](https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m)
- Input: any H x W that is a multiple of 16 (otherwise cropped to nearest smaller multiple). At 224x224 the output is 1 CLS + 4 register + 196 patch tokens = 201 tokens; `pooler_output` is the global descriptor. — [facebook/dinov3-vits16 model card](https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m)
- A text-aligned variant exists: `dinov3_vitl16_dinotxt_tet1280d20h24l` (ViT-L/16 backbone + text tower, loaded via PyTorch Hub). — [facebookresearch/dinov3 README](https://github.com/facebookresearch/dinov3)
- Repo changelog: HF Hub 2025-08-14; Transformers >= 4.56.0 (2025-08-29); timm >= 1.0.20 (2025-09-17); ConvNeXt distillation code 2025-11-20; CHMv2 canopy-height model 2026-03-10; metadata-guided training code ("FINO" branch) 2026-06-12. No new general-purpose backbone ("DINOv4") is listed as of the README fetched 2026-12-07. — [facebookresearch/dinov3 README](https://github.com/facebookresearch/dinov3)

**Licence and gating**
- DINOv3 weights are under the custom "DINOv3 License" (HF tag `dinov3-license`); the HF repos are gated ("You need to agree to share your Hugging Face information to access this model"); GitHub weights require a Meta request form, URLs arrive by e-mail. — [HF model card](https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m); [GitHub README](https://github.com/facebookresearch/dinov3); [DINOv3 License text](https://ai.meta.com/resources/models-and-libraries/dinov3-license)
- A GitHub issue notes that DINO, DINOv2 and SAM are Apache 2.0, whereas DINOv3's custom terms "seem to allow" commercial use but require ad-hoc legal review. Meta's blog calls it a commercial licence. — [dinov3 issue #31](https://github.com/facebookresearch/dinov3/issues/31); [Meta AI blog](https://ai.meta.com/blog/dinov3-self-supervised-vision-model/?asuniq=8e20b91a)

**ONNX availability (confirmed via HF API listing on 2026-12-07)**
- `onnx-community` hosts: `dinov3-vits16-pretrain-lvd1689m-ONNX`, `dinov3-vits16plus-...-ONNX`, `dinov3-vitb16-...-ONNX`, `dinov3-vitl16-...-ONNX`, `dinov3-vith16plus-...-ONNX`, `dinov3-vitl16-pretrain-sat493m-ONNX`, `dinov3-convnext-{tiny,small,base,large}-pretrain-lvd1689m-ONNX`, plus `...vits16...-ONNX-MHA` variants (all created 2025-08-14/21). No ViT-7B ONNX. — [HF API: onnx-community dinov3](https://huggingface.co/api/models?author=onnx-community&search=dinov3&limit=100)
- A third-party listing shows the onnx-community DINOv3 repos tagged transformers.js/ONNX with licence "other" (i.e. the DINOv3 licence carries over). — [Mixpeek model listing](https://mixpeek.com/model/onnx-community/dinov3-vits16-pretrain-lvd1689m-ONNX)
- `kornia/dinov3` is a separate ONNX export of ViT-S/16 for retrieval / place recognition with practical caveats: the `.onnx.data` sidecar is mandatory; hand-rolled pooling must skip register tokens (indices 1-4); FP16 produced all-NaN for this model in their TensorRT build (they use BF16). — [kornia/dinov3](https://huggingface.co/kornia/dinov3)

**Instance retrieval numbers (DINOv3 paper)**
- Table 9, frozen features, Oxford-Hard mAP / Paris-Hard mAP / Met GAP / AmsterTime mAP: DINOv3 ViT-7B 60.7 / 87.1 / 55.4 / 56.5; DINOv2 g/14 58.2 / 84.6 / 44.6 / 48.9; PE-core G/14 32.7 / 68.9 / 10.6 / 23.1; SigLIP 2 g/16 25.1 / 60.9 / 13.9 / 15.5; AM-RADIOv2.5 47.5 / 85.7 / 30.5 / 23.1. CAVEAT: the fetcher matched the PE-core and SigLIP 2 rows by row order ("inferred"); the DINOv2/DINOv3 rows were cross-checked against the paper text (+10.8 Met, +7.6 AmsterTime). — [arXiv 2508.10104 Table 9](https://arxiv.org/html/2508.10104v1)
- Table 14, distilled models, Oxford-Hard mAP: DINOv3 ViT-S 49.5 (21M), ViT-S+ 50.0 (29M), ViT-B 58.5 (86M), ViT-L 63.1 (300M), ViT-H+ 64.5 (840M). Same table: DINOv2 ViT-S 39.5, ViT-B 51.0, ViT-L 55.7; ViT-L PE-core and ViT-L SigLIP 2 score 25.6 and 21.4 (order as reported by fetcher). ConvNeXt variants have no Oxford-H number. — [arXiv 2508.10104 Table 14](https://arxiv.org/html/2508.10104v1)
- dino.txt (text-aligned DINOv3 ViT-L) COCO2017 R@1: I->T 63.7, T->I 45.6; vs SigLIP 2 ViT-L 71.4 / 55.3 and PE ViT-L 75.9 / 57.1. So the text-aligned DINOv3 is roughly 10 points behind SigLIP 2 / PE on text-to-image retrieval. — [arXiv 2508.10104 Table 16](https://arxiv.org/html/2508.10104v1)

### Inferences
- For a 4 GB VRAM budget, DINOv3 ViT-S/16 (21M, 384-d), ViT-S+ (29M, 384-d) and ViT-B/16 (86M, 768-d) are trivially small: weights are ~84 MB, ~116 MB and ~344 MB in fp32 (params x 4 bytes); ViT-L (300M, ~1.2 GB fp32) also fits. ViT-H+ (840M, ~3.4 GB fp32) is marginal and needs fp16; ViT-7B is out of reach. These are arithmetic estimates, not measured figures.
- DINOv3 ViT-B (58.5 Oxford-H) beats DINOv2 ViT-L (55.7) at under a third of the parameters, so DINOv3 ViT-B/16 is the natural default for the image-to-image index if the licence is acceptable.
- If a permissive licence is mandatory, DINOv2 (Apache 2.0, not gated) remains the fallback at a cost of roughly 7-10 Oxford-H points at equal size.
- Given the kornia FP16-NaN report (TensorRT) and the DINOv3 gating, the project should validate fp16 ONNX output against fp32 before trusting it, and the user must personally accept the licence to download (an agent cannot accept it on the user's behalf).

### Gaps
- Exact DINOv3 licence clauses (redistribution, field-of-use limits) were not read line-by-line; only secondary characterisations were retrieved. Needs a direct read before any commercial distribution.
- Whether the `onnx-community` DINOv3 repos are themselves gated, and which quantised files (fp16/q8/q4) they contain, was not confirmed (file listings were not fetched).
- DINOv2 parameter counts, dims (S 384 / B 768 / L 1024 / g 1536), the `-with-registers` variants and `onnx-community`/`Xenova` DINOv2 exports were not re-verified in this session; these are from prior knowledge only (unverified).
- ILIAS (CVPR 2025, 1,000 instances vs 100M distractors) per-model mAP tables could not be retrieved (403/404 on full text). Only the abstract was read.
- No DINOv3 ConvNeXt instance-retrieval numbers found.

## SigLIP 2, CLIP successors, MetaCLIP 2, Perception Encoder, MobileCLIP/MobileCLIP2, EVA-CLIP, TinyCLIP, OpenCLIP: best text-to-image trade-off under 4 GB VRAM; which are multilingual

### Takeaway
SigLIP 2 (Apache 2.0, multilingual, full set of `onnx-community` exports) is the best-documented permissive choice: B/16 at 256 px already gives COCO T->I R@1 53.2 with an 86M vision tower, and So400m adds only ~2-3 points on English but ~8 points on multilingual XM3600. PE-Core is slightly stronger on English COCO (L/14: 57.1) but is only confirmed in ONNX for B16 and L14, and its multilingual ability is undocumented. MetaCLIP 2 is multilingual but CC-BY-NC; MobileCLIP2 is tiny and fast but under Apple's research-model terms.

### Cited Findings

**SigLIP 2 (Google, Feb 2025)**
- Sizes: ViT-B (86M), L (303M), So400m (400M), g (1B) vision towers; variants B/32, B/16, L/16, So/14, So/16, g/16; trained on WebLI covering 109 languages; evaluated on XM3600 (36 languages). — [SigLIP 2 paper, arXiv 2502.14786](https://arxiv.org/html/2502.14786v1)
- Licence Apache-2.0 on the HF card (`google/siglip2-base-patch16-224`, listed as 0.4B total params, F32; no gating notice shown). — [google/siglip2-base-patch16-224](https://huggingface.co/google/siglip2-base-patch16-224)
- Zero-shot retrieval R@1 (T->I / I->T), paper Table 1:

| Model | Res | COCO | Flickr30k | XM3600 |
|---|---|---|---|---|
| B/32 | 256 | 47.2 / 63.7 | 75.5 / 89.3 | 38.3 / 49.0 |
| B/16 | 224 | 52.1 / 68.9 | 80.7 / 93.0 | 40.3 / 50.7 |
| B/16 | 256 | 53.2 / 69.7 | 81.7 / 94.4 | 40.7 / 51.0 |
| B/16 | 384 | 54.6 / 71.4 | 83.8 / 94.9 | 41.2 / 51.6 |
| B/16 | 512 | 55.2 / 71.2 | 84.5 / 95.5 | 41.4 / 52.0 |
| L/16 | 256 | 54.7 / 71.5 | 84.1 / 94.5 | 46.5 / 56.5 |
| L/16 | 384 | 55.3 / 71.4 | 85.0 / 95.2 | 47.1 / 56.3 |
| L/16 | 512 | 55.2 / 72.1 | 85.3 / 95.8 | 47.4 / 56.7 |
| So/14 | 224 | 55.1 / 71.5 | 84.3 / 94.6 | 47.9 / 57.5 |
| So/14 | 384 | 55.8 / 71.7 | 85.7 / 94.9 | 48.4 / 57.5 |
| So/16 | 256 | 55.4 / 71.5 | 84.4 / 94.2 | 48.1 / 57.5 |
| So/16 | 384 | 56.0 / 71.2 | 85.3 / 95.9 | 48.3 / 57.5 |
| So/16 | 512 | 56.0 / 71.3 | 85.5 / 95.4 | 48.3 / 57.6 |
| g/16 | 256 | 55.7 / 72.5 | 85.3 / 95.3 | 48.2 / 58.2 |
| g/16 | 384 | 56.1 / 72.8 | 86.0 / 95.4 | 48.6 / 57.9 |

  — [arXiv 2502.14786 Table 1](https://arxiv.org/html/2502.14786v1)
- Baselines in the same table (COCO T->I / I->T; Flickr T->I / I->T): SigLIP (v1) B/16-224 47.2/64.5, 77.9/89.6 (XM3600 22.4/29.3); SigLIP L/16-256 51.2/69.6, 81.3/92.0; OpenCLIP L/14-224 46.1/62.1, 75.0/88.7; EVA-CLIP L/14-224 47.5/63.7, 77.3/89.7; OpenAI CLIP L/14-224 36.5/56.3, 65.2/85.2; MetaCLIP (v1) L/14 COCO T->I 55.7, Flickr T->I 83.3; DFN L/14 COCO T->I 59.6, Flickr T->I 84.7 (DFN's filter network was fine-tuned on ImageNet/COCO/Flickr, so not strictly zero-shot). — [arXiv 2502.14786 Table 1](https://arxiv.org/html/2502.14786v1)
- NaFlex: one checkpoint per size supporting native aspect ratio and sequence lengths 64-1024; reported to beat fixed-resolution variants on most retrieval benchmarks, especially at short sequence lengths. — [arXiv 2502.14786](https://arxiv.org/html/2502.14786v1)
- So400m embedding size is 1,152 dims (4,608 bytes per float32 vector). — [Mixpeek fusion benchmark, updated 2026-11-15](https://mixpeek.com/guides/does-combining-two-embedding-models-improve-image-search)
- ONNX: `onnx-community` hosts 16 SigLIP 2 exports: base-patch16-{224,256,384,512}, base-patch32-256, large-patch16-{256,384,512}, so400m-patch14-{224,384}, so400m-patch16-{256,384,512}, giant-opt-patch16-{256,384}, and base-patch16-naflex. — [HF API: onnx-community siglip2](https://huggingface.co/api/models?author=onnx-community&search=siglip2&limit=100)
- Implementation pitfall: an independent November 2026 reproduction got COCO T->I R@1 52.10 for SigLIP 2 So/14-384 with captions "as typed" versus 55.81 after lowercasing queries (+3.71, 95% CI 3.32-4.10; Flickr30k +4.22). Text preprocessing (lowercasing) mattered more than adding a second model. — [Mixpeek fusion benchmark](https://mixpeek.com/guides/does-combining-two-embedding-models-improve-image-search)

**Meta Perception Encoder (PE-Core, Apr 2025; small variants Jul 2025)**
- Variants and zero-shot numbers (ImageNet-1k top-1 / COCO T->I): T/16-384 62.1 / 33.0; S/16-384 72.7 / 42.6; B/16-224 78.4 / 50.9; L/14-336 83.5 / 57.1; G/14-448 85.4 / 58.1. — [facebookresearch/perception_models README](https://github.com/facebookresearch/perception_models)
- Repository badges list Apache-2.0 for code and model (a separate LICENSE.PE file exists; text not read). Latest update listed is 2025-12-16 (PE-AV, PE-A-Frame); no 2026 PE-Core successor listed. — [perception_models README](https://github.com/facebookresearch/perception_models)
- ONNX: `onnx-community/PE-Core-B16-224-ONNX` and `onnx-community/PE-Core-L14-336-ONNX` exist; no onnx-community export for T16/S16/G14 appeared in the listing (community exports `bep256/PE-Core-*-ONNX` also exist). — [HF API: pe-core search](https://huggingface.co/api/models?search=pe-core&limit=100)
- PE-core scores poorly on instance-level image-to-image retrieval (Oxford-H 32.7 for G/14; see DINOv3 section, row assignment inferred). — [arXiv 2508.10104](https://arxiv.org/html/2508.10104v1)

**MetaCLIP 2 ("worldwide", Jul/Aug 2025)**
- Full models: ViT-H/14 (224, 378) and ViT-bigG/14 (224, 378), XLM-V tokenizer, 29B seen pairs; CVQA-LOCAL zero-shot 57.4 / 58.2 / 60.7 / 62.0. Distilled: ViT-S/16 (224/384: 46.9/47.4), ViT-M/16 (49.3/50.7), ViT-B/32 (49.1/50.0), ViT-B/16 (50.9/51.5), ViT-L/14-224 (56.5), plus mT5-tokenizer variants. On HF since 2025-08-25 (`facebook/metaclip-2-worldwide-*`). — [facebookresearch/metaclip README](https://github.com/facebookresearch/metaclip)
- Licence: README states "the majority of Meta CLIP is licensed under CC-BY-NC" (non-commercial). — [facebookresearch/metaclip README](https://github.com/facebookresearch/metaclip)

**MobileCLIP / MobileCLIP2 (Apple)**
- MobileCLIP2 (TMLR Aug 2025), params image+text (M) / ImageNet zero-shot / avg of 38 datasets: S0 11.4+63.4 / 71.5 / 59.7; S2 35.7+63.4 / 77.2 / 64.1; B 86.3+63.4 / 79.4 / 65.8; S3 125.1+123.6 / 80.7 / 66.8; L/14 304.3+123.6 / 81.9 / 67.8; S4 321.6+123.6 / 81.9 / 67.5. — [apple/ml-mobileclip README](https://github.com/apple/ml-mobileclip)
- MobileCLIP v1 (CVPR 2024): S0 11.4+42.4 / 67.8; S1 21.5+63.4 / 72.6; S2 35.7+63.4 / 74.4; B 86.3+63.4 / 76.8 (B-LT 77.2). — [apple/ml-mobileclip README](https://github.com/apple/ml-mobileclip)
- Licence: code MIT; model weights under the "Apple ML Research Model TOU" (research terms, not Apache/MIT); training data CC-BY-NC-ND. — [apple/ml-mobileclip README](https://github.com/apple/ml-mobileclip)
- ONNX: no official Apple or onnx-community export appeared; only third-party community exports (e.g. `RuteNL/MobileCLIP2-{S0,S2,S3,S4,B}-OpenCLIP-ONNX`, `AX1Y2JP/MobileCLIP2-*-ONNX`). — [HF API: mobileclip2 search](https://huggingface.co/api/models?search=mobileclip2&limit=100)

**Other / newer**
- TIPSv2 (arXiv 2604.12012, 13 Apr 2026, CVPR 2026; authors incl. Bingyi Cao, Andre Araujo): new image-text encoder family claimed "generally on par with or better than recent vision encoder models" over 9 tasks / 20 datasets; "code and models are released via our project page". Sizes, licence and retrieval numbers were not on the abstract page. — [arXiv 2604.12012](https://arxiv.org/abs/2604.12012)
- OpenVision (arXiv 2505.04601) is a fully open CLIP-style vision encoder family; not evaluated further here. — [arXiv 2505.04601](https://arxiv.org/html/2505.04601v1)

### Inferences
- Under 4 GB VRAM with ONNX Runtime, the realistic permissive candidates are SigLIP 2 B/16 (256 or 384) and SigLIP 2 So400m/16-256 or /14-224. B/16-256 -> So/16-256 buys +2.2 COCO T->I R@1 (53.2 -> 55.4) and +7.4 XM3600 T->I (40.7 -> 48.1) for roughly 4-5x the vision parameters; the multilingual gain is the main reason to step up. Raising B/16 resolution 256 -> 512 buys +2.0 COCO at 4x the tokens.
- Size estimate (arithmetic only): So400m vision tower 400M params ~ 1.6 GB fp32 / 0.8 GB fp16; with the text tower loaded as well the model should still fit in 4 GB in fp16, but activations at 512 px (1,024 tokens) will be tight. Not measured.
- English-only, speed-first option: MobileCLIP2-S2/B (ImageNet 77.2/79.4 with 36-86M image towers), but licence is Apple research TOU and ONNX is third-party only.
- Multilingual status: SigLIP 2 = multilingual by design (109 training languages; cited). MetaCLIP 2 = multilingual ("worldwide", XLM-V tokenizer; cited) but non-commercial. PE-Core, MobileCLIP/2, OpenAI CLIP, EVA-CLIP, DFN = no multilingual claim found in the sources read; treat as English-centric (unverified assumption).
- Bengali specifically: SigLIP 2's XM3600 evaluation covers 36 languages; whether Bengali per-language recall is good was not confirmed.

### Gaps
- SigLIP 2 embedding dims for B (768) and L (1024) and text-tower parameter counts were not confirmed in this session (only So400m = 1,152 was cited). SigLIP 2's fixed 64-token text padding requirement is prior knowledge, unverified here.
- Quantised (fp16/q8/q4) file availability and sizes inside each `onnx-community/siglip2-*` repo were not listed.
- PE-Core parameter counts, embedding dims, Flickr numbers, multilingual support: not stated on the README.
- MetaCLIP 2 parameter counts, language count, COCO/Flickr/XM3600 numbers and ONNX exports: not found.
- MobileCLIP2 COCO/Flickr retrieval R@1 numbers: in the paper (arXiv 2508.20691) but not extracted.
- EVA-CLIP (beyond the single L/14 baseline row), TinyCLIP and specific OpenCLIP/DFN checkpoints (params, licences, ONNX): not researched in this session; no claims made.
- TIPSv2 sizes, licence, numbers and ONNX: unknown.
- No single source benchmarks SigLIP 2, PE-Core, MetaCLIP 2 and MobileCLIP2 under one protocol; cross-paper comparisons mix setups.

## Unified multimodal embedders (Jina CLIP v2, jina-embeddings-v4/v5-omni, Nomic, EmbeddingGemma 2, Qwen3-VL-Embedding and other VLM-based embedders, ColPali-family): sizes, licences, ONNX/GGUF, realism on 4 GB VRAM

### Takeaway
The most significant 2026 change for a small-GPU local stack is Google's EmbeddingGemma 2 (paper dated 27 Oct 2026): a 740M-parameter, Apache-2.0, 100+ language text+image+audio+video embedder with an `onnx-community` export as small as 473 MB (q4), so one model can serve both captions and images in a shared 768-d space. VLM-based embedders (Qwen3-VL-Embedding-2B, jina-embeddings-v4) score much higher on MMEB but are 2-4B parameters and only marginal on 4 GB; most Jina models are CC-BY-NC or Qwen-Research licensed.

### Cited Findings

**EmbeddingGemma 2 (Google DeepMind, `google/embeddinggemma-2`)**
- Licence Apache 2.0 (EmbeddingGemma 1 was under the gated Gemma licence). 740M total = 270M text model (130M transformer + 140M embedder) + 170M vision encoder + 300M audio encoder, selectively loadable (text-only ~270M, text+image ~440M). 768-d output, MRL to 512/256/128, 8,192-token shared context, 100+ languages. Image costs 280 tokens by default (adjustable 70-1,120). Paper arXiv 2610.37364, published Oct 27 (2026). — [google/embeddinggemma-2](https://huggingface.co/google/embeddinggemma-2); [onnx-community/embeddinggemma-2-ONNX](https://huggingface.co/onnx-community/embeddinggemma-2-ONNX)
- Benchmarks at 768-d: MTEB multilingual v2 61.36 (v1: 61.15); MTEB code 78.68 (v1: 68.76); MMEB-v2 Image 57.28, VisDoc 67.84, Video 50.67; MSEB retrieval 69.54. MIEB-lite is 65.67 on the Google card but 64.64 on the ONNX card, and MAEB 49.87 vs 49.39 — small discrepancy between the two cards. — [google/embeddinggemma-2](https://huggingface.co/google/embeddinggemma-2); contradicted in detail by [onnx-community/embeddinggemma-2-ONNX](https://huggingface.co/onnx-community/embeddinggemma-2-ONNX)
- MRL truncation: MTEB multilingual 61.17 @512, 60.41 @256, 57.89 @128; card warns 128-d "degrades multimodal quality substantially". — [google/embeddinggemma-2](https://huggingface.co/google/embeddinggemma-2)
- float16 must not be used ("NaN or silently degraded embeddings" without an error); use bfloat16 or float32. — [google/embeddinggemma-2](https://huggingface.co/google/embeddinggemma-2)
- ONNX sizes (all components): fp32 2,929 MB; fp16 1,465 MB (worst-case cosine vs fp32 0.9998); q8 850 MB (0.9997); q4 473 MB (0.975; text 0.988); q4f16 426 MB. Prompts: query `task: search result | query: {q}`; document `title: none | text: {content}`; images take no prefix. — [onnx-community/embeddinggemma-2-ONNX](https://huggingface.co/onnx-community/embeddinggemma-2-ONNX)

**Qwen3-VL-Embedding (Alibaba, Jan 2026)**
- 2B (2,048-d, MRL 64-2048) and 8B (4,096-d); Apache-2.0; 32K context; 30+ languages; text, images, screenshots, video. MMEB-V2: 2B = Image 75.0 / Video 61.9 / VisDoc 79.2 / All 73.2; 8B = 80.1 / 67.1 / 82.4 / 77.8. — [Qwen/Qwen3-VL-Embedding-2B](https://huggingface.co/Qwen/Qwen3-VL-Embedding-2B); [arXiv 2601.04720](https://arxiv.org/abs/2601.04720v1)
- Independent (Zilliz, 27 Mar 2026, small sample) hard-negative cross-modal R@1: Qwen3-VL-2B 0.945, Gemini Embedding 2 0.928, Voyage Multimodal 3.5 0.900, Jina CLIP v2 0.873, OpenAI CLIP ViT-L/14 0.768; Chinese<->English cross-lingual R@1: Qwen3-VL-2B 0.988, Jina v4 0.985, BGE-M3 0.940, Jina CLIP v2 0.934, CLIP ViT-L/14 0.030. — [Zilliz blog](https://zilliz.com/blog/choose-embedding-model-rag-2026.md)
- Vendor-reported successors on MMEB-V2: WeMM-Embedding-2B 77.9 overall and a 9B version 80.6 (WeChat, arXiv 2608.24053); RzenEmbed (arXiv 2510.27350) also open. — [arXiv 2608.24053](https://arxiv.org/pdf/2608.24053); [arXiv 2510.27350](https://arxiv.org/html/2510.27350v1)

**Jina**
- jina-clip-v2: ~0.9B (561M Jina-XLM-RoBERTa text + 304M EVA02-L vision), 1,024-d with Matryoshka down to 64, 512x512 input, 89 languages in body text (94 in metadata tags; Bengali not named on the card), licence CC BY-NC 4.0; `onnx/model.onnx` in repo with fp16/q8/q4 dtypes via Transformers.js. — [jinaai/jina-clip-v2](https://huggingface.co/jinaai/jina-clip-v2)
- jina-embeddings-v4: ~3.8-4B, base Qwen2.5-VL-3B-Instruct, dense 2,048-d (MRL 128/256/512/1024/2048) plus 128-d multi-vector (late interaction), 30+ languages, 32,768 tokens; licence is the Qwen Research License (card states the earlier cc-by-nc-4.0 label was an error) — non-commercial either way; GGUF via separate repo; `onnx-community/jina-embeddings-v4-vllm-{retrieval,text-matching,code}` repos exist. — [jinaai/jina-embeddings-v4](https://huggingface.co/jinaai/jina-embeddings-v4); [HF API listing](https://huggingface.co/api/models?author=onnx-community&search=embed&limit=200)
- jina-embeddings-v5-omni-nano (paper arXiv 2605.08384, published May 8 [2026]): ~1.04B, text (EuroBERT-210m) + image (Qwen3-VL tower) + audio (Whisper-large-v3 encoder) + video, 768-d, MRL truncation supported, CC BY-NC 4.0; a larger sibling `jina-embeddings-v5-omni-small` exists. ONNX export sizes: text 849 MB fp32 / 424 MB fp16 / 263 MB q4f16; vision 1,247 / 622 / 460 MB; audio 3,400 / 1,700 / 1,465 MB; ONNX card resizes images to 224x224. — [jinaai/jina-embeddings-v5-omni-nano](https://huggingface.co/jinaai/jina-embeddings-v5-omni-nano); [onnx-community/jina-embeddings-v5-omni-nano-ONNX](https://huggingface.co/onnx-community/jina-embeddings-v5-omni-nano-ONNX)

**Nomic**
- nomic-embed-vision-v1.5: 92.9M params, Apache-2.0, tagged ONNX, English; shares the embedding space of nomic-embed-text-v1.5 (LiT-style, text tower frozen); ImageNet zero-shot 71.0, Datacomp avg-38 56.8; text queries need the `search_query:` prefix. — [nomic-ai/nomic-embed-vision-v1.5](https://huggingface.co/nomic-ai/nomic-embed-vision-v1.5)

**ColPali family (late interaction, document-page oriented)**
- ColSmol (SmolVLM-based) comes in 256M and 500M sizes; described as non-commercial/research-only due to overlapping licences. — [Qdrant multi-vector course](https://qdrant.tech/course/multi-vector-search/module-2/colpali-family/)
- Third-party table: colSmol-256M scores 79.74 (ViDoRe v1), 66.90 (v1+v2), 20.73 (ViDoRe v3); the same vendor claims ColLFM2-450M beats colSmol-500M. — [sauerkrautlm-colpali listing](https://simple-repository.app.cern.ch/project/sauerkrautlm-colpali)
- Community `athrael-soju/colqwen3.5-4.5B-v3` (Apache 2.0) reported #6 on ViDoRe V3 as of 2026-04-20; NVIDIA Nemotron ColEmbed V2 8B reports 63.42 nDCG@10 on ViDoRe V3 (Feb 2026). — [colqwen3.5-4.5B-v3 card](https://huggingface.co/athrael-soju/colqwen3.5-4.5B-v3); [arXiv 2602.03992](https://arxiv.org/pdf/2602.03992)

### Inferences
- Realism on 4 GB VRAM (arithmetic on parameter counts / cited file sizes, not measured): EmbeddingGemma 2 text+image (~440M; <=1.5 GB even in fp16 for all three towers) = comfortable. nomic-embed-vision-v1.5 (93M) = trivial. jina-clip-v2 (~0.9B, ~1.7 GB fp16) = fits. jina-v5-omni-nano text+vision (~1 GB fp16) = fits. Qwen3-VL-Embedding-2B (~4 GB in fp16 before activations) = does not fit in fp16; only with 4-bit quantisation (GGUF/llama.cpp rather than ONNX Runtime) or CPU with 32 GB RAM, slowly. jina-embeddings-v4 (~4B), Qwen3-VL-8B, ColQwen-class 4B+ = not realistic on GPU.
- EmbeddingGemma 2's MMEB-v2 Image score (57.28) is far below Qwen3-VL-Embedding-2B (75.0): it is the pragmatic small-footprint choice, not the quality leader. No head-to-head against SigLIP 2 on COCO/Flickr T->I was found, so whether it replaces SigLIP 2 for natural-photo search is unproven.
- EmbeddingGemma 2 forbids fp16; the ONNX card nonetheless ships fp16/q4f16 files with stated cosine fidelity — verify numerically on the target GPU before use.
- Late-interaction ColPali-style models target document pages (PDF/screenshots), store hundreds of vectors per image, and are a poor fit for a natural-photo library on this hardware; relevant only if the corpus is mostly screenshots/scans.
- Licence filter: Apache/MIT = EmbeddingGemma 2, Qwen3-VL-Embedding, nomic-embed-vision-v1.5, SigLIP 2. Non-commercial = jina-clip-v2, jina-v5-omni (CC BY-NC 4.0), jina-v4 (Qwen Research License), ColSmol (as reported).

### Gaps
- GME (Alibaba), VLM2Vec, E5-V, Ops-MM-embedding, Nomic Embed Multimodal (ColNomic), ColPali/ColQwen2 base details: not researched in this session; no sizes/licences asserted.
- Qwen3-VL-Embedding ONNX: none confirmed; the card lists 32 quantised derivatives (formats unnamed) and a community GGUF is referenced. Memory requirements not stated on card.
- jina-clip-v2 and jina-v4 benchmark numbers (Flickr/COCO/XM3600/ViDoRe) were not on the cards (they point to arXiv 2412.08802 and 2506.18902).
- jina-v5-omni benchmark numbers and omni-small size: not on the card.
- nomic-embed-vision-v1.5 embedding dim/resolution not on the card (768-d / 224 px from prior knowledge, unverified).
- EmbeddingGemma 2 exact release date, text-to-image retrieval (COCO/Flickr/XM3600) numbers and Bengali-specific quality: not found. Its existence and specs rest on two HF cards fetched 2026-12-07.
- Current MMEB-V2 / ViDoRe V3 leaderboard snapshots for December 2026 were not retrieved.

## Text-only embedders for query -> generated-caption retrieval: multilingual/Bengali, MTEB, ONNX, prefixes

### Takeaway
For short multilingual (incl. Bengali) query -> short caption matching on this hardware, the well-evidenced permissive choices are BGE-M3 (MIT, no prefixes, MIRACL-bn nDCG@10 81.5), multilingual-e5-large, EmbeddingGemma (300M) / EmbeddingGemma 2 (text tower 270M, Apache 2.0), Qwen3-Embedding-0.6B (Apache 2.0, ONNX incl. INT8) and IBM Granite Embedding Multilingual R2 (97M/311M, Apache 2.0, ONNX). jina-embeddings-v5-text leads sub-1B MMTEB (67.0) but is CC BY-NC.

### Cited Findings

| Model | Params | Dim (MRL) | Max tokens | Languages | Licence | MTEB (as cited) | Prefix / prompt | ONNX |
|---|---|---|---|---|---|---|---|---|
| EmbeddingGemma 300m | ~300M | 768 (512/256/128) | 2,048 | 100+ | Gemma licence, gated | Multilingual v2 61.15; English v2 69.67; Q8 60.93; Q4 60.62 | `task: search result \| query: ...` / `title: none \| text: ...` | `onnx-community/embeddinggemma-300m-ONNX` |
| EmbeddingGemma 2 (text part) | 270M text (740M all) | 768 (512/256/128) | 8,192 | 100+ | Apache 2.0 | Multilingual v2 61.36 | same as above | `onnx-community/embeddinggemma-2-ONNX` (fp32/fp16/q8/q4/q4f16) |
| Qwen3-Embedding-0.6B | 0.6B | 1,024 (32-1024) | 32K | 100+ | Apache-2.0 | Multilingual 64.33; English v2 70.70; C-MTEB 66.33 | query: `Instruct: {task}\nQuery:{q}`; docs: none | `onnx-community/Qwen3-Embedding-0.6B-ONNX`, `...-INT8-ONNX` |
| Qwen3-Embedding-4B / 8B | 4B / 8B | 2,560 / 4,096 | 32K | 100+ | not stated on 0.6B card | Multilingual 69.45 / 70.58; English v2 74.60 / 75.22 | same | `onnx-community/Qwen3-Embedding-{4B,8B}-ONNX` |
| jina-embeddings-v5-text-small | 677M (Qwen3-0.6B base) | 1,024 (32-1024) | 32,768 | 119 | CC BY-NC 4.0 | MMTEB 67.0; English 71.7 | `Query:` / `Document:` + LoRA task adapters | ONNX in `onnx/` subfolder; 14 GGUF variants |
| jina-embeddings-v5-text-nano | 239M (EuroBERT-210m base) | 768 (32-768) | 8,192 | 15+ | CC BY-NC 4.0 | MMTEB 65.5; English 71.0 | same | ONNX; GGUF |
| Granite Embedding Multilingual R2 | 311M / 97M (ModernBERT) | not stated (MRL on 311M only) | 32,768 | 200+ (52 enhanced) | Apache 2.0 | MTEB-v2 Retrieval 65.2 / 60.3 | not stated | `onnx-community/granite-embedding-{311m,97m}-multilingual-r2-ONNX` |
| BGE-M3 | 568M | 1,024 | 8,192 | 100+ | MIT | MIRACL-bn nDCG@10 81.5 (avg 71.5) | none required | repo tagged ONNX |
| bge-{small,base,large}-en-v1.5 | n/s | 384 / 768 / 1,024 | 512 | English only | n/s | n/s | n/s | n/s |

Sources for the table:
- EmbeddingGemma 300m: params, dims, 2,048 tokens, Gemma licence + gating, prompts, MTEB at each dim and QAT quantisation, "activations do not support float16". — [google/embeddinggemma-300m](https://huggingface.co/google/embeddinggemma-300m)
- EmbeddingGemma 2. — [google/embeddinggemma-2](https://huggingface.co/google/embeddinggemma-2); [onnx-community/embeddinggemma-2-ONNX](https://huggingface.co/onnx-community/embeddinggemma-2-ONNX)
- Qwen3-Embedding series. — [Qwen/Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B)
- ONNX repo existence (onnx-community embedding listing, incl. Qwen3-Embedding 0.6B/4B/8B, INT8, embeddinggemma-300m, embeddinggemma-2, Granite R2 multilingual 97m/311m and English R2). — [HF API: onnx-community embed](https://huggingface.co/api/models?author=onnx-community&search=embed&limit=200)
- jina-embeddings-v5-text (released 2026-02-18): specs, licence, scores; states Qwen3-0.6B at 64.3 MMTEB was the previous best sub-1B; v4 (3.8B) retrieval avg 63.62 vs v5-small 63.28. — [Jina blog](https://jina.ai/news/jina-embeddings-v5-text-distilling-4b-quality-into-sub-1b-multilingual-embeddings); [jinaai/jina-embeddings-v5-text-small](https://huggingface.co/jinaai/jina-embeddings-v5-text-small); [arXiv 2602.15547](https://arxiv.org/html/2602.15547v1)
- Conflict: the Elastic press release swaps the sizes (small 239M / nano 677M); Jina's own pages say small 677M / nano 239M. — [Elastic IR release](https://ir.elastic.co/news/news-details/2026/Elastic-Introduces-Best-in-Class-Embedding-Models-for-High-Performance-Semantic-Search/default.aspx); contradicted by [Jina blog](https://jina.ai/news/jina-embeddings-v5-text-distilling-4b-quality-into-sub-1b-multilingual-embeddings)
- Granite Embedding Multilingual R2 (May 2026): 311M claimed top-3 among open multilingual models under 500M (65.2 MTEB-v2 Retrieval); 97M claimed best open multilingual under 100M (60.3). — [arXiv 2605.13521](https://arxiv.org/abs/2605.13521)
- BGE-M3: 1,024-d, 8,192 tokens, 100+ languages, MIT, "no longer requires adding instructions to the queries"; BGE v1.5 dims. — [BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3). BGE-M3 = 568M params per [Zilliz blog](https://zilliz.com/blog/choose-embedding-model-rag-2026.md).
- Bengali evidence: BGE-M3 MIRACL dev nDCG@10 = 81.5 on Bengali vs 71.5 all-language average (quoted from the BGE-M3 paper). — [arXiv 2412.17364](https://arxiv.org/pdf/2412.17364)
- Bengali FAQ retrieval over 18 encoders (BRAC University thesis, 2026): multilingual-e5-large best (Acc@1 0.923, MRR@10 0.949), BGE-M3 and multilingual-e5-large-instruct close behind. — [BRAC University thesis](https://dspace.bracu.ac.bd/bitstreams/aef74f93-ebd2-4880-8b64-dc180bbad433/download)
- MTEB(Indic) Bengali subset: BGE-M3 0.700, multilingual-e5-large 0.690 (reported on a third-party model card for a Bangla-tuned e5-small, which itself reports MIRACL-bn 0.614). — [kazalbrur/bangla-embed-e5-small](https://huggingface.co/kazalbrur/bangla-embed-e5-small)
- English-only small models collapse cross-lingually: Chinese<->English hard-negative R@1 nomic-embed-text 0.154 and mxbai-embed-large 0.120 vs BGE-M3 0.940 (Zilliz, small sample). mxbai-embed-large 335M/1,024-d; nomic-embed-text 137M/768-d. MRL 256-d truncation cost: mxbai 2.5%, nomic 0.8%. — [Zilliz blog](https://zilliz.com/blog/choose-embedding-model-rag-2026.md)

### Inferences
- For Bengali + English queries against short captions, English-only families (BGE v1.5 en, mxbai-embed-large, nomic-embed-text v1.5, gte-modernbert, snowflake-arctic-embed English variants) are unsuitable unless captions and queries are both forced to English; multilingual models are required.
- All sub-1B candidates fit easily beside a vision model in 4 GB (e.g. 300M params ~ 1.2 GB fp32 / 0.3 GB int8 — arithmetic estimate), and can also run on CPU with 32 GB RAM.
- If EmbeddingGemma 2 is used for images anyway, its text tower removes the need for a separate caption embedder (one space, one ONNX repo, Apache 2.0). Its MTEB multilingual score (61.36) is below Qwen3-Embedding-0.6B (64.33) and jina-v5-text-small (67.0), so a dedicated text model may still win on caption matching; needs an in-domain test.
- Operational simplicity ranking by prompt handling: BGE-M3 (no prefix) < jina-v5 / e5 (fixed prefixes) < EmbeddingGemma (task template) < Qwen3-Embedding (instruction on queries only). Getting the prefix wrong silently degrades recall.
- MTEB aggregate scores are dominated by long-passage retrieval, classification and clustering; none of the sources measured short-query -> one-sentence-caption retrieval specifically.

### Gaps
- Not verified in this session (prior knowledge only, so not asserted): multilingual-e5 sizes/licence/`query:`/`passage:` prefixes; nomic-embed-text v1.5/v2 details (v2-moe multilingual status); snowflake-arctic-embed-l-v2.0 / m-v2.0; gte-modernbert-base and gte-multilingual-base; mxbai-embed-large licence; jina-embeddings-v3 (licence, task LoRAs); BGE v1.5 parameter counts, licence and query instruction; Xenova/* ONNX repos for these.
- No Bengali-specific results found for snowflake-arctic-embed-l-v2.0, gte-multilingual-base, EmbeddingGemma, Qwen3-Embedding, Granite R2 or jina-v5.
- No December 2026 MTEB/MMTEB leaderboard snapshot was retrieved; rankings quoted are vendor-reported at each model's release.
- Granite R2 embedding dimensions and prompt format not on the abstract page.

## Does combining DINO-style and CLIP/SigLIP-style features help? Is a single SigLIP 2 enough for both image-to-image and text-to-image?

### Takeaway
Direct evidence for DINO+CLIP fusion in general photo retrieval is thin (one remote-sensing preprint shows a gain from calibrated score fusion), but the instance-retrieval gap is large and well documented: SigLIP 2 / PE-Core reach roughly 21-33 mAP on Oxford-Hard where DINOv3 reaches 58-64, so a single SigLIP 2 is adequate for semantic "similar-looking scene" search and text search but weak for "find this exact object/place/near-duplicate". Keeping two separate indexes (DINO for image-to-image, SigLIP 2 for text-to-image) is better supported than concatenating features.

### Cited Findings
- On instance retrieval with frozen global features, ViT-L SigLIP 2 and ViT-L PE-core score 21.4 and 25.6 on Oxford-Hard versus 63.1 for DINOv3 ViT-L and 55.7 for DINOv2 ViT-L; at giant scale SigLIP 2 g/16 25.1, PE-core G/14 32.7 vs DINOv3 7B 60.7 (vision-language rows matched by row order). The paper states weakly-supervised models lag on this task except AM-RADIO (itself a distillation of DINO + CLIP-type teachers; 47.5 Oxford-H). — [arXiv 2508.10104](https://arxiv.org/html/2508.10104v1)
- Conversely DINOv3's text-aligned variant trails SigLIP 2 on text-to-image retrieval (COCO T->I R@1 45.6 vs 55.3). — [arXiv 2508.10104 Table 16](https://arxiv.org/html/2508.10104v1)
- ILIAS benchmark (1,000 instances, 100M YFCC distractors) abstract: domain-specific fine-tuned models fail outside their domain; a linear adaptation layer helps, "especially for vision-language models"; local descriptors remain key for re-ranking under clutter; text-to-image performance of VLMs is "surprisingly close" to their image-to-image performance. — [ILIAS, arXiv 2502.11748](https://arxiv.org/abs/2502.11748)
- Remote-sensing CBIR preprint: calibrated DINOv2-CLIP score-level fusion reached mAP 0.8143 and 0.5693 on two benchmarks, improving over the stronger single backbone; rationale is complementary pretraining objectives. Score fusion, not concatenation. — [arXiv 2503.09867](https://arxiv.org/pdf/2503.09867.pdf)
- Near-identical instance retrieval study (Doppeldwarf-306, Nov 2026): DINOv2 representations excel when shape/size attributes match, but retrieval degrades when colour is added — DINO features are not uniformly better across attributes. — [arXiv 2611.27490](https://arxiv.org/pdf/2611.27490)
- In multimodal-LLM literature, combining DINOv2 low-level spatial features with SigLIP/CLIP semantic features improves downstream VLM tasks (not a retrieval result). — [arXiv 2310.08825](https://arxiv.org/pdf/2310.08825); [arXiv 2407.19832](https://arxiv.org/pdf/2407.19832)
- Fusing two contrastive models for text-to-image (Nov 2026 reproduction): SigLIP 2 So/14-384 + DFN5B CLIP ViT-H/14 with per-image distribution-based score fusion (DBSF) gave COCO T->I R@1 58.10 vs 55.81 for SigLIP 2 alone (+2.30, CI 1.93-2.69); Flickr30k +0.66 (CI -0.06 to 1.36, within noise); four-model fusion Flickr30k +1.58. Fusion fixed 1,438 COCO captions and broke 864. Storage 8,704 bytes/image vs 4,608 (1.9x). Naive RRF keyed on document ID never changed rank 1; fusion must be per image. — [Mixpeek guide, updated 2026-11-15](https://mixpeek.com/guides/does-combining-two-embedding-models-improve-image-search)

### Inferences
- The two families fail in opposite directions (SigLIP/PE weak on exact-instance matching; DINO has no usable text space), so the complementary design is routing by query type rather than fusing: text query -> SigLIP 2 (or EmbeddingGemma 2) index; "more like this image" -> DINOv3/DINOv2 index, optionally score-fused with SigLIP 2 image-image similarity to add semantic similarity. This routing design is my synthesis; no source benchmarked it end to end on a personal photo library.
- Storage cost of dual indexing is small at laptop scale: e.g. 768-d DINOv3-B + 768-d SigLIP 2 B float32 is about 6 KB per image, i.e. ~0.6 GB per 100k images (arithmetic).
- If only one model can be afforded, SigLIP 2 is the one to keep (it covers both tasks at reduced instance precision); a single DINO model cannot do text search.
- The lowercasing result suggests that correct text preprocessing for SigLIP 2 in the Rust pipeline is worth more than a second text-image model.

### Gaps
- No peer-reviewed study was found that tests DINOv3 + SigLIP 2 concatenation or score fusion on general-domain image-to-image retrieval (Oxford/Paris, ILIAS, GLDv2, or personal-photo data).
- SigLIP 2's image-to-image performance on semantic (category/scene-level) similarity benchmarks, as opposed to instance-level ones, was not found.
- ILIAS per-model numbers (which would directly rank SigLIP/SigLIP 2 vs DINOv2/v3 for image-to-image at scale) could not be retrieved; the ILIAS abstract hints VLMs with linear adaptation may be more competitive there than Oxford/Paris numbers suggest — unresolved.
- AM-RADIO (single model distilling both families) licence, sizes and ONNX availability were not researched.

## Newer 2026 releases that supersede or extend the above

### Takeaway
2026 brought no new DINO or SigLIP generation (none found), but several relevant embedders: EmbeddingGemma 2 (Oct 2026, Apache 2.0, multimodal, ONNX), Qwen3-VL-Embedding (Jan 2026), jina-embeddings-v5-text (Feb 2026) and v5-omni (May 2026), IBM Granite Embedding Multilingual R2 (May 2026), TIPSv2 (Apr 2026) and WeMM-Embedding (Aug 2026).

### Cited Findings
- EmbeddingGemma 2: paper arXiv 2610.37364 "Published Oct 27", citation year 2026; Apache 2.0; text+image+video+audio; 740M. — [google/embeddinggemma-2](https://huggingface.co/google/embeddinggemma-2)
- Qwen3-VL-Embedding 2B/8B and Qwen3-VL-Reranker: arXiv 2601.04720 (Jan 2026), Apache-2.0, 8B scored 77.8 MMEB-V2 at release. — [arXiv 2601.04720](https://arxiv.org/abs/2601.04720v1); [HF card](https://huggingface.co/Qwen/Qwen3-VL-Embedding-2B)
- jina-embeddings-v5-text small/nano released 2026-02-18 (CC BY-NC 4.0). — [Jina blog](https://jina.ai/news/jina-embeddings-v5-text-distilling-4b-quality-into-sub-1b-multilingual-embeddings)
- jina-embeddings-v5-omni nano/small (arXiv 2605.08384, May 2026; CC BY-NC 4.0), with `onnx-community` export. — [jinaai/jina-embeddings-v5-omni-nano](https://huggingface.co/jinaai/jina-embeddings-v5-omni-nano)
- Granite Embedding Multilingual R2 97M/311M (arXiv 2605.13521, May 2026; Apache 2.0), with `onnx-community` exports. — [arXiv 2605.13521](https://arxiv.org/abs/2605.13521); [HF API listing](https://huggingface.co/api/models?author=onnx-community&search=embed&limit=200)
- TIPSv2 image-text encoders (arXiv 2604.12012, 13 Apr 2026, CVPR 2026), models released via project page. — [arXiv 2604.12012](https://arxiv.org/abs/2604.12012)
- WeMM-Embedding 2B/9B (arXiv 2608.24053): vendor-reported 77.9 / 80.6 on MMEB-V2. — [arXiv 2608.24053](https://arxiv.org/pdf/2608.24053)
- DINOv3 repo: 2026 additions are downstream (CHMv2, Mar 2026; metadata-guided training code, Jun 2026), not a new backbone generation. — [facebookresearch/dinov3](https://github.com/facebookresearch/dinov3)
- Perception Encoder repo: latest update 2025-12-16 (PE-AV); no 2026 PE-Core successor listed. — [facebookresearch/perception_models](https://github.com/facebookresearch/perception_models)
- A curated list describes NVIDIA "Nemotron 3 Embed" as a top multilingual retriever on RTEB with licensing concerns (secondary source, unverified). — [Mixpeek curated list](https://mixpeek.com/curated-lists/best-embedding-models.md)

### Inferences
- As of 2026-12-07 the "default permissive stack" candidates for this laptop are: DINOv3 ViT-B/16 (or DINOv2 if the licence is unacceptable) for image-to-image; SigLIP 2 B/16 or So400m for text-to-image; and either BGE-M3 / Qwen3-Embedding-0.6B / Granite R2 for captions, or EmbeddingGemma 2 as a single Apache-2.0 model spanning captions and images. All have `onnx-community` exports confirmed by listing.
- Absence of a "SigLIP 3" or "DINOv4" in my searches is weak evidence only (two targeted searches); it is not proof none exists.

### Gaps
- Could not confirm whether SigLIP 3, a newer OpenCLIP flagship, MobileCLIP3, or a PE-Core v2 exist; searches returned nothing, which is not conclusive.
- TIPSv2 and WeMM-Embedding licences, sizes and ONNX availability unknown.
- Whether EmbeddingGemma 2 ONNX graphs run correctly under ONNX Runtime CUDA/DirectML from Rust (`ort` crate) on a 4 GB card was not tested or documented anywhere found; the ONNX card targets transformers.js/WebGPU and warns to keep batches under ~2,700 tokens on WebGPU.
- No measured VRAM/latency numbers on an RTX 3050 Ti were found for any model in this note; all footprint statements are arithmetic from parameter counts or cited file sizes.
