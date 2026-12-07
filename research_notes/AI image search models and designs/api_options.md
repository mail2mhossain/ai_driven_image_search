# Hosted API options for a local-first image search app (state as of 2026-12-07)

All prices are USD list prices. Unless a different date is given, every page below was fetched on 2026-12-07. "Third-party" means the number came from an aggregator or blog and was NOT confirmed on the vendor's own page. Vendor pages that failed to load or did not show the number are listed under Gaps.

Common cost assumptions used throughout (stated once, reused):

- A1. Photos are downscaled client-side to 1024x768 px (0.786 MP) before upload. A cheaper variant uses 512x384 px (0.197 MP).
- A2. One image per request item, no retries, no free-tier credits subtracted (free allotments are listed separately).
- A3. For vision-LLM captioning: 150 text input tokens (instructions + JSON schema) and 150 output tokens (caption + tags) per image. Thinking/reasoning tokens are NOT included; on models where thinking is on by default they are billed as output and will raise the real cost.
- A4. Cost for 10,000 and 100,000 photos = per-image cost x N. Computations are mine (arithmetic from cited prices and token formulas), not vendor quotes.

## Multimodal embedding APIs: which exist, what they accept, what they cost, which lead

### Takeaway
Five vendors offer a true hosted image+text embedding API with verifiable terms: Google `gemini-embedding-2` ($0.00012/image, $0.00006 batch), Voyage `voyage-multimodal-3.5` ($0.60 per billion pixels, 150B pixels free), Cohere `embed-v5.0-pro/fast` (successor to Embed v4), Jina `jina-embeddings-v5-omni-small/nano` (successor to v4), and Amazon Nova Multimodal Embeddings; OpenAI still has no image embedding endpoint. Indexing 100,000 photos costs roughly $1-$50 on any of them, so price is not the deciding factor; lock-in to one embedding space is. No neutral head-to-head text-to-photo benchmark of the current commercial models was found; all leadership claims located are vendor-reported.

### Cited Findings

**Google Gemini API**
- Two embedding models are listed: `gemini-embedding-2` (text, image, video, audio, PDF; 8,192-token input; stable, April 2026) and `gemini-embedding-001` (text only; 2,048 tokens; stable, June 2025) — [Gemini API embeddings docs](https://aistudio.google.com/docs/embeddings)
- `gemini-embedding-2` limits: max 6 images per request, PNG or JPEG; PDF max 6 pages at 258 tokens per page; video max 120 s; audio max 180 s — [Gemini API embeddings docs](https://aistudio.google.com/docs/embeddings)
- Output dimension: Matryoshka, `output_dimensionality` 128 to 3072, default 3072, recommended 768/1536/3072; `gemini-embedding-2` auto-normalises truncated vectors, `gemini-embedding-001` does not — [Gemini API embeddings docs](https://aistudio.google.com/docs/embeddings)
- `gemini-embedding-2` does not support `task_type`; the task goes into the prompt (e.g. query prefix `task: search result | query:`; documents `title: {title} | text: {content}`). Several inputs in one `contents` list produce ONE aggregated embedding; separate `Content` objects give separate embeddings — [Gemini API embeddings docs](https://aistudio.google.com/docs/embeddings)
- The two Gemini embedding spaces are incompatible; moving to `gemini-embedding-2` requires re-embedding everything — [Gemini API embeddings docs](https://aistudio.google.com/docs/embeddings)
- Price, `gemini-embedding-2` standard: text $0.20/1M tokens; image $0.45/1M tokens ($0.00012 per image); audio $6.50/1M; video $12.00/1M ($0.00079 per frame). Batch: text $0.10; image $0.225/1M ($0.00006 per image) — [Gemini API pricing](https://aistudio.google.com/docs/pricing)
- Price, `gemini-embedding-001`: $0.15/1M input tokens; free tier available (batch price was cut off in the fetched copy) — [Gemini API pricing](https://aistudio.google.com/docs/pricing)
- Availability: public preview 10 March 2026 on Gemini API and Vertex AI; Vertex lists `gemini-embedding-2` GA with release date 22 April 2026 — [Vertex AI model page](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/models/gemini/embedding-2?authuser=1), [Google blog](https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-embedding-2/)
- Paper (arXiv 2605.27295, 26 May 2026) reports for Gemini Embedding 2: MSCOCO 62.9 R@1, Vatex 68.8 NDCG@10, MTEB multilingual 69.9, MTEB Code 84.0. The abstract does not say whether the MSCOCO figure is text-to-image — [arXiv 2605.27295](https://arxiv.org/abs/2605.27295)
- Vertex `multimodalembedding@001`: about $0.0001 per image and $0.80/1M text tokens (third-party); an aggregator marks it "Deprecating" — [getmaxim calculator](https://www.getmaxim.ai/bifrost/llm-cost-calculator/provider/vertex_ai/model/multimodalembedding-001), [cloudprice](https://cloudprice.net/models/google-multimodal-embedding?priceUnit=1m)

**Voyage AI (MongoDB)**
- Models: `voyage-multimodal-3.5` (current; 32,000-token context; dimensions 1024 default, 256, 512, 2048) and `voyage-multimodal-3` (legacy, still served; 1024 only) — [Voyage multimodal embeddings docs](https://docs.voyageai.com/docs/multimodal-embeddings)
- Inputs: interleaved text + images in a single input; video (3.5 only); screenshots of PDFs/slides/tables. Image limits: max 16 million pixels, max 20 MB; every 560 pixels = 1 token; max 1,000 inputs, 32,000 tokens per input, 320,000 tokens per request — [Voyage multimodal embeddings docs](https://docs.voyageai.com/docs/multimodal-embeddings)
- Price (both multimodal models): text $0.12/1M tokens; images $0.60 per billion pixels. Images under 50,000 px are billed as 50,000; over 2 million px billed as 2 million; so each image costs $0.00003 to $0.0012. 1000x1000 px = $0.0006 — [Voyage pricing](https://docs.voyageai.com/docs/pricing)
- Free allotment: 200M text tokens and 150B pixels per multimodal model — [Voyage pricing](https://docs.voyageai.com/docs/pricing)
- Batch API: 33% discount, 12-hour window; free credits do not apply to batch; the page does not say which multimodal models support batch — [Voyage pricing](https://docs.voyageai.com/docs/pricing)
- Voyage models are also offered through MongoDB Atlas (native Vector Search integration, and standalone APIs via the MongoDB platform) — [Voyage FAQ](https://docs.voyageai.com/docs/faq)
- An OpenRouter listing exists for `voyage-multimodal-3.5-20260727` (snapshot name suggests a July 2026 revision) — [OpenRouter](https://openrouter.ai/voyageai/voyage-multimodal-3.5-20260727)

**Cohere**
- Current embed models: `embed-v5.0-pro` and `embed-v5.0-fast` (text, images, mixed text/image such as PDFs; dimensions 256/512/768/1024/1536/2048, default 2048; 128k context) and `embed-v4.0` (same modalities; 256/512/1024/1536, default 1536; 128k) — [Cohere models overview](https://docs.cohere.com/docs/models)
- `embed-v5.0-pro` embedding types: float, int8, uint8, binary, ubinary. Image handling: payload up to 20 MB; images above 2,458,624 px are downsampled to that size; below 3,136 px upsampled; png/jpeg/webp/gif; up to 96 images per request; text and images can be interleaved in one `content` list — [Cohere embeddings docs](https://docs.cohere.com/docs/embeddings)
- Embed 5 launched 30 Sept / 1 Oct 2026 (sources differ by a day) on Cohere API, Model Vault, Microsoft Foundry and Amazon SageMaker — [HPCwire](https://www.hpcwire.com/aiwire/2026/10/01/cohere-releases-embed-5-with-pro-and-fast-tiers-for-enterprise-ai/)
- Price (third-party, citing cohere.com/pricing): Embed 5 Pro $0.12/1M text tokens, Embed 5 Fast $0.08/1M text; images $0.40/1M image tokens for both; Embed 4 $0.12 text / $0.47 image. Tokens-per-image is not published — [eesel.ai](https://www.eesel.ai/blog/cohere-embed-5-pricing); OpenRouter also shows $0.40/M image tokens — [OpenRouter](https://openrouter.ai/cohere/embed-5-pro-20261029); contradicted by cloudprice, which lists $0.50/M for "Embed 5 Pro Image" — [cloudprice](https://cloudprice.net/models/cohere-embed-5-pro-image)
- Batch: no discount stated; the Embed Jobs guide reportedly only works with v3.0 models (third-party) — [eesel.ai](https://www.eesel.ai/blog/cohere-embed-5-pricing)
- Cohere-reported ViDoRe V3 (document-screenshot retrieval, not photos): Embed 5 Pro 85.8, Embed 5 Fast 84.5, Voyage 4 Large 83.7, Gemini Embedding 2 83.2, Embed 4 77.0, OpenAI text-embedding-3-large 75.5 (third-party relay of vendor numbers) — [eesel.ai](https://www.eesel.ai/blog/cohere-embed-5-pricing)
- Cohere-reported cross-model pairing (Pro and Fast share one embedding space): all-Pro = 100; Pro index + Fast query 98.4; Fast index + Pro query 97.3; all-Fast 96.6 (third-party relay) — [eesel.ai](https://www.eesel.ai/blog/cohere-embed-5-pricing)
- Embed v4 on Amazon Bedrock is listed at $0.12/1M input tokens (third-party summary of AWS listing) — [Bedrock model card](https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-cohere-embed-v4.html)

**Jina AI (now part of Elastic)**
- Current API embedding models: `jina-embeddings-v5-omni-small` (~1.74B params, 1024-dim, 32K context; text, images, audio, video, PDF in one space), `jina-embeddings-v5-omni-nano` (~1.04B params, 768-dim, 8K context), `jina-embeddings-v4` (3.8B, 32K, text+images; "free but throttled", stated as not suitable for production), `jina-clip-v2` (865M, 8,192 tokens, 89 languages) — [Jina embeddings page](https://jina.ai/embeddings/)
- Reference token cost of one 600x600 image: v5-omni-small ~363 tokens, v5-omni-nano ~362, v4 ~4,840, clip-v2 ~16,000. Images up to 5 MB; PDFs up to 8 MB — [Jina embeddings page](https://jina.ai/embeddings/)
- Rate limits per key: Free 100 RPM / 100K TPM; Paid 500 RPM / 2M TPM; Premium 5,000 RPM / 50M TPM — [Jina embeddings page](https://jina.ai/embeddings/)
- Licences: using the hosted API covers commercial use; self-hosting CC BY-NC 4.0 weights commercially needs a licence (sold by Elastic as "Jina On-Prem"); v4 is under the Qwen Research License with no commercial option — [Jina embeddings page](https://jina.ai/embeddings/)
- Price: the Jina page gives no per-token price. Third-party: v5-omni-small $0.05/1M input tokens — [getmaxim calculator](https://www.getmaxim.ai/bifrost/llm-cost-calculator/provider/jina_ai/model/jina-embeddings-v5-omni-small)

**Amazon Bedrock**
- Nova Multimodal Embeddings: model ID `amazon.nova-2-multimodal-embeddings-v1:0`; output dimensions 3072/1024/384/256 (Matryoshka); announced October 2025; available in US East (N. Virginia) — [AWS announcement](https://aws.amazon.com/about-aws/whats-new/2025/10/amazon-nova-multimodal-embeddings), [AWS News Blog](https://aws.amazon.com/blogs/aws/amazon-nova-multimodal-embeddings-now-available-in-amazon-bedrock)
- Price (third-party, conflicting): $0.00006 per image and $0.0006 per document image, text ~$0.135/1M — [developersdigest](https://www.developersdigest.tech/models/embeddings/amazon-nova-multimodal-embeddings); contradicted by ~$0.0001 per image — [getmaxim calculator](https://www.getmaxim.ai/bifrost/llm-cost-calculator/provider/bedrock/model/amazon.nova-2-multimodal-embeddings-v1-0)

**OpenAI**
- The pricing page lists only text embedding models: `text-embedding-3-small` $0.02/1M, `text-embedding-3-large` $0.13/1M, `text-embedding-ada-002` $0.10/1M. No image or multimodal embedding model is listed — [OpenAI API pricing](https://developers.openai.com/api/docs/pricing)

**Benchmarks**
- MMEB-V2 covers 78 tasks across image, video and visual-document modalities; the scores found are self-reported by open/academic models (e.g. WeMM-Embedding 9B 80.6, Seed-1.6-Embedding 76.9), not the commercial APIs above — [WeMM-Embedding report](https://arxiv.org/pdf/2608.24053), [MMEB-V2 paper](https://www.arxiv.org/pdf/2507.04590)

**Cost to embed photos (my arithmetic, assumptions A1/A2)**

| Model | Per image | 10,000 photos | 100,000 photos | Basis |
|---|---|---|---|---|
| gemini-embedding-2, standard | $0.00012 | $1.20 | $12.00 | Flat per-image price ([pricing](https://aistudio.google.com/docs/pricing)) |
| gemini-embedding-2, batch | $0.00006 | $0.60 | $6.00 | Same page |
| voyage-multimodal-3.5, 1024x768 | $0.000472 | $4.72 | $47.19 | 786,432 px x $0.60/B px ([pricing](https://docs.voyageai.com/docs/pricing)) |
| voyage-multimodal-3.5, 512x384 | $0.000118 | $1.18 | $11.80 | 196,608 px |
| voyage-multimodal-3.5, batch (-33%), 1024x768 | $0.000316 | $3.16 | $31.62 | Batch support for multimodal not confirmed |
| Nova Multimodal Embeddings | $0.00006 (or $0.0001) | $0.60 (or $1.00) | $6.00 (or $10.00) | Third-party prices, conflicting |
| Vertex multimodalembedding@001 | ~$0.0001 | ~$1.00 | ~$10.00 | Third-party; flagged deprecating |
| jina-embeddings-v5-omni-small | ~$0.000018 | ~$0.18 | ~$1.82 | ~363 tokens per 600x600 image x $0.05/1M (price third-party, unconfirmed) |
| Cohere embed-v5.0-pro / fast | unknown | unknown | unknown | $0.40/1M image tokens (third-party) but tokens-per-image unpublished; cost = tokens x $0.40/1M (e.g. $4 per 10k photos for every 1,000 tokens/image) |
| OpenAI | n/a | n/a | n/a | No image embedding endpoint |

- Voyage's 150B free pixels cover about 190,000 photos at 1024x768 (150e9 / 786,432), so a 100k library would be free on the non-batch endpoint — computed from [Voyage pricing](https://docs.voyageai.com/docs/pricing)
- At 1024x768 a Voyage image is ~1,404 tokens (786,432 / 560), so one 320k-token request holds ~227 images — computed from [Voyage docs](https://docs.voyageai.com/docs/multimodal-embeddings)

### Inferences
- Query-time cost is negligible everywhere: a 10-token text query at $0.12-$0.20/1M tokens is about $0.000002, so 1M queries cost a few dollars. The cost and privacy weight sits entirely at index time.
- Gemini's 6-images-per-request cap means 100k photos need at least ~16.7k synchronous requests (or the batch API); Cohere (96/request) and Voyage (~227/request at 1024x768) need far fewer round-trips.
- Voyage's pixel billing rewards client-side downscaling directly (a 4x pixel reduction is a 4x price reduction); Gemini's flat per-image price does not, so downscaling there is only a bandwidth/privacy measure.
- For a photo library, a 768-dim or 1024-dim truncated float vector is ~3-4 KB/photo; 100k photos is 300-400 MB uncompressed. Cohere's int8/binary output types and Matryoshka truncation (all four major vendors) cut this by 4x-32x; only Cohere's quantised output types were confirmed in fetched docs.
- The ViDoRe numbers favour Cohere Embed 5 on document screenshots, but ViDoRe is not a photo benchmark; nothing found supports ranking these APIs on natural-photo text-to-image retrieval.

### Gaps
- No vendor-neutral leaderboard comparing gemini-embedding-2, embed-v5.0, voyage-multimodal-3.5, jina-v5-omni and Nova on Flickr30k/COCO text-to-image was found. The arXiv Gemini Embedding 2 full tables (which reportedly compare against Voyage, Nova and multimodalembedding@001) were not retrieved.
- Cohere official prices: cohere.com/pricing did not render any Embed/Rerank price in the fetch; the $0.40 vs $0.50 image-token discrepancy is unresolved, and tokens-per-image is unpublished.
- Jina official per-token price not shown on jina.ai/embeddings; only a third-party $0.05/1M figure.
- AWS: aws.amazon.com/bedrock/pricing and /nova/pricing did not expose Nova Multimodal Embeddings or Titan Multimodal Embeddings G1 rates in the fetched text. Titan Multimodal Embeddings G1 price and current status: unknown. Nova regional availability beyond us-east-1: unknown.
- Voyage `output_dtype` quantisation for multimodal models: the docs page fetched does not mention it. Voyage rate limits (TPM/RPM) not retrieved.
- Gemini embedding rate limits; Vertex `gemini-embedding-2` and `multimodalembedding@001` official prices (Vertex pricing page returned only a title).
- Nomic (hosted multimodal embedding API), Mixedbread (multimodal embedding API) and Twelve Labs Marengo (per-image price): no information found; search returned nothing relevant.

## Vision LLM APIs for captioning, tagging, OCR, structured extraction: models, image token accounting, price per captioned image, bounding boxes

### Takeaway
Cheapest verified per-captioned-image options are `gemini-2.5-flash-lite` (~$0.00018/image, ~$0.00009 batch) and `claude-haiku-5-5` (~$0.00019/image, ~$0.0001 batch), then `gpt-5.6-luna` / `gpt-5.4-nano` (~$0.0004); 100,000 photos captioned costs roughly $9-$40 on these tiers versus $390-$770 on Sonnet/Opus/Terra-class models. Gemini documents native `box_2d` boxes (0-1000 normalised) and segmentation masks; Claude documents pixel-coordinate bounding boxes with an "approximate" caveat; OpenAI's fetched docs do not document box output.

### Cited Findings

**Anthropic Claude**
- Current model IDs and prices per 1M tokens (input / output): `claude-haiku-5-5` $0.10 / $0.50 for prompts up to 100K tokens ($0.50 / $2.50 above); `claude-haiku-4-5` $1 / $5; `claude-sonnet-5-5` $2 / $10; `claude-sonnet-5` $2 / $10; `claude-opus-5-5` $4 / $20; `claude-opus-5` $5 / $25; `claude-fable-5-2` $8 / $40 — [Claude pricing](https://platform.claude.com/docs/en/about-claude/pricing)
- Batch API: 50% off input and output (e.g. Haiku 5.5 $0.05 / $0.25; Sonnet 5.5 $1 / $5; Opus 5.5 $2 / $10). Batch and prompt-caching discounts stack — [Claude pricing](https://platform.claude.com/docs/en/about-claude/pricing)
- Prompt caching: 5-minute write 1.25x, 1-hour write 2x, read 0.1x base input on most models (0.05x on Opus 5.5 and Sonnet 5.5; Haiku 5.5 read $0.01/1M) — [Claude pricing](https://platform.claude.com/docs/en/about-claude/pricing)
- No free tier; minimum credit purchase $5. US-only inference (`inference_geo: "us"`) costs 1.1x on Claude 4.6+ models; default routing is global — [Claude pricing](https://platform.claude.com/docs/en/about-claude/pricing)
- Image tokens: each 28x28-px patch is one visual token; cost = ceil(width/28) x ceil(height/28). High-resolution tier (Claude 4.7 and later): max long edge 2,576 px, max 4,784 visual tokens. Standard tier (all other models): 1,568 px, 1,568 tokens. Larger images are downscaled automatically — [Claude vision docs](https://platform.claude.com/docs/en/build-with-claude/vision)
- Examples from the docs: 200x200 = 64 tokens; 1000x1000 = 1,296; 1920x1080 = 1,560 (standard) or 2,691 (high-res); 3840x2160 = 1,560 or 4,784 — [Claude vision docs](https://platform.claude.com/docs/en/build-with-claude/vision)
- Limits: JPEG/PNG/GIF/WebP; 10 MB per image (base64) on the Claude API, 5 MB on Bedrock; 8000x8000 px max; up to 600 images per request (100 on 200k-context models); above 20 images per request each must be at most ~3,000 px per side; 128 MB request limit — [Claude vision docs](https://platform.claude.com/docs/en/build-with-claude/vision)
- Bounding boxes: Claude returns absolute pixel coordinates relative to the resized image it processed; the docs call coordinate/localisation output "approximate" and advise verifying — [Claude vision docs](https://platform.claude.com/docs/en/build-with-claude/vision)
- Tokeniser note: Claude 4.7+ models produce roughly 30% more tokens for the same text than earlier models — [Claude pricing](https://platform.claude.com/docs/en/about-claude/pricing)
- Rate limits are tiered (Start / Build / Scale); numeric values were not on the pricing page — [Claude pricing](https://platform.claude.com/docs/en/about-claude/pricing)

**Google Gemini (Gemini Developer API, paid tier, per 1M tokens input / output; batch in brackets)**
- `gemini-2.5-flash-lite` $0.10 / $0.40 (batch $0.05 / $0.20), free tier available — [Gemini API pricing](https://aistudio.google.com/docs/pricing)
- `gemini-3.1-flash-lite` $0.25 / $1.50 (batch $0.125 / $0.75); `gemini-3.5-flash-lite` $0.30 / $2.50 (batch $0.15 / $1.25) — [Gemini API pricing](https://aistudio.google.com/docs/pricing)
- `gemini-3.8-flash` $0.75 / $3.75 through 2026, rising to $1.50 / $7.50 from 2027 (batch $0.375 / $1.875 through 2026); `gemini-3.6-flash` same prices — [Gemini API pricing](https://aistudio.google.com/docs/pricing)
- `gemini-4-hydrogen` $1.50 / $7.50; `gemini-4-neon` $3 / $15; `gemini-4-carbon` $4 / $20; `gemini-3.1-pro-preview` $2 / $12 (up to 200k tokens). Output prices include thinking tokens — [Gemini API pricing](https://aistudio.google.com/docs/pricing)
- Image tokens: both sides <=384 px = 258 tokens; larger images are tiled into 768x768 tiles at 258 tokens each (crop unit = floor(min(w,h)/1.5); 960x540 = 6 tiles). Gemini 3+ adds a `media_resolution` parameter that caps tokens per image; per-level token counts are not listed on the page — [Gemini image understanding docs](https://aistudio.google.com/docs/image-understanding)
- Formats PNG/JPEG/WEBP/HEIC/HEIF; up to 3,600 images per request; 20 MB inline request limit (File API beyond) — [Gemini image understanding docs](https://aistudio.google.com/docs/image-understanding)
- Native grounding: object detection returns `box_2d` as [ymin, xmin, ymax, xmax] normalised to 0-1000; from Gemini 2.5 on, segmentation returns a JSON list with `box_2d`, `label` and a mask — [Gemini image understanding docs](https://aistudio.google.com/docs/image-understanding)

**OpenAI (Standard tier, per 1M tokens input / cached / output)**
- `gpt-5.6-luna` $0.20 / $0.02 / $1.20; `gpt-5.6-terra` $2 / $0.20 / $12; `gpt-5.6-sol` $5 / $0.50 / $30; `gpt-5.4-mini` $0.75 / $0.075 / $4.50; `gpt-5.4-nano` $0.20 / $0.02 / $1.25; `gpt-5-mini` $0.25 / $0.025 / $2 and `gpt-5-nano` $0.05 / $0.005 / $0.40 (both marked deprecated in the vision guide). GPT-6 models are also listed (e.g. `gpt-6.2-sol` $2 / $10). Batch rates are about half of Standard — [OpenAI API pricing](https://developers.openai.com/api/docs/pricing)
- Image tokens (patch-based, GPT-5.x and GPT-6): patches = ceil(w/32) x ceil(h/32); billable tokens = ceil(patches x multiplier); multiplier 1.2 for gpt-6-astra, gpt-5.6 family, gpt-5.5, gpt-5.4 family, gpt-5.2; 1.5 for gpt-5-nano. `high` detail caps at 2,500 patches / 2048 px; 1024x1024 = 1,229 tokens at multiplier 1.2 — [OpenAI images and vision guide](https://developers.openai.com/api/docs/guides/images-vision)
- Quirk: on the gpt-5.4 family `low` detail has a 6,144-patch budget and "can cost more than `high`"; on gpt-5.6 `low` fits the image into 512x512 — [OpenAI images and vision guide](https://developers.openai.com/api/docs/guides/images-vision)
- Limits: PNG/JPEG/WEBP/non-animated GIF; up to 1,500 images and 512 MB per request — [OpenAI images and vision guide](https://developers.openai.com/api/docs/guides/images-vision)

**Mistral**
- Pixtral is retired: `pixtral-12b-2409` retired 31 Dec 2025; `pixtral-large-2411` deprecated 27 Feb 2026, retired 31 May 2026. Vision is now described for Ministral 3 (14B/8B/3B) and document extraction for OCR 4.1; `mistral-medium-3-5` and Mistral Small 4 / Large 4 are listed without vision detail — [Mistral models overview](https://docs.mistral.ai/getting-started/models/models_overview/)
- Mistral pricing page shows Mistral Large at $0.50 / $1.50 per 1M tokens, a 50% batch discount, OCR priced per 1,000 pages (figure not shown), and up to 90% off cached input — [Mistral pricing](https://mistral.ai/pricing)

**Moondream cloud**
- Moondream 3.1 9B: $0.30 / $1.00 per 1M tokens real-time, $0.15 / $0.50 batch; Moondream 3 Preview $0.30 / $2.50 ($0.15 / $1.25 batch). Free plan includes $5/month usage credits. HIPAA and SOC 2 available for Cloud — [Moondream pricing](https://moondream.ai/pricing)

**Open-model inference hosts**
- A Hugging Face inference listing shows Qwen3-VL-8B-Instruct at $0.08 input / $0.50 output per 1M tokens (serving provider not identified in the snippet) — [Hugging Face inference models](https://huggingface.co/inference/models)
- A third-party comparison dated 19 April 2026 estimated Gemini 2.5 Flash-Lite at ~$0.0003 per 1024x1024 image and Llama 4 Scout on Groq at ~$0.0005 (normalised to a 1,600-token image) — [awesomeagents.ai](https://awesomeagents.ai/pricing/multimodal-vision-api-pricing/)

**Cost per captioned photo (my arithmetic; assumptions A1-A4; 1024x768 image)**
Image tokens used: Claude 37x28 patches = 1,036; Gemini 4 tiles x 258 = 1,032 (legacy tiling formula; `media_resolution` may change this on Gemini 3+); OpenAI 32x24 = 768 patches x 1.2 = 922 (x1.5 = 1,152 for gpt-5-nano).

| Model | Per image | 10,000 photos | 100,000 photos | With batch (100k) |
|---|---|---|---|---|
| gemini-2.5-flash-lite | $0.000178 | $1.78 | $17.82 | $8.91 |
| claude-haiku-5-5 | $0.000194 | $1.94 | $19.36 | $9.68 |
| gpt-5-nano (deprecated) | $0.000125 | $1.25 | $12.51 | $6.26 |
| gpt-5.6-luna | $0.000394 | $3.94 | $39.44 | $19.72 |
| gpt-5.4-nano | $0.000402 | $4.02 | $40.19 | $20.10 |
| gemini-3.1-flash-lite | $0.000521 | $5.21 | $52.05 | $26.03 |
| gemini-3.5-flash-lite | $0.000730 | $7.30 | $72.96 | $36.48 |
| gemini-3.8-flash (2026 price) | $0.001449 | $14.49 | $144.90 | $72.45 |
| gemini-3.8-flash (2027 price) | $0.002898 | $28.98 | $289.80 | unknown |
| claude-haiku-4-5 | $0.001936 | $19.36 | $193.60 | $96.80 |
| gemini-4-hydrogen | $0.002898 | $28.98 | $289.80 | $144.90 |
| claude-sonnet-5-5 | $0.003872 | $38.72 | $387.20 | $193.60 |
| gpt-5.6-terra | $0.003944 | $39.44 | $394.40 | $197.20 |
| claude-opus-5-5 | $0.007744 | $77.44 | $774.40 | $387.20 |
| Moondream 3.1, Mistral, Groq/Together/Fireworks-hosted models | unknown | unknown | unknown | image-token accounting or prices not confirmed |

### Inferences
- At 512x384 the image-token share falls to roughly a quarter (Claude 19x14 = 266 tokens; OpenAI 16x12 x 1.2 = 231; Gemini probably 2-4 tiles), so output tokens then dominate the bill; captions/tags should be kept short and schema-constrained.
- Thinking/reasoning is on by default on several current cheap models (Claude Haiku 5.5, Gemini models whose output price "includes thinking", GPT-5.x). The table is a floor; real cost depends on effort/thinking settings and should be measured on a 100-image sample before a bulk run.
- A shared system prompt + schema is too short to benefit from prompt caching in a one-image-per-request captioning job; the Batch API (50% at Anthropic/Google/OpenAI) is the lever that matters for index-time work.
- "Caption with a cheap VLM, then embed the caption with a text embedder" gives an OpenAI-compatible path with no image embedding endpoint: 100 caption tokens x 100k photos = 10M tokens = $0.20 on text-embedding-3-small. This is a text-only index and loses purely visual similarity.
- For bounding boxes an app should treat Gemini as the documented native option, Claude as usable-but-approximate, and local detectors as the fallback; OpenAI box quality is undocumented in what was fetched.

### Gaps
- Groq, Together, Fireworks and OpenRouter vision model lists and prices: groq.com/pricing returned no model table; the others were not fetched. Only secondary figures exist above.
- Moondream image token counts and its detect/point (bounding box) API details: the pricing page does not describe capabilities.
- Mistral prices for Small/Medium/Ministral vision models and OCR per-1,000-page figure; Mistral image-token accounting.
- Gemini `media_resolution` token counts per level; Gemini and OpenAI rate limits; whether OpenAI GPT-5.x/6 documents native bounding-box output.
- Vertex AI regional endpoints/prices for Gemini; Amazon Nova Lite/Pro vision prices.

## Reranker APIs that accept images

### Takeaway
Only Jina's `jina-reranker-m0` was confirmed as a hosted reranker that takes image documents; Cohere's and Voyage's current rerankers are text-only. The practical alternative is using a cheap vision LLM as a listwise reranker over the top-k thumbnails.

### Cited Findings
- `jina-reranker-m0`: query and documents may each be text or image (text-to-image, image-to-text, mixed); up to 10K input tokens; up to 768 tokens per image (768 x 28x28 patches); listed as available via the Jina API plus AWS SageMaker, Azure, Google Cloud, Hugging Face; licence CC BY-NC 4.0; ViDoRe v1 91.02 NDCG@5, Winoground 43.92; new API users get 10M free tokens; no multimodal successor named — [Jina reranker m0 page](https://jina.ai/models/jina-reranker-m0/)
- Jina's newer rerankers (`jina-reranker-v3`, `v3.5`) are positioned for text; endpoint `https://api.jina.ai/v1/rerank` — [Jina embeddings page](https://jina.ai/embeddings/)
- Cohere rerank models (`rerank-v5.0-pro`, `rerank-v5.0-fast`, `rerank-v4.0-pro/fast`, `rerank-v3.5`) are all listed with modality "Text"; no image rerank model exists — [Cohere models overview](https://docs.cohere.com/docs/models)
- Cohere rerank is billed per search (one query with up to 100 documents) — [Cohere pricing](https://cohere.com/pricing); Rerank 4 at $2.00 (Fast) / $2.50 (Pro) per 1,000 searches is third-party only — [puter.com guide](https://developer.puter.com/tutorials/cohere-api-pricing/)
- Voyage's pricing page lists only text rerankers (`rerank-3` $0.05/1M tokens, `rerank-3-lite` $0.02/1M, plus older 2.5/2 series); no multimodal reranker is listed — [Voyage pricing](https://docs.voyageai.com/docs/pricing)

### Inferences
- VLM-as-reranker cost estimate: 20 candidate thumbnails at 512x384 on `claude-haiku-5-5` = 20 x 266 = 5,320 image tokens + ~200 text in + ~100 out = about $0.0006 per query (thinking excluded); the same on `gemini-2.5-flash-lite` is of the same order. That is roughly 300x a text query embedding, so reranking should be opt-in or reserved for hard queries.
- Text rerankers (Cohere, Voyage, Jina v3.5) remain usable over stored captions/tags rather than pixels.

### Gaps
- `jina-reranker-m0` price per token and whether it is still actively maintained (the main embeddings page no longer mentions it).
- Cohere Rerank 5 prices; whether a Voyage multimodal reranker exists outside the pricing page (none found).

## Privacy: training use, retention, zero-data-retention, and what photo apps do

### Takeaway
Anthropic, OpenAI and Google's paid tier do not train on API inputs by default; Google's free tier does use data to improve products, and Voyage's opt-out wording implies training use unless an admin opts out. Default retention is up to 30 days at OpenAI and "a limited period" at Google, with ZDR by approval/contract; batch and file endpoints are generally excluded from ZDR, which matters because batch is the cheap way to index a library.

### Cited Findings
- Anthropic: retained data is never used for training without express permission; conversation content is not retained by default except on "Covered Models" (Fable/Mythos 5.x), which require 30-day retention; ZDR is by arrangement via sales, per organisation — [Claude API and data retention](https://platform.claude.com/docs/en/manage-claude/api-and-data-retention)
- Anthropic: Batch API is NOT ZDR-eligible (29-day retention); Files API is not ZDR-eligible (files kept until deleted); Messages API, prompt caching and PDF support are ZDR-eligible; flagged content may be kept up to 2 years regardless — [Claude API and data retention](https://platform.claude.com/docs/en/manage-claude/api-and-data-retention)
- Anthropic on Bedrock / Google-managed Vertex: the cloud provider is the data processor and its retention rules apply — [Claude API and data retention](https://platform.claude.com/docs/en/manage-claude/api-and-data-retention)
- OpenAI: API data is not used for training unless the customer opts in; abuse-monitoring logs kept up to 30 days; ZDR requires approval; Embeddings, Chat Completions and Responses are ZDR-eligible (some with limitations); Files and Batches are not — [OpenAI "Your data" guide](https://developers.openai.com/api/docs/guides/your-data)
- Google Gemini API: paid-tier prompts, files and responses are not used to improve products; on the free tier "data used to improve products" is Yes for most models — [Gemini API pricing](https://aistudio.google.com/docs/pricing), [Gemini ZDR docs](https://aistudio.google.com/docs/zdr)
- Google: prompts/responses are logged "for a limited period" for abuse detection (no day count given); for guaranteed ZDR Google points to Vertex AI; File API files persist until deleted; explicit caches persist for their TTL; Gemini 4 implicit-cache prefixes may sit on SSD up to 12 hours without a ZDR exception; grounding with Search/Maps stores data 30 days — [Gemini ZDR docs](https://aistudio.google.com/docs/zdr)
- Voyage: an organisation admin with a payment method can switch "Opted In" to "Opted Out" of Voyage storing and using data for training, which yields "zero-day retention"; opting back in requires emailing legal — [Voyage FAQ](https://docs.voyageai.com/docs/faq)
- Jina: API inputs and outputs are not used to train its embedding or reranker models; no retention period stated — [Jina embeddings page](https://jina.ai/embeddings/)
- Mistral: opting out of model training does not require ZDR (ZDR is a separate arrangement) — [Mistral ZDR docs](https://docs.mistral.ai/admin/monitor-comply/zero-data-retention)
- Fireworks states it has zero data retention by default — [Fireworks data handling](https://docs.fireworks.ai/guides/security_compliance/data_handling.md)
- Amazon Bedrock documents a "none" (zero) retention mode and blocks requests to models that require retention under that mode — [Bedrock data retention](https://docs.aws.amazon.com/de_de/bedrock/latest/userguide/data-retention.md)
- Regions: Anthropic default routing is global, with `inference_geo: "us"` at 1.1x price; Bedrock and Vertex offer regional/multi-region endpoints for Claude at a 10% premium — [Claude pricing](https://platform.claude.com/docs/en/about-claude/pricing)

### Inferences
- In a bring-your-own-key desktop app the end user is the API customer, so the user's own tier decides the policy: a free Gemini key means photos may be used to improve Google products; a paid key does not. The app should say this at key entry.
- Cheap index-time routes (Batch APIs, Files API) are the ones excluded from ZDR at Anthropic and OpenAI, so "cheapest" and "least retained" pull in opposite directions; synchronous calls with small thumbnails are the lower-retention path.
- Decoding and re-encoding a downscaled thumbnail before upload removes EXIF/GPS as a side effect if metadata is not copied; that, plus opt-in per folder and never sending originals, is the minimal privacy posture. This is reasoning, not a sourced survey of developer practice.
- Voyage's default appears to be opt-in to training for accounts that have not toggled the setting; an app recommending Voyage should tell users to opt out first.

### Gaps
- No source was found documenting what photo-app developers typically do (opt-in flows, thumbnail sizes, EXIF stripping); the practices above are inference only.
- Cohere's training-use default and retention period; Jina's retention period; Moondream's data policy; Google paid-tier abuse-log retention in days; Google free-tier regional restrictions (EEA/UK/CH); Voyage retention period for opted-in accounts; OpenAI data-residency regions.

## Hybrid patterns: API at query time vs index time, same-model constraint, caching, offline fallback

### Takeaway
Query and document vectors must come from the same model (or an explicitly shared space), so any API-embedded index is unusable offline unless a local index exists alongside it. The only confirmed exception to strict same-model matching is Cohere's Embed 5 Pro/Fast pair, which share one space.

### Cited Findings
- Google states embeddings from `gemini-embedding-001` and `gemini-embedding-2` cannot be compared and data must be re-embedded on upgrade — [Gemini API embeddings docs](https://aistudio.google.com/docs/embeddings)
- Ollama's embedding docs advise using the same embedding model for both indexing and querying — [Ollama embeddings docs](https://docs.ollama.com/capabilities/embeddings)
- Cohere reports that Embed 5 Pro and Fast share an embedding space, with mixed use scoring 97.3-98.4 against an all-Pro baseline of 100 (vendor-reported, relayed by a third party) — [eesel.ai](https://www.eesel.ai/blog/cohere-embed-5-pricing)
- Voyage keeps the legacy `voyage-multimodal-3` served alongside 3.5 — [Voyage multimodal embeddings docs](https://docs.voyageai.com/docs/multimodal-embeddings)
- Batch endpoints trade latency for price: Voyage 12-hour window at -33%; Anthropic, Google and OpenAI at about -50% — [Voyage pricing](https://docs.voyageai.com/docs/pricing), [Claude pricing](https://platform.claude.com/docs/en/about-claude/pricing), [Gemini API pricing](https://aistudio.google.com/docs/pricing), [OpenAI API pricing](https://developers.openai.com/api/docs/pricing)

### Inferences
- "API only at query time" is impossible for image embeddings: the photo vectors must already exist in the API model's space, so every photo has to be sent once at index time. The only query-time-only cloud uses are (a) LLM query rewriting/expansion feeding a local index and (b) VLM reranking of local top-k results.
- A workable hybrid therefore keeps two layers: a local embedding index (always present, works offline) and an optional cloud layer that is either a second vector column per photo (cloud model's space) or cloud-generated captions/tags stored as text. Offline, search falls back to the local column; cloud vectors stay on disk but cannot be queried without the cloud text encoder.
- Captions, tags and OCR text produced by a cloud VLM are model-independent once stored: they remain searchable offline via local text embeddings or BM25. Cloud captioning at index time is thus more offline-friendly than cloud embedding at index time.
- Cache keys should include content hash + model ID + dimension + preprocessing (resize) version; a model deprecation (e.g. Pixtral's retirement, Vertex multimodalembedding flagged deprecating) forces a full re-embed, so the app should store the model ID per vector and support background re-indexing.
- Text-query embeddings are cheap to cache locally (LRU keyed by normalised query + model); image vectors never need recomputation unless the model changes.
- Vendor snapshot IDs seen on OpenRouter (`embed-5-pro-20261029`, `voyage-multimodal-3.5-20260727`) suggest embedding models are re-snapshotted; whether a new snapshot stays in the same vector space was not verified and should be treated as a re-index risk.

### Gaps
- No vendor statement was found on embedding-space stability across dated snapshots of the same model name.
- No published design write-up of a shipping local-first photo app with an optional cloud tier was retrieved.

## Local OpenAI-compatible servers as a pluggable backend (Ollama, LM Studio, llama.cpp, vLLM)

### Takeaway
Ollama and LM Studio both expose OpenAI-compatible chat endpoints that accept images, so local VLM captioning can share one client code path with cloud providers; their `/v1/embeddings` endpoints are documented for text only. Image embeddings through an OpenAI-style endpoint are confirmed only for vLLM-style pooling servers and a Jina fork of llama.cpp, so the local image embedder is better run in-process.

### Cited Findings
- Ollama provides compatibility with parts of the OpenAI API; its docs show vision input via `/v1/chat/completions` and an OpenAI-format embeddings endpoint described with text input — [Ollama OpenAI compatibility](https://docs.ollama.com/api/openai-compatibility)
- Ollama's native `/api/embed` returns L2-normalised vectors; examples use `embeddinggemma` with text only; images are not mentioned — [Ollama embeddings docs](https://docs.ollama.com/capabilities/embeddings)
- Ollama's newer engine added multimodal (vision) model support, e.g. Gemma 3 and Qwen 2.5 VL — [Ollama blog](https://registry.ollama.ai/blog/multimodal-models)
- LM Studio exposes `/v1/models`, `/v1/responses`, `/v1/chat/completions` ("text and images"), `/v1/embeddings`, `/v1/completions`; image support for `/v1/embeddings` is not stated — [LM Studio OpenAI compatibility docs](https://lmstudio.ai/docs/developer/openai-compat)
- llama.cpp: Jina published multimodal embedding support as a fork of llama.cpp with fixes for jina-embeddings-v4 GGUF — [Jina blog](https://jina.ai/news/multimodal-embeddings-in-llama-cpp-and-gguf)
- vLLM pooling models: the embeddings, `/score` and rerank endpoints accept multimodal fields (`media_io_kwargs`, `mm_processor_kwargs`; online use needs `--trust-request-mm-kwargs`) — [vLLM pooling models docs](https://docs.vllm.ai/en/latest/models/pooling_models.html)
- OpenRouter offers an OpenAI-compatible embeddings API for a vision-language embedding model (`nvidia/llama-nemotron-embed-vl-1b-v2`) — [OpenRouter](https://openrouter.ai/nvidia/llama-nemotron-embed-vl-1b-v2/api)

### Inferences
- A provider abstraction with two interfaces fits what the servers actually support: (1) "chat-with-image" (OpenAI-compatible; covers Ollama, LM Studio, vLLM, OpenAI, Gemini's and most hosts' compatibility layers) for captioning/tagging/reranking, and (2) "embed(image|text)" with vendor-specific adapters, because there is no common wire format for image embeddings (Voyage, Cohere, Gemini and Jina each use a different request shape).
- Because local OpenAI-compatible servers do not reliably embed images, the offline image embedder (SigLIP/CLIP-class via ONNX or similar) should be bundled in-process rather than delegated to Ollama/LM Studio.
- vLLM targets GPU servers (typically Linux); for a Windows desktop app it is realistic only as a user-supplied remote endpoint.

### Gaps
- Whether upstream llama.cpp server (not the Jina fork) now accepts images on its embeddings endpoint was not confirmed.
- Which specific multimodal embedding/rerank models vLLM supports (VLM2Vec, ColQwen, jina-v4, SigLIP) was not on the fetched page.
- No 2026 source confirmed image input on Ollama's or LM Studio's `/v1/embeddings`.
