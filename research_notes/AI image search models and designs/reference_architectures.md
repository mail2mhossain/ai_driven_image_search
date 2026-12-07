# Reference architectures for image / photo search (state as of December 2026)

Scope note: findings come from web research run on 2026-12-07. Most source pages were read through an automated fetch-and-summarise tool, so figures should be spot-checked against the linked page before being quoted in a final report. Anything confirmed only for an earlier date is flagged "(dated)". Items marked "search-snippet only" were seen in search results but the page itself was not opened.

Design under critique (for reference): whole image + YOLO object crops; DINOv2 visual embedding + BGE text embedding of a VLM caption per item; several ranked lists fused with RRF (k=60); open-vocabulary detector localises text-search hits.

---

## 1. How do open-source photo apps implement semantic search (models, vector stores, throughput, model swapping)?

### Takeaway
Every open-source photo app that offers free-text search (Immich, Ente, LibrePhotos, and small Tauri/CLI projects) uses a single joint image-text embedding (CLIP / SigLIP / MobileCLIP family) on the whole image, run through ONNX Runtime, with one vector per photo; none of them indexes per-object crops, and none uses DINO-style embeddings or caption-text embeddings as the primary retrieval path. Captions (PhotoPrism, LibrePhotos) are a secondary, text-searchable metadata field; OCR, faces and EXIF filters are separate signals combined as filters rather than fused rank lists.

### Cited Findings

**Immich**
- Postgres is the search database for both metadata search and "contextual CLIP search"; contextual search is "powered by the VectorChord extension" — [Immich docs: Searching](https://docs.immich.app/features/searching)
- The docs publish a model table with memory, per-item execution time and recall. Entries marked Pareto-optimal for English include `ViT-SO400M-16-SigLIP2-384__webli` (3854 MiB, 56.57 ms, 85.99% recall), `ViT-L-16-SigLIP2-512__webli` (3358 MiB, 92.59 ms, 85.75%), `ViT-SO400M-14-SigLIP2__webli` (3622 MiB, 27.63 ms, 85.53%), `ViT-B-16-SigLIP2__webli` (3038 MiB, 5.81 ms, 84.86%), `ViT-B-32__laion2b-s34b-b79k` (1001 MiB, 2.29 ms, 77.62%) — [Immich docs: Searching](https://docs.immich.app/features/searching)
- Benchmark method for that table: CPU only (7800X3D, no acceleration, f32), mean of 100 passes after one warm-up; recall is the average of recall@1/@5/@10 on Crossmodal-3600 (plus other datasets for some languages) — [Immich docs: Searching](https://docs.immich.app/features/searching)
- The docs state that the smaller models are "not too different in quality and many times faster" than the largest — [Immich docs: Searching](https://docs.immich.app/features/searching)
- Multilingual options: `nllb` models expect the query in the user's configured language; `xlm` and `siglip2` models accept any language — [Immich docs: Searching](https://docs.immich.app/features/searching)
- Model swapping: paste the new model name in Administration > Machine Learning > Smart Search, then re-run the Smart Search job on "All" assets (full re-embedding). The docs warn that old incompatible data may remain and advise reverting and repeating if errors appear — [Immich docs: Searching](https://docs.immich.app/features/searching)
- Search filters offered alongside the embedding query: people (recognised faces), location (city/state/country from reverse geocoding), camera make/model/lens, date range, media type, favourites/archive, star rating, tags, description, file name/extension, full path; OCR ("text in images") is a searchable type — [Immich docs: Searching](https://docs.immich.app/features/searching)
- Vector store history: v1.133.0 (May 2025, dated) migrated from pgvecto.rs to VectorChord; the release notes said pgvecto.rs support would be dropped later — [Immich v1.133.0 discussion](https://github.com/immich-app/immich/discussions/18429). The migration guide describes VectorChord as the successor with better performance, lower memory use and higher-quality smart-search and face results — [Immich migrate-to-VectorChord guide (preview build)](https://docs.pr-30460.preview.immich.app/administration/migrate-to-vectorchord)
- OCR search arrived in v2.2.0 (October 2025), integrated into the existing machine-learning flow; existing libraries need a manually triggered OCR job (search-snippet only) — [Linuxiac on Immich 2.2](https://linuxiac.com/immich-2-2-released-with-ocr-search-faster-web-layouts/)
- v3.3.0 (7 October 2026): opt-in `MACHINE_LEARNING_MODEL_REVISION=v2` enables optimised models that are "numerically equivalent" to the old ones, so no re-run of jobs is needed; ML is faster with lower memory on all backends; PP-OCRv6 family added (tiny / small / medium, positioned above PP-OCRv5 mobile/server); TensorRT RTX backend for NVIDIA 30xx and newer; RKNPU supports every model including OCR — [Immich v3.3.0 release](https://immich.app/blog/v3.3.0-release)
- v3.4.0 (10 November 2026) added an OCR text filter and a workflow trigger that fires when OCR finishes (search-snippet only) — [Immich v3.4.0 release](https://immich.app/blog/v3.4.0-release)
- Face pipeline: the server sends the preview image to the ML service; a detection model returns boxes and scores; each face is cropped and embedded by a recognition model; embeddings, boxes and scores are stored and indexed in the database. Clustering is DBSCAN-derived but incremental: a face joins the person of its most similar match within a maximum distance, or founds a new person if it has enough neighbours (default minimum 3 including itself); leftover faces are retried in a nightly job. Advised ranges: detection score not below 0.5, recognition distance 0.3-0.7 — [Immich docs: Facial recognition](https://docs.immich.app/features/facial-recognition)
- Duplicate detection "relies on machine learning and is enabled by default"; visually similar assets are grouped, keepers are pre-selected by larger file size and more EXIF, and metadata (albums, rating, tags, description, location when consistent) is merged into the kept asset — [Immich docs: Duplicates utility](https://docs.immich.app/features/duplicates-utility)
- Users have asked for the smart-search bar to respond to both metadata and visual context, because typing a country name matches visual similarity instead of location metadata (dated, search-snippet only) — [Immich discussion #8682](https://github.com/immich-app/immich/discussions/8682)

**Ente Photos**
- Magic Search uses Apple's MobileCLIP (v1), with separate image and text encoders and cosine similarity against a threshold; face detection is YOLO5Face (small) with NMS; face embeddings are MobileFaceNet; models are ONNX and run on ONNX Runtime — [Ente ML page](https://ente.com/ml/)
- Face clustering is a custom "linear incremental clustering" run chronologically on-device; users can merge/split clusters — [Ente ML page](https://ente.com/ml/)
- Indexes (image and face embeddings) are kept locally and also losslessly compressed, encrypted with the file key and stored on Ente's server, so new devices skip re-indexing and desktops can index on behalf of phones — [Ente ML page](https://ente.com/ml/)
- Similar-image detection (October 2025, dated): USearch (HNSW) via Rust bindings, bridged to Dart with Flutter Rust Bridge; 512-float image embeddings; results split into Close / Similar / Related by cosine-distance thresholds; a 50,000-photo library went from about 30 minutes (roughly 2.5 billion naive comparisons) to under 30 seconds. First Rust code in the mobile app, intended as single source of truth for web and desktop — [Ente: Finding similar images with Rust and a Vector DB](https://ente.com/blog/vector-db/)
- September 2026: ML runs on GPU for the first time (CoreML on Apple, WebGPU elsewhere, CPU fallback for unsupported operators); everything around the models (decode, resize, tensor prep, post-processing, vector DB) is Rust; all models together take about 40 ms per photo on a recent iPhone (stated as 10x faster); ONNX graphs were edited for GPU compatibility (CLIP's 54 expanded GELU expressions fused into Gelu ops, PReLU rewritten, face-detector batch pinned to 1); each PR checks the Rust pipeline against ground truth from the original Python models, and each model load runs a verification inference with CPU fallback if GPU output is wrong — [Ente: ML is now faster](https://ente.com/blog/ml-on-gpu/)
- Ente's first on-device CLIP (2023, dated) was built on a GGML implementation after considering PyTorch Mobile, TFLite and ONNX (search-snippet only) — [Ente: Image search on the Edge](https://ente.com/blog/image-search-with-clip-ggml/)

**PhotoPrism**
- Built-in models are ONNX: a 224 px model for labels and NSFW; YuNet face detection plus SFace face vectors at 720 px (libraries created before SFace use FaceNet on TensorFlow until migrated) — [PhotoPrism docs: Using AI models](https://docs.photoprism.app/user-guide/ai/)
- Captions and labels can be generated by a vision LLM through Ollama (self-hosted) or the OpenAI API, at 720 px. Example config uses `gemma4:latest` for captions and `qwen3.5:4b` for labels. Stated timings: Ollama labels about 1-4 s on an RTX 4060, 10 s to over a minute without GPU; OpenAI about 3 s per image — [PhotoPrism docs: Using AI models](https://docs.photoprism.app/user-guide/ai/)
- The docs recommend one model for both captions and labels so Ollama does not swap models between requests; Ollama reasoning ("Think") is off by default; label output can be normalised to single-word or phrase (since the 19 September 2026 release) — [PhotoPrism docs: Using AI models](https://docs.photoprism.app/user-guide/ai/); [PhotoPrism docs: Ollama models](https://docs.photoprism.app/user-guide/ai/ollama-models/)
- The AI documentation page describes no embedding-based / vector semantic search over photos; the only embeddings mentioned are face vectors — [PhotoPrism docs: Using AI models](https://docs.photoprism.app/user-guide/ai/)

**LibrePhotos**
- One model, OpenCLIP ViT-B/32 trained by LAION on DataComp-XL, serves semantic search, tags and similar photos; embeddings are "searched exactly (inner product, numpy)" with no vector database — [LibrePhotos docs: intro](https://docs.librephotos.com/docs/intro)
- Captioning uses LFM2.5-VL (450M, ONNX), which also takes recognised people and place into account; faces use InsightFace (SCRFD + ArcFace) with hdbscan clustering and an MLP classifier ported to numpy; everything runs on ONNX Runtime, "no PyTorch or llama.cpp in the image" — [LibrePhotos docs: intro](https://docs.librephotos.com/docs/intro)
- Reverse geocoding defaults to an offline ExifTool Geolocation / GeoNames database, with Nominatim, Mapbox, MapTiler, OpenCage and TomTom as alternatives — [LibrePhotos docs: intro](https://docs.librephotos.com/docs/intro)
- A third-party listing instead describes SigLIP 2 (ONNX) with a per-user FAISS index (search-snippet only) — [openapps.pro listing](https://openapps.pro/apps/librephotos); contradicted by [LibrePhotos docs](https://docs.librephotos.com/docs/intro)

**Nextcloud Recognize / Memories**
- Recognize classifies with a pre-trained EfficientNet v2 (ImageNet); a newer external backend uses ConvNeXt V2 Large (384, ImageNet-22k); face results appear under "People" in Memories; about 4 GB RAM recommended (search-snippet only; some figures from the Nextcloud 29 docs, dated) — [Nextcloud admin manual: Recognize](https://docs.nextcloud.com/server/stable/admin_manual/ai/app_recognize.html); [nextcloud/recognize](https://github.com/nextcloud/recognize)
- Sources conflict on the face model: a forum post cites dlib's FaceRecognizerNet, the README cites face-api.js (search-snippet only) — [Nextcloud forum explanation](https://help.nextcloud.com/t/ai-and-photos-2-0-in-depth-explanation-of-nextcloud-recognize-and-how-it-works/146767); [nextcloud/recognize](https://github.com/nextcloud/recognize)

**digiKam**
- 8.5.0 moved face matching from OpenFace to SFace; 8.6.0 (15 March 2025, dated) removed SSD, YOLO and OpenFace so that YuNet does detection and SFace does feature extraction, and replaced the custom KNN face classifier (search-snippet only) — [digiKam 8.6.0 release announcement](https://digikam.org/news/2025-03-15-8.6.0_release_announcement)

**Home-Gallery, Photoview**
- Home-Gallery extracts a similarity vector with a pretrained MobileNet and compares it against other images; similarity, object detection and face features are computed through the project's API server (public api.home-gallery.org by default) (search-snippet only) — [Home-Gallery FAQ](https://docs.home-gallery.org/faq); [Home-Gallery README](https://raw.githubusercontent.com/xemle/home-gallery/master/README.md)
- Photoview offers optional face recognition where the user names detected groups; no semantic text search was found in its docs (search-snippet only) — [Photoview docs: Face recognition](https://photoview.github.io/en/docs/usage-people)

### Inferences
- The convergent open-source pattern is: one whole-image joint embedding per photo + ANN or even exact search + separate structured filters. At personal-library scale, LibrePhotos shows exact numpy inner-product search is considered sufficient; a vector DB is an optimisation, not a requirement.
- None of these projects stores multiple vectors per photo (crops, patches) for content search. The only per-region vectors in production are face crops, and those live in a separate index with a separate model and clustering logic.
- Model swapping is handled bluntly everywhere: change the model, re-embed the whole library. Immich's v2 "numerically equivalent" revision and Ente's per-PR ground-truth checks show that projects treat embedding compatibility as the thing to protect, because mixed-model indexes are unusable.
- Ente's sync of encrypted embeddings shows a design where indexing cost is paid once per library, not once per device.
- Captions in PhotoPrism and LibrePhotos are produced at 1 s or more per image on a GPU, two to three orders of magnitude slower than Immich's listed CLIP timings (2-90 ms on CPU). This is the main throughput cost of a caption-first index.

### Gaps
- Immich's default smart-search model name, default face model, and the duplicate-detection distance threshold were not present on the pages read; the docs only say the default is "fast". Commonly repeated values (ViT-B-32__openai, buffalo_l) were not verified in this run.
- Whether pgvecto.rs support was fully removed in Immich v3 is asserted only by a third-party article; not confirmed from release notes.
- Whether Ente has moved beyond MobileCLIP v1 (for example to MobileCLIP2) by December 2026 is not stated on the pages read.
- No evidence found that Nextcloud Memories itself offers CLIP-style semantic photo search; current Memories release notes were not checked.
- How PhotoPrism's search consumes captions/labels (full-text only vs anything semantic) was not on the page read.
- digiKam auto-tagging model details and its fuzzy/similarity (Haar signature) search were not confirmed from current docs.
- No indexing-throughput figures in photos per second were found for any project, only per-item latencies.

---

## 2. What is publicly known about commercial systems (Apple, Google, Samsung, Microsoft, Adobe)?

### Takeaway
Vendors publish very little: Apple has documented an on-device contrastive image-language backbone and a privacy-preserving server lookup for landmarks; Google has described Ask Photos as a Gemini agent that picks a retrieval tool, runs vector retrieval over an extended metadata search, and has a multimodal answer model read the results. Google's 2025 update routing simple queries back to classic search is the clearest public signal about the latency cost of LLM-in-the-loop search.

### Cited Findings

**Apple Photos**
- Apple's on-device scene analysis work describes a shared image backbone trained with a contrastive objective to embed images alongside text descriptions, on a few hundred million image-text pairs, using a MobileNetV3 variant tuned for Apple chips; a design requirement was that all compute stays on device (search-snippet only) — [Apple ML Research: on-device scene analysis](https://machinelearning.apple.com/research/on-device-scene-analysis)
- Photos' people recognition runs privately on device (search-snippet only) — [Apple ML Research: Recognizing People in Photos](https://machinelearning.apple.com/research/recognizing-people-photos)
- Enhanced Visual Search: an on-device model decides whether a photo likely contains a landmark, computes an embedding, and sends it encrypted to Apple servers for matching using homomorphic encryption and private nearest-neighbour search (search-snippet only) — [Apple Support: Enhanced Visual Search](https://support.apple.com/en-gb/122033); [Apple ML Research: homomorphic encryption](https://machinelearning.apple.com/research/homomorphic-encryption)
- Natural-language search in Photos shipped with Apple Intelligence in iOS 18.1 (2024, dated), covers moments inside videos, and indexing happens on device (press coverage, search-snippet only) — [9to5Mac](https://9to5mac.com/2024/09/25/photos-search-in-ios-181-actually-works-thanks-to-apple-intelligence/); [MacRumors how-to](https://www.macrumors.com/how-to/ios-use-natural-language-search-photos/)

**Google Photos**
- Ask Photos (announced May 2024, dated): the query is "passed to an agent model that uses Gemini to determine the best retrieval augmented generation (RAG) tool for the task"; the agent formulates a search using "an updated vector-based retrieval system" that extends existing metadata search; an answer model then uses "Gemini's long context window and multimodal capabilities" to examine returned photos and videos (visual content, text, dates, locations) and writes a grounded response; user corrections are remembered and can be managed — [9to5Google: how Ask Photos works](https://9to5google.com/2024/05/25/google-photos-ask-photos-works/); [Google blog: Ask Photos](https://blog.google/products/photos/ask-photos-google-io-2024/)
- 26 June 2025 (dated): after feedback that simple searches should return more photos faster, Google brought classic search into Ask Photos. Simple queries such as "beach" or "dogs" use the classic approach and return immediately; Gemini models keep working in the background for complex queries — [Google blog: Ask Photos update](https://blog.google/products/photos/updates-ask-photos-search/)
- Google states it does not train generative AI products outside Google Photos on this personal data (search-snippet only) — [Google blog: Ask Photos](https://blog.google/products/photos/ask-photos-google-io-2024/)

**Microsoft Windows (Copilot+ PCs)**
- Copilot+ PCs perform semantic indexing alongside traditional indexing; semantic index data is stored locally and not sent to Microsoft; image types covered are .jpg/.jpeg, .png, .gif, .bmp, .ico; it is on by default and configurable under Settings > Privacy & Security > Searching Windows (search-snippet only) — [Microsoft Support: Indexing in Windows FAQ](https://support.microsoft.com/windows/indexing-in-windows-faq-da061c83-af6b-095c-0f7a-4dfecda4d15a)
- Launch coverage (January 2025, dated): works only on locally stored files in user-controlled indexed locations; first on Snapdragon X hardware; a "pasta" query can surface lasagna images (search-snippet only) — [The Register](https://www.theregister.com/2025/01/20/microsoft_unveils_windows_search_improvements/)

**Adobe Lightroom**
- Natural-language ("semantic") search exists in Lightroom on the web and, per release notes, in desktop Lightroom from the April 2026 update (version 9.3); queries such as "a man wearing a yellow jacket"; first use indexes the catalogue; works without manual keywords (search-snippet only) — [Adobe Help: semantic search](https://helpx.adobe.com/ie/lightroom/web/create-albums-and-organize-photos/add-and-organize-photos/semantic-search.html); [Adobe Help: What's new in Lightroom desktop](https://helpx.adobe.com/lightroom-cc/using/whats-new.html)

### Inferences
- Inference, not vendor statement: Apple's published joint image-language backbone is the kind of model that would support text search, but no Apple source read here says Photos' natural-language search uses that specific backbone.
- Inference: Google's two-tier routing (classic index for short keyword queries, LLM agent only for complex ones) implies the LLM path was too slow or too low-recall to be the default for every query. A small system can copy the routing idea cheaply.
- All vendors that describe on-device indexing do it as a background job (Windows recommends being plugged in; Lightroom and iOS warn about initial indexing time), which matches the open-source pattern of queue-based ML jobs.

### Gaps
- Samsung Gallery: no usable source was returned; nothing can be reported.
- No vendor publishes embedding model names, dimensions, index structure, fusion or reranking for photo search. Microsoft's wording about "embeddings" appears only in secondary write-ups, not in the Microsoft text seen.
- Whether Lightroom's index is computed on device or in Adobe's cloud is not stated in the snippets seen.
- Ask Photos changes after June 2025 were not researched.

---

## 3. Which CLI / library / desktop projects exist and what stacks do they use?

### Takeaway
Small local tools all follow the same recipe: CLIP-family model through ONNX Runtime (or OpenCLIP in Python), one vector per image, vectors cached in SQLite or a SQLite-like store, cosine ranking. Several Rust/Tauri desktop apps exist and confirm that a Rust + ONNX Runtime + SQLite(-vec) stack is practical.

### Cited Findings
- rclip: Python CLI, offline, text search and image-to-image search, powered by an OpenCLIP ViT-B/32 model; a 2023 paper describes it caching image vectors in SQLite 3 and targeting machines without GPUs (search-snippet only; SQLite claim is dated) — [rclip on PyPI](https://pypi.org/project/rclip)
- clip-retrieval: computes CLIP embeddings then builds FAISS indexes with autofaiss (separate image and text indexes); described as scaling to hundreds of millions of samples in a few hours (search-snippet only) — [clip-retrieval on PyPI](https://pypi.org/project/clip-retrieval/2.1.0); [autofaiss on PyPI](https://pypi.python.org/pypi/autofaiss)
- picvec: Go CLI; CLIP or SigLIP2 via ONNX Runtime; embeddings in a local libsql database; cosine distance ranking (search-snippet only) — [arcnem-ai/picvec](https://github.com/arcnem-ai/picvec)
- Lap: Tauri + Rust desktop photo manager, Vue frontend, SQLite data layer, CLIP image-text search via ONNX Runtime (search-snippet only) — [julyx10/lap README](https://raw.githubusercontent.com/julyx10/lap/main/README.md)
- PhotoLense: Tauri v2, ONNX Runtime, embeddings stored in sqlite-vec; embeddings come from a classifier backbone (ConvNeXt V2 or MobileNetV3), not CLIP (search-snippet only) — [srad/PhotoLense](https://gh.hhj520.top/srad/PhotoLense)
- Cura: Tauri Rust backend + Next.js frontend, CLIP natural-language search, embeddings kept in SQLite (search-snippet only) — [khuepm/Cura](https://github.com/khuepm/Cura)
- Mnemosyne (semantic-image-search): Python, LanceDB vector store, images described by Ollama or Gemini instead of local CLIP, i.e. a caption-first design (search-snippet only) — [SamIsTheFBI/semantic-image-search](https://github.com/SamIsTheFBI/semantic-image-search)
- Rust crates: `open_clip_inference` runs OpenCLIP ONNX models through `ort` and lists MobileCLIP2-S4 among tested models; `omni_search` is a related crate (search-snippet only) — [open_clip_inference on docs.rs](https://docs.rs/crate/open_clip_inference/0.4.0); [omni_search on docs.rs](https://docs.rs/crate/omni_search/0.2.3)

### Inferences
- Caption-first tools (Mnemosyne) exist but are the minority; among the projects found, the joint-embedding recipe dominates.
- For a Windows desktop build, the Tauri projects plus Ente's Rust pipeline are the closest stack references.

### Gaps
- None of these repositories was opened directly; stack details come from search snippets and README summaries and should be verified, including activity and star counts.
- No project was found that combines a Rust backend with LanceDB.

---

## 4. Design choice evidence: joint embedding vs caption-then-text vs hybrid; object crops and alternatives; where DINO helps

### Takeaway
The evidence does not show a settled winner between joint embeddings and caption-text retrieval: one lifelog study reports captions + text embedding clearly beating CLIP/SigLIP, another study reports cross-modal models remain superior to caption-based unimodal retrieval, and caption quality (hallucination) is the recurring risk. DINO-style embeddings lead on instance / near-identical retrieval but carry no text alignment, so they suit search-by-image and deduplication, not text search. Per-object crop indexing appears in research on small-object retrieval but not in any shipping photo app found.

### Cited Findings

**Caption-text vs joint embedding**
- Lifelog retrieval study (NTCIR-14 Lifelog-3, about 63,000 images, 10 topics, average P@10): CLIP ViT-B/32 0.57, CLIP ViT-L/14 0.54, best image-embedding baselines (SigLIP, DFN5B-CLIP) 0.58; best single caption pipeline (LLaVA-NeXT captions + BGE-M3) 0.71; best overall (two caption types averaged, GTE-Large) 0.73 — [Visual Lifelog Retrieval through Captioning-Enhanced Interpretation, arXiv 2510.04010](https://arxiv.org/html/2510.04010v1)
- Same study: averaging scores across caption types helped with GTE-Large but was mixed with BGE-M3 (one combination fell to 0.47); weak captioners scored as low as 0.29; reported failure modes were hallucinated details, error propagation from group captions, and errors caused by the text embedder rather than the caption — [arXiv 2510.04010](https://arxiv.org/html/2510.04010v1)
- A 2024 study of LLM/VLM query expansion and reformulation compared unimodal retrieval over generated captions with cross-modal retrieval and found the cross-modal models remain superior (search-snippet only) — [Leveraging Query Expansion and Reformulation for Image Retrieval, UvA](https://dare.uva.nl/id/2448332b-c26a-4fc8-ab26-ba409177aebe)
- mRAG design-space study: adding generated captions to image queries (EVA-CLIP retriever) improved Recall@1 by about 1% over image-only (search-snippet only) — [mRAG, arXiv 2505.24073](https://arxiv.org/pdf/2505.24073)
- An EMNLP 2025 paper argues for a fully text-to-text paradigm using VLLM-generated structured image descriptions (search-snippet only) — [arXiv 2509.19203](https://arxiv.org/pdf/2509.19203)

**DINO-style vs CLIP-style for instance retrieval**
- Near-identical instance benchmark (Doppeldwarf-306), top-1: DINOv3 B/16 94.4, DINOv2 B/14 93.1, SigLIP 2 B/16 91.2, CLIP B/16 87.7, CLIP B/32 82.9 (search-snippet only; single new benchmark) — [Doppeldwarf-306, arXiv 2611.27490](https://arxiv.org/pdf/2611.27490)
- The DINOv2 paper reports large mAP gains on Oxford/Paris landmark retrieval over prior self-supervised and weakly supervised models (about 41 and 34 points on Oxford-Hard, search-snippet only) — [DINOv2, arXiv 2304.07193](https://arxiv.org/pdf/2304.07193)
- ILIAS (1,000 object instances, 100 million YFCC100M distractors): domain-specific fine-tuned models generalise poorly; a linear adaptation layer helps, most for vision-language models; local descriptors in re-ranking remain important under background clutter; text-to-image retrieval with vision-language foundation models performs "surprisingly close" to image-to-image — [ILIAS, arXiv 2502.11748](https://arxiv.org/abs/2502.11748)
- "DINOv2 Meets Text" (dino.txt) aligns a text encoder to DINOv2 for image- and pixel-level vision-language tasks (search-snippet only) — [arXiv 2412.16334](https://arxiv.org/pdf/2412.16334)

**Object crops, regions, multi-vector**
- SORCE defines small-object retrieval in complex scenes (SORCE-1K benchmark) and uses a multimodal LLM with regional prompts to produce several embeddings per image (search-snippet only) — [SORCE, arXiv 2505.24441](https://arxiv.org/html/2505.24441v1)
- MaO ("Find your Needle", NeurIPS 2025) targets small-object retrieval in cluttered scenes while keeping a single representation per image (search-snippet only) — [arXiv 2503.07038](https://arxiv.org/html/2503.07038v1)
- DCLIP uses YOLO-proposed region crops encoded by CLIP as a teacher, then distils into a student that needs no boxes at inference (search-snippet only) — [DCLIP, arXiv 2505.21549](https://arxiv.org/pdf/2505.21549v1)
- Region-Aware CLS Token Augmentation uses a compact multi-vector representation with localised region tokens, evaluated on INSTRE (small targets) (search-snippet only) — [arXiv 2610.10991](https://arxiv.org/pdf/2610.10991)
- A practitioner guide describes scoring each crop and assigning a photo its best crop's score (max-over-regions) as the practical fix for missed small objects (search-snippet only; vendor content) — [Mixpeek guide](https://mixpeek.com/guides/why-does-image-search-miss-small-objects.md)
- Patch-wise retrieval techniques for instance-level matching are an active 2025 line (search-snippet only) — [Patch-wise Retrieval, arXiv 2512.12610](https://arxiv.org/pdf/2512.12610)
- A paper titled "Beyond Resolution: Object-to-Image Ratio Mismatch in Instance Retrieval" uses DINOv3-L, DINOv2-L/G, CLIP-L and SigLIP-2-L as baselines (title and baseline list only) — [arXiv 2610.11489](https://arxiv.org/pdf/2610.11489)
- ColPali is designed for document-page images: about 1,024 patch embeddings per page at 128 dimensions, scored with ColBERT-style MaxSim; ViDoRe is a document-retrieval benchmark — [ColPali, arXiv 2407.01449](https://arxiv.org/pdf/2407.01449)

### Inferences
- The existing design uses DINOv2 as its only visual embedding. DINOv2 has no text tower, so text search rests entirely on caption quality and BGE. Every shipping product found instead puts a joint image-text embedding (SigLIP 2 / CLIP / MobileCLIP) at the centre, which answers text queries directly from pixels and also gives usable image-to-image similarity. Adding a SigLIP-2-class embedding as a third signal, or replacing the caption path's dominance with it, is the most evidence-backed change.
- The lifelog result suggests captions can add value for descriptive, activity-style queries, so "caption text + joint embedding" as a hybrid is defensible; the evidence found does not include a clean ablation of caption text added on top of SigLIP-class embeddings on a general photo set.
- DINO is well placed for search-by-image where the user wants the same object or near-duplicate; for "semantically similar" image queries a CLIP-style embedding may match user intent better. Keeping both for image queries is consistent with the benchmark split above.
- Crop indexing multiplies index size and caption cost by the number of detections per photo, and a closed-vocabulary YOLO only proposes its trained classes. Research alternatives are class-agnostic regions, patch-token multi-vector scoring, or distilling region awareness into one vector (DCLIP, MaO). No product found pays the crop cost for general search.
- ColPali-style late interaction is validated for documents; its transfer to natural photos is not established by the sources found.

### Gaps
- No direct published ablation was found for "generated-caption text embedding + SigLIP image embedding, fused" versus SigLIP alone on Flickr30k/COCO or a personal-photo set.
- No Oxford/Paris (ROxford/RParis) table comparing DINOv3, DINOv2, SigLIP 2 and CLIP was retrieved; exact mAP numbers are missing.
- No source was found using SAM region proposals for retrieval indexing in a photo-search setting.
- ILIAS per-model numbers were not retrieved (abstract only).

---

## 5. Fusion and reranking: RRF vs score fusion vs learned fusion; reranking; query expansion; composed retrieval

### Takeaway
The strongest published analysis (Bruch et al.) finds a tuned convex combination of normalised scores beats RRF on every dataset tested, is tunable with a handful of labelled queries, and generalises better; RRF's k=60 comes from a 2009 pilot study and RRF is more parameter-sensitive than commonly assumed. Reranking the top-k with a multimodal LLM or a dedicated multimodal reranker is the 2025-2026 mainstream way to add precision.

### Cited Findings
- RRF origin: score = sum over lists of 1/(k + rank); k=60 was fixed during a pilot investigation and not altered afterwards; it was near-optimal in the pilot but the choice was described as not critical (search-snippet only) — [Cormack, Clarke, Büttcher, SIGIR 2009](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf)
- Bruch, Gai, Ingber (ACM TOIS 2023; BM25 + all-MiniLM-L6-v2): "NDCG swings wildly as a function of RRF parameters"; the best per-list k differs by dataset (MS MARCO prefers larger k for the lexical list, HotpotQA the opposite); RRF tuned in-domain generalises poorly (HotpotQA NDCG@1000: tuned RRF(10,4) 0.621 vs default RRF(60,60) 0.675) — [An Analysis of Fusion Functions for Hybrid Retrieval, arXiv 2210.11934](https://ar5iv.labs.arxiv.org/html/2210.11934)
- Same paper: RRF ignores score distributions, "the distance between raw scores plays no role in determining their hybrid score" — [arXiv 2210.11934](https://ar5iv.labs.arxiv.org/html/2210.11934)
- Same paper, convex combination with theoretical min-max normalisation (TM2C2, alpha=0.8) vs RRF (k=60), NDCG@1000: MS MARCO 0.454 vs 0.425; NQ 0.542 vs 0.514; Quora 0.901 vs 0.877; HotpotQA 0.699 vs 0.675; FEVER 0.744 vs 0.721; FiQA 0.496 vs 0.464. Recall gaps are smaller (MS MARCO 0.974 vs 0.969) — [arXiv 2210.11934](https://ar5iv.labs.arxiv.org/html/2210.11934)
- Same paper: the normalisation choice matters little for convex combination (min-max and z-score are rank-equivalent with adjusted alpha); alpha converges with under 5% of training queries regardless of domain shift; alpha between 0.6 and 0.8 was consistently good in their setting — [arXiv 2210.11934](https://ar5iv.labs.arxiv.org/html/2210.11934)
- Qwen3-VL-Embedding and Qwen3-VL-Reranker (January 2026): embedding model reports 77.8 on MMEB-V2; the reranker is a separate model scoring query-candidate pairs by the probability of a "yes" token (search-snippet only) — [arXiv 2601.04720](https://arxiv.org/pdf/2601.04720)
- TTE-v2 (Meta / UCF, 2026): reranks an embedder's top candidates and reports 75.7% on MMEB-V2 for the 7B variant; having an MLLM rank the whole candidate pool is noted as much more expensive (search-snippet only) — [arXiv 2602.23369](https://arxiv.org/html/2602.23369v1)
- Rank-Nexus: a 2B listwise reranker for mixed image-text candidates, evaluated on INQUIRE and MMDocIR among others (search-snippet only) — [arXiv 2601.20623](https://arxiv.org/html/2601.20623v1)
- In the lifelog study, GPT-4o reranking raised P@10 to 0.66 for one configuration and was noted as costly — [arXiv 2510.04010](https://arxiv.org/html/2510.04010v1)
- Query expansion: TIGeR reports that expansion with strong LLMs can help retrieval while weak LLMs may introduce false explanations and hurt; PlugIR refines the query through LLM-user dialogue on top of black-box retrievers; Zhu et al. 2024 use an LLM to denoise captioner-generated expansions (search-snippet only) — [TIGeR, arXiv 2406.05814](https://arxiv.org/pdf/2406.05814); [PlugIR, arXiv 2406.03411](https://arxiv.org/pdf/2406.03411); [arXiv 2404.18746](https://arxiv.org/html/2404.18746v1)
- Composed image retrieval (image + text modifier): a 2025 survey covers over 120 papers and groups zero-shot methods into textual-inversion, pseudo-triplet and training-free; CIRR has many false negatives and single ground truths, CIRCO was built with multiple annotated ground truths (search-snippet only) — [A Comprehensive Survey on Composed Image Retrieval, arXiv 2502.18495](https://arxiv.org/html/2502.18495v2); [iSEARLE, arXiv 2405.02951](https://arxiv.org/pdf/2405.02951)

### Inferences
- The Bruch et al. experiments fuse two lists (lexical + dense text). The design under critique fuses several lists whose scores are all cosine similarities from known models, which is the favourable case for score fusion: normalisation is simple and weights are interpretable. With a gold set of even a few dozen queries, per-signal weights can be tuned; RRF gives no way to say that one signal is far more trustworthy than another.
- Specific RRF failure modes relevant here (inference from the formula and the paper's observations): a weak list contributes as much as a strong one; a large score gap between rank 1 and rank 2 is flattened; with k=60 and short lists, the contribution difference between ranks is tiny, so the item appearing in the most lists wins. Crops make this worse: whole-image and crop lists drawn from the same photo are correlated, so a photo with many detected objects gets more "votes".
- A two-stage design (cheap fused retrieval to top-k of 20-50, then a multimodal reranker) is the published route to precision; it would also subsume part of the open-vocabulary localisation step if the reranker or VLM is asked to confirm and ground the match.

### Gaps
- Vendor defaults (Elasticsearch `rank_constant`, OpenSearch, Weaviate `relativeScoreFusion`, Qdrant, Vespa, LanceDB) were not verified in this run; practitioner blogs from those vendors were not read.
- No fusion study specific to multimodal image retrieval (several visual + text lists) was found; the evidence is from text hybrid retrieval.
- No learned-fusion (learning-to-rank over signals) evidence for photo search was retrieved.
- No latency figures for multimodal rerankers on consumer GPUs were found.

---

## 6. Complementary signals beyond embeddings

### Takeaway
Shipping products treat OCR text, faces/people, EXIF date, camera and reverse-geocoded place as first-class structured signals applied as filters or separate search types, and use the image embedding for both semantic search and duplicate grouping. Parsing a natural-language query into structured filters is done by Google's agent; no open-source app found does it natively.

### Cited Findings
- Immich exposes filters for people, city/state/country, camera, date range, media type, rating, tags, description, file name and path next to the embedding query, and an OCR "text in images" search type — [Immich docs: Searching](https://docs.immich.app/features/searching)
- Immich OCR uses the PaddleOCR family (PP-OCRv5, PP-OCRv6 added October 2026, multilingual) — [Immich v3.3.0 release](https://immich.app/blog/v3.3.0-release)
- Face pipelines are detection, crop, embedding, then incremental density clustering (Immich); YOLO5Face + MobileFaceNet with chronological incremental clustering (Ente); SCRFD + ArcFace with hdbscan (LibrePhotos); YuNet + SFace (PhotoPrism, digiKam) — [Immich docs: Facial recognition](https://docs.immich.app/features/facial-recognition); [Ente ML page](https://ente.com/ml/); [LibrePhotos docs](https://docs.librephotos.com/docs/intro); [PhotoPrism docs](https://docs.photoprism.app/user-guide/ai/); [digiKam 8.6.0](https://digikam.org/news/2025-03-15-8.6.0_release_announcement)
- Reverse geocoding is offline by default in LibrePhotos (ExifTool Geolocation + GeoNames) — [LibrePhotos docs](https://docs.librephotos.com/docs/intro)
- Near-duplicate grouping reuses the search embedding: Ente groups by cosine distance tiers over an HNSW index and prefers higher-resolution copies when pre-selecting deletions; Immich groups visually similar assets and prefers larger files with more EXIF — [Ente vector DB post](https://ente.com/blog/vector-db/); [Immich docs: Duplicates utility](https://docs.immich.app/features/duplicates-utility)
- LibrePhotos' captioner is given recognised people and place as context, so captions carry names and locations — [LibrePhotos docs](https://docs.librephotos.com/docs/intro)
- Google's Ask Photos answer model considers visual content, text in images and metadata such as dates and locations; the agent chooses a retrieval tool via function calling — [9to5Google](https://9to5google.com/2024/05/25/google-photos-ask-photos-works/)
- An Immich MCP server exposes the semantic search and the metadata search as separate tools that an agent must choose between (search-snippet only) — [immich-mcp tool listing](https://glama.ai/mcp/servers/whitehara/immich-mcp/tools/immich.search.smart)

### Inferences
- The design under critique lists no OCR, face, EXIF or geocoding signal. For a query such as "beach photos from 2023 in Cox's Bazar", products resolve "2023" and "Cox's Bazar" as metadata filters and only "beach" through the embedding; an embedding-only system has to hope the caption mentions the place.
- A lightweight query parser (rules or a small LLM producing date range, place, person and a residual visual query) reproduces the Ask Photos tool-selection idea at low cost, and is a gap in open-source apps.

### Gaps
- No documentation of burst/stack grouping algorithms (time-window + similarity) was retrieved.
- No open-source implementation of natural-language-to-filter parsing inside a photo app was found; absence in Immich is based on docs and one old discussion, not a full changelog review.

---

## 7. Evaluation practice

### Takeaway
Text-to-image retrieval is reported as recall@k on caption datasets (Immich itself uses averaged recall@1/5/10 on Crossmodal-3600); instance retrieval is reported as mAP on landmark and instance sets (Oxford/Paris, ILIAS, INSTRE); broad embedding quality is tracked on MMEB-V2; ViDoRe covers documents only. Small personal-library studies use a few dozen hand-labelled topics with P@10.

### Cited Findings
- Immich ranks its model catalogue by the mean of recall@1, @5 and @10 on Crossmodal-3600, with extra datasets for some languages — [Immich docs: Searching](https://docs.immich.app/features/searching)
- MMEB-V2 spans 78 tasks across image, video and visual-document modalities; 2026 self-reported leaderboard scores include 80.6 (WeMM-Embedding 9B), 80.2 (DME-Large, closed), 79.2 (WeMM 4B), 77.8 (Qwen3-VL-Embedding, January 2026), 76.9 (Seed-1.6-Embedding); EmbeddingGemma 2 claims the best results under 1B parameters (search-snippet only; self-reported) — [WeMM-Embedding, arXiv 2608.24053](https://arxiv.org/pdf/2608.24053); [Qwen3-VL-Embedding, arXiv 2601.04720](https://arxiv.org/pdf/2601.04720); [EmbeddingGemma 2, arXiv 2610.37364](https://arxiv.org/pdf/2610.37364); [MMEB-V2 / VLM2Vec-V2, arXiv 2507.04590](https://www.arxiv.org/pdf/2507.04590)
- Instance-level retrieval is measured by mAP on Oxford/Paris (DINOv2 paper) and at scale on ILIAS (1,000 instances, 100M distractors); INSTRE is used for small targets — [DINOv2, arXiv 2304.07193](https://arxiv.org/pdf/2304.07193); [ILIAS, arXiv 2502.11748](https://arxiv.org/abs/2502.11748); [arXiv 2610.10991](https://arxiv.org/pdf/2610.10991)
- With one correct item per query, average precision equals reciprocal rank, so MRR equals mAP (Doppeldwarf-306) (search-snippet only) — [arXiv 2611.27490](https://arxiv.org/pdf/2611.27490)
- Composed retrieval is evaluated on FashionIQ, CIRR and CIRCO — [iSEARLE, arXiv 2405.02951](https://arxiv.org/pdf/2405.02951)
- ViDoRe evaluates document-page retrieval, not natural photos — [ColPali, arXiv 2407.01449](https://arxiv.org/pdf/2407.01449)
- Small-scale practice: the lifelog study evaluates on 10 topics with average P@10 as primary metric plus cluster recall and F1; correcting label errors raised the best P@10 from 0.73 to 0.78, showing that gold-set noise moves results by several points — [arXiv 2510.04010](https://arxiv.org/html/2510.04010v1)
- Ente validates its pipeline by comparing Rust outputs with ground truth from the original Python models on every pull request (implementation parity, not relevance) — [Ente: ML is now faster](https://ente.com/blog/ml-on-gpu/)
- Bruch et al. show a fusion weight can be tuned reliably with a small sample of labelled queries — [arXiv 2210.11934](https://ar5iv.labs.arxiv.org/html/2210.11934)

### Inferences
- A workable gold set for a small project: 30-100 queries over the user's own library across query types (object, scene, activity, text-in-image, person, place/date, small object, near-duplicate), with all relevant images labelled for the top results of every candidate pipeline (pooling), reported as recall@10 / P@10 / MRR per query type. Per-type reporting matters because captions, crops and DINO each help different types.
- Two separate checks are needed: relevance (gold set) and embedding parity after any model or runtime change (Ente's approach).

### Gaps
- Current SigLIP 2 / best-model zero-shot recall@1 on Flickr30k and COCO was not retrieved.
- GLDv2 and Revisited Oxford/Paris protocol details were not retrieved.
- No write-up was found of how Immich, Ente or other small projects build relevance gold sets beyond public benchmarks.

---

## 8. Agentic / LLM-in-the-loop search designs (2025-2026) and cost/latency trade-offs

### Takeaway
The public reference design is Ask Photos: LLM plans and picks a retrieval tool, vector + metadata retrieval runs, a multimodal model reads the candidates and answers. Its 2025 revision (classic search first, LLM in the background) is the main public evidence that the full loop is too slow for simple queries. Research supports top-k VLM reranking for accuracy but gives little hard cost/latency data for image search.

### Cited Findings
- Ask Photos pipeline: agent model selects a RAG tool via function calling; vector retrieval extends metadata search; a long-context multimodal answer model inspects returned photos/videos; corrections are stored as memory — [9to5Google](https://9to5google.com/2024/05/25/google-photos-ask-photos-works/)
- June 2025: simple queries are answered by classic search immediately while Gemini continues in the background for complex ones — [Google blog](https://blog.google/products/photos/updates-ask-photos-search/)
- Per-image VLM cost in a self-hosted setting: PhotoPrism reports about 1-4 s per image for labels on an RTX 4060 with Ollama, 10 s to over a minute on CPU, about 3 s via OpenAI; one 720 px image cost 208 prompt tokens on one model and 1,182 on another; a hosted model's latency varied more than sixfold between runs — [PhotoPrism docs](https://docs.photoprism.app/user-guide/ai/)
- MLLM reranking of an embedder's top candidates sets MMEB-V2 records, while ranking the entire pool with an MLLM is much more expensive (search-snippet only) — [TTE-v2, arXiv 2602.23369](https://arxiv.org/html/2602.23369v1)
- A study of agentic multimodal search found text search was the main bottleneck in wall-clock time and API cost, with caching cutting that cost by up to 40% (search-snippet only) — [arXiv 2609.08025](https://arxiv.org/pdf/2609.08025)
- VOILA (cost-aware multimodal QA) reports 50-60% cost reduction at 90-95% of full-resolution accuracy by choosing input fidelity before retrieval; this is VQA, not image retrieval (search-snippet only) — [VOILA, arXiv 2602.03007](https://arxiv.org/html/2602.03007v1)
- GPT-4o reranking in the lifelog study improved P@10 and was flagged as costly — [arXiv 2510.04010](https://arxiv.org/html/2510.04010v1)

### Inferences
- From PhotoPrism's timings, verifying 20 candidates with a local VLM at 1-4 s each implies roughly 20-80 s per query if done sequentially on a mid-range GPU, unless batched or run on thumbnails; this is why products show embedding results first and refine asynchronously.
- In the design under critique, the open-vocabulary detector applied after text search is already a per-result verification step; a VLM verifier could replace or complement it, but the Ask Photos lesson is to keep it off the critical path for simple queries.

### Gaps
- No 2025-2026 paper was found that benchmarks an end-to-end "LLM plans, retrieve, VLM verifies" photo-search loop for cost and latency.
- No public latency numbers exist for Ask Photos.
- Practitioner blog posts (Qdrant, Weaviate, Vespa, LanceDB, Jina) on multimodal search design were not read in this run.
