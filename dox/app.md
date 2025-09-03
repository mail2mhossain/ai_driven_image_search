# AI-Driven Image Search: Engineering a Multi-Modal Retrieval Engine

## Core Concept

Our app uses **two views of every image**:

1. **Visual Embedding** (DINOv2) — captures the _appearance_ of an object or scene.
2. **Text Embedding** (BGE) — captures the _semantic meaning_ of an AI-generated caption.

By indexing **both whole images and individual objects** detected by YOLO, we enable precise, object-level search.

At query time, we:

- Search **visually** in the image embedding space.
- Search **semantically** in the text embedding space.
- Fuse results with **Reciprocal Rank Fusion** (RRF) for optimal ranking.

## Components:

- **YOLO** → Object detection & cropping.
- **DINOv2-giant** → High-quality visual embeddings.
- **Moondream2** → Captioning & open-vocabulary object detection.
- **BGE-large-en-v1.5** → Semantic text embeddings.
- **ChromaDB** → Local vector store for retrieval.


## Image Embedding & Indexing Workflow:
### High‑Level Overview

- **Purpose:** Index every image in two ways—(1) as a whole image and (2) as per‑object crops—so you can support both broad (scene‑level) and fine‑grained (object‑level) search.
- **Flow:**  
    Guard → Load metadata → Embed whole image → Detect objects → (Fan‑out to per‑object embedding, if any) → Finalize and catalog.
- **Outputs:** Two families of indexed items in your vector store (ChromaDB)
    - `file_hash::full` for the **whole image**.
    - `file_hash::obj::<i>` for each **detected object**.


### Whole‑Image Embedding (User‑Facing, Scene‑Level)

- **What happens:**
    - Load the original file (`state["file_path"]`) into RGB.
    - Generate a **caption** (`get_caption`) to create text context for cross‑modal retrieval.
    - Compute **image embedding** (`get_image_embedding`) and **text embedding** (`get_text_embedding(caption)`).
- **Storage in ChromaDB:**
    - **`item_id`**: `"{file_hash}::full"`.
    - **`metadata`**: Copies all `img_meta` and sets:
        - `class_name="whole_image"`, `bbox_abs=None`, `bbox_rel=None`, `yolo_conf=None`.
- **Why it matters:**
    - Enables search by **overall scene** and supports text queries that describe the image as a whole (thanks to the caption).

###  Object Detection (Finding Searchable Parts)

- **What happens:**
    - Run `extract_bounding_boxes(image_bytes)`.
    - Returns: object crops, absolute & relative boxes, class labels, confidences, and image size `(W,H)`.
- **Branching logic:**
    - If **no detections**, go straight to **`FINALIZE_IMAGE`**.
    - If **detections exist**, update state with vectors/lists so the next step can fan‑out.
- **Why it matters:**
    - Powers **fine‑grained** retrieval: “find images with a red mug,” “blue car door,” etc., not just scene‑level matches.

###  Fan‑Out & Parallelism (Conditional Loop Over Objects)

- **`continue_embedding`**:
    - Iterates over detections and constructs a **`Send(OBJECT_EMBEDDING, payload)`** per object.
    - Returns a `Command(sends=[...])` so LangGraph can process **each object in parallel** (or as concurrently as the runtime allows).
- **PlantUML loop equivalence:**
    - Your repeat loop (`repeat … while (continue_embedding?)`) maps to **one `OBJECT_EMBEDDING` per detection** until all are processed.

### Per‑Object Embedding (Fine‑Grained Index Entries)

- **What happens for each object:**
    - Convert BGR crop → RGB → PIL image.
    - Generate **caption** (if `moondream.caption_image` exists).
    - Compute **image embedding** and **text embedding**.
- **IDs & metadata:**
    - **`item_id`**: `"{file_hash}::obj::{i}"` (stable, dedupe‑friendly).
    - Save metadata mirroring `img_meta` with object fields:
        - `bbox_abs`, `bbox_rel`, `class_name`, `yolo_conf`, `width`, `height`.
- **Persist:**
    - `chroma.add_item(...)` with both embeddings + metadata.
- **Why it matters:**
    - Enables **object‑level** search and robust text‑to‑image matches (“yellow umbrella,” “stop sign at night”) via the caption + text embedding.


### Finalization & Cataloging (System of Record)

- **`finalize_image`:**
    - Inserts a record into **`ImageCatalog`** as the authoritative index row for the file:
        - `file_hash`, `phash_hex`, `model_version` (pipeline), `file_path`, `width`, `height`, `status="indexed"`.
- **Outcome:**
    - Confirms the image has been fully processed (whole + objects if any).
    - Downstream services can rely on **ImageCatalog** for ingestion status and auditing.


## Search by Image
### Image Loading (`load_image`)

- Loads an image from a file path, bytes, or a PIL `Image`.
- Ensures the image is in **RGB** format for consistency across later steps.
- Produces a single `Image` object used by detection, captioning, and embedding.

### Object Detection & Selection (`detect_top_m(M)`)

- Runs YOLO to **find objects** in the image.
- Sorts detections by **confidence (highest first)**.
- Keeps the **top M** objects (e.g., 3) to stay fast and focused.
- If **no objects** are found, the pipeline continues with the **whole image only**.

### Visual Embeddings (`make_visual_embeddings`)

- Always creates a **whole-image embedding** (visual vector).
- If objects were selected, also creates **one embedding per object crop**.
- Uses a vision model (e.g., DINOv2) to convert pixels into vectors suitable for similarity search.

### Caption & Text Embedding

- **`get_caption()`**: Generates a natural-language **caption** for the whole image (e.g., with Moondream2).
- **`short_query_from_caption(caption)`**: Converts the caption into a **concise, search-friendly query** (e.g., “photo of a red car”).
- **`get_text_embedding(query)`**: Turns that query into a **text vector** (e.g., with BGE) for text-based retrieval.

### Chroma Searches

- **`search_visual_lists(q_vis_full, q_vis_objs)`**:
    - Performs **visual searches** in Chroma for the whole-image vector and each object-crop vector.
    - Returns multiple ranked lists (DataFrames), one per vector.
- **`search_text_list(q_txt)`**:
    - Performs a **text search** in Chroma using the query’s text embedding.
    - Returns a single ranked list (DataFrame).

### Visual Rank Consolidation (`best_rank_per_item`)

- Combines all visual result lists (whole + objects).
- For each item, keeps the **best (lowest) rank** across all visual lists.
- Produces a **map of item_id → best visual rank** to summarize visual evidence.

### Rank Fusion (`rrf_fuse`)

- Applies **Reciprocal Rank Fusion (RRF)** to blend **visual** and **text** rankings.
- Formula adds **1 / (k + rank)** from each list; higher totals mean better overall relevance.
- Output is a dictionary of **`item_id → fused_score`** capturing multimodal agreement.

### Finalization (`finalize_results`)

- Merges **fused scores** with metadata (e.g., `file_hash`, `class_name`, bounding boxes).
- **De-duplicates per file** so each image appears once; **prefers `whole_image`** entries when ties exist.
- **Sorts by fused score (desc)** and returns the **Top-K** most relevant results as a clean table.

### Data Flow Summary

- **Inputs**: User image → detections & crops → visual and text embeddings.
- **Retrieval**: Multiple **visual lists** (whole + objects) and **one text list** from Chroma.
- **Scoring**: Best visual ranks + text ranks → **RRF fused scores**.
- **Post-processing**: Merge metadata → **deduplicate by file** (favor whole image) → **Top-K sorted results**.


## Search by Text
### Prepare Queries

- **Input:** `user_text`.
- **Normalize:** Create `q_norm = normalize_text(user_text)` by lowercasing, trimming, and collapsing spaces.
- **Rewrite generation:** `generate_rewrites(q_norm)` produces up to two variants:
    - **Clarified**: ≤ 20 words, concise version.
    - **Keywords**: “bag of terms” aligned with captions.
- **Constraints:** Keep original constraints; **do not introduce new entities or numbers**.
- **Query set:** `QUERY_SET = build_query_set(q_norm, rewrites)` with order:
    - `original → clarified? → keywords?` (include only non-empty rewrites).

### Retrieve per Query

- **Loop per query (`q_i`) in `QUERY_SET`:**
    - **Embedding:** `emb_i = get_text_embedding(q_i)`.
    - **Vector search:** `raw_i = Chroma.text.query(emb_i, N = n_per_list = 100, include metadatas + distances)`.
    - **Tabular hits:** Convert to `cap_hits[i]` with columns:
        - `item_id, file_hash, class_name, file_path, score, rank, source_query`.
- **Outcome:** A list of per-query ranked hit tables (`cap_hits`).

### Fuse & Collapse

- **Condition:** Execute only if **any** `cap_hits` exist; otherwise return `[]`.
- **Fusion (RRF):** `fused = rrf_fuse(cap_hits, k = 60)` to combine lists:
    - Produces: `item_id, file_hash, file_path, fused_score, fused_rank`.
    - Higher **fused_score** means stronger consensus across queries.
- **Collapse to unique images:** `candidates = collapse_to_unique_images(fused)`:
    - **Group by** `file_hash` (fallback: `file_path` if needed).
    - **Preference:** Keep `class_name == "whole_image"` when duplicates exist.
- **Empty candidates:** If none, return `[]`.

### Detection 

- **Lists to build:** `localized_list = []`, `semantic_only_list = []`.
- **Loop per candidate (`c`):**
    - **Detection call:** `boxes = detect_object(c.file_path, q_norm)` → list of `(bbox, confidence)`.
    - **Branch:**
        - **Boxes found:**
            - Pick `top_box = max_conf(boxes)`.
            - Append to `localized_list` with:
                - `image_path, file_hash, fused_rank/fused_score, bbox = top_box.bbox, detect_conf = top_box.conf`.
        - **No boxes:** Append to `semantic_only_list` with:
            - `image_path, file_hash, fused_rank/fused_score`.
- **Return:** `(localized_list, semantic_only_list)` for ranking.

### Rank & Materialize

- **Separate ordering:**
    - **LOCALIZED:** Sort by `(fused_rank ASC, detect_conf DESC)`—best fused rank first, then strongest detection.
    - **SEMANTIC_ONLY:** Sort by `(fused_rank ASC)`.
- **Merge:** `combined = LOCALIZED ++ SEMANTIC_ONLY` (localized first).
- **De-duplicate:** One row per `image_path`; keep the best (highest-quality bbox/score).
- **Top cut:** `final_rows = head(combined, Top-K = 20)`.
- **Display guidance:**
    - **Localized:** Draw bounding box overlay.
    - **Not localized:** Mark as `"not_localized"`.
    - **Explainability:** Show “why it matched” (signals, ranks, scores).

### Control Flow & Edge Cases

- **No retrieval hits (`cap_hits` empty):** Return `[]`.
- **No candidates after fusion/collapse:** Return `[]`.
- **Processing loops:**
    - Query loop over `QUERY_SET` for retrieval.
    - Candidate loop for detection and result categorization.


### Parameters (Tunables)

- **Per-query retrieval size:** `n_per_list = 100`.
- **RRF smoothing constant:** `k = 60`.
- **Final cut size:** `Top-K = 20`.

### Rules & Preferences

- **Always keep** the original normalized query `q_norm`.
- **At most 2 rewrites**; **do not** add new numbers or entities.
- **Image collapsing:** Group by `file_hash` (fallback `file_path`) and **prefer full-image** entries over object crops.

### Detection Contract

- **Function:** `detect_object(image_path, q_norm)`.
- **Returns:** List of `(bbox, confidence)` per image.
    - **When boxes exist:** Image becomes **LOCALIZED**; best box chosen by **confidence**.
    - **When none:** Image becomes **SEMANTIC_ONLY**.
- **Output of stage:** `(localized_list, semantic_only_list)` passed to ranking.



## End-to-End Workflow

```plantuml
@startuml
title AI-Driven Image Search: End-to-End Workflow (with User Experience Enhancements)



' =====================
' INDEXING PIPELINE
' =====================
partition "Image Embedding & Indexing" {
  :Guard & Load Metadata;
  :Embed Whole Image (DINOv2 + Caption + BGE);
  :Store Whole Image → ChromaDB (file_hash::full);

  if (YOLO detections?) then (yes)
    :Fan-out crops (per object);
    fork
      :Embed Object (DINOv2 + Caption + BGE);
      :Store Crop → ChromaDB (file_hash::obj::i);
    fork again
      :Repeat until all objects processed;
    endfork
  else (no)
    :Skip to Finalize;
  endif

  :Finalize → Update ImageCatalog;
  note right
    Outputs two families in DB:
    - Whole image entries
    - Object-level entries
  end note
}


' =====================
' SEARCH BY IMAGE
' =====================
partition "Search by Image" {
  :Load Query Image (RGB);
  :User Toggle → [Objects Only / Whole Scene];

  if (Objects Only?) then (yes)
    :YOLO detect_top_m (objects only);
    :Embed crops (DINOv2);
  else (no)
    :Embed Whole + Objects (DINOv2);
  endif

  :Caption & Text Embedding (Moondream2 + BGE);
  :Search ChromaDB (Visual + Text);
  :Consolidate visual ranks;
  :Fuse visual + text → RRF;
  :Merge metadata & deduplicate;
  :Return Top-K results;

  note right
    User control via toggle:
    - Objects Only
    - Whole Scene
  end note
}


' =====================
' SEARCH BY TEXT
' =====================
partition "Search by Text" {
  :Normalize user_text;
  :Generate rewrites (clarified, keywords);
  :Surface rewrites back to user;
  note right
    e.g. "Did you mean:
     - photo of a red car?
     - red car photo"
  end note

  :Build QUERY_SET;

  while (queries left?) is (yes)
    :Get text embedding (BGE);
    :Chroma text search (Top-N);
  endwhile

  :Fuse per-query lists → RRF;
  :Collapse by file_hash (prefer whole);

  if (Candidates?) then (yes)
    :Detect objects in candidates (YOLO);
    if (Boxes found?) then (yes)
      :Mark as LOCALIZED;
    else (no)
      :Mark as SEMANTIC_ONLY;
    endif
  else (no)
    stop
  endif

  :Rank (LOCALIZED > SEMANTIC_ONLY);
  :Finalize Top-K with explainability;
  note right
    System shows rewrites to user:
    - Boosts transparency
    - Builds trust
  end note
}

@enduml
```