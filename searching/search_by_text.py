from typing import Any, Dict, List, Optional, Tuple, Callable
import re
import pandas as pd
from PIL import Image
from vector_manager.chromadb_manager import ChromaDBManager  
from embedding_n_indexing.embedding_generator import get_text_embedding   
from searching.query_generator import generate_multi_query  
from embedding_n_indexing.moondream_adapter import detect_object

_CHROMA = ChromaDBManager(base_name="embeddings", distance_metric="cosine", rrf_k=60)



# -----------------------------
# Step-by-step helper functions
# -----------------------------

def normalize_text(text: str) -> str:
    """Lowercase, strip, and collapse multiple spaces to one."""
    t = text.lower().strip()
    t = re.sub(r"\s+", " ", t)
    return t


def generate_rewrites(q_norm: str) -> Dict[str, Optional[str]]:
    """
    Use your multi-query generator and pick up to two helpful rewrites:
      - 'clarified': ≤ 20 words (short, focused)
      - 'keywords' : keyword-bag style if possible
    Rules: keep constraints; don't add new numbers/entities (best effort filter).
    """
    suggestions = generate_multi_query(q_norm) or []
    # Remove exact duplicate of original and empty lines
    suggestions = [s.strip() for s in suggestions if s and s.strip() and s.strip().lower() != q_norm]

    clarified = None
    keywords = None

    # Helper checks
    def within_20_words(s: str) -> bool:
        return len(s.split()) <= 20

    def no_new_numbers(orig: str, new: str) -> bool:
        # crude numeric guard: don't introduce numbers that weren't in original
        nums_orig = set(re.findall(r"\d+", orig))
        nums_new = set(re.findall(r"\d+", new))
        return nums_new.issubset(nums_orig)

    # Pick a short "clarified"
    for s in suggestions:
        if within_20_words(s) and no_new_numbers(q_norm, s):
            clarified = s
            break

    # For "keywords", try to transform a candidate into a keyword-bag style
    # If none available, we can fallback to a cleaned version of q_norm.
    for s in suggestions:
        if s == clarified:
            continue
        if no_new_numbers(q_norm, s):
            # crude keyword-ization: drop small words, keep nouns-ish tokens
            kw = " ".join([w for w in re.findall(r"[a-z0-9]+", s.lower()) if len(w) > 2])
            if kw and kw != clarified:
                keywords = kw
                break

    # fallback keyword bag from q_norm if we have nothing
    if keywords is None:
        keywords = " ".join([w for w in re.findall(r"[a-z0-9]+", q_norm) if len(w) > 2])

    return {"clarified": clarified, "keywords": keywords}


def build_query_set(q_norm: str, rewrites: Dict[str, Optional[str]]) -> List[str]:
    """
    Combine original query + non-empty rewrites, keeping order: original → clarified → keywords.
    """
    out = [q_norm]
    if rewrites.get("clarified"):
        out.append(rewrites["clarified"])
    if rewrites.get("keywords"):
        out.append(rewrites["keywords"])
    # ensure uniqueness while preserving order
    seen = set()
    uniq = []
    for q in out:
        if q not in seen:
            uniq.append(q)
            seen.add(q)
    return uniq


def embed_and_search(queries: List[str], n_per_list: int) -> List[pd.DataFrame]:
    """
    For each query:
      - Embed with BGE (text encoder)
      - Query Chroma TEXT collection directly so we can keep file_path
    Returns a list of DataFrames (one per query) with columns:
        item_id, file_hash, class_name, file_path, score, rank
    """
    results: List[pd.DataFrame] = []

    for q in queries:
        emb = get_text_embedding(q)

        # Call the manager's low-level query to preserve metadatas incl. file_path
        # raw = _CHROMA._query(
        #     collection=_CHROMA.get_text_collection(),
        #     query_embedding=emb,
        #     n_results=n_per_list,
        #     where=None,
        # )
        
        # ids = raw.get("ids", [[]])[0] if raw.get("ids") else []
        # metas = raw.get("metadatas", [[]])[0] if raw.get("metadatas") else []
        # dists = raw.get("distances", [[]])[0] if raw.get("distances") else []

        # # Turn into DataFrame with a similarity score (cosine)
        # rows = []
        # for _id, meta, dist in zip(ids, metas, dists):
        #     # score in [0..1], higher is better
        #     score = _CHROMA._score_from_distance(dist)
        #     rows.append({
        #         "item_id": _id,
        #         "file_hash": meta.get("file_hash"),
        #         "class_name": meta.get("class_name"),
        #         "file_path": meta.get("file_path"),
        #         "score": float(score),
        #         "source_query": q,
        #     })

        # df = pd.DataFrame(rows)
       
        df = _CHROMA.search_similar_text(
            query_embedding=emb,
        )

        print(df)
        if not df.empty:
            # rank within this list by score desc (1,2,3,...)
            df = df.sort_values("score", ascending=False).reset_index(drop=True)
            df["fused_rank"] = (df.index + 1).astype(int)
            results.append(df)

    return results


def rrf_fuse(cap_hit_lists: List[pd.DataFrame], k: int) -> pd.DataFrame:
    """
    Apply Reciprocal Rank Fusion across the per-query lists.
    RRF(item) = sum_i 1 / (k + rank_i)
    Return fused DataFrame with columns:
      item_id, file_hash, class_name, file_path, fused_score, fused_rank
    """
    if not cap_hit_lists:
        return pd.DataFrame(columns=["item_id", "file_hash", "class_name", "file_path", "score", "fused_rank"])

    # Concatenate with query label
    frames = []
    for i, df in enumerate(cap_hit_lists):
        if df is None or df.empty:
            continue
        tmp = df[["item_id", "file_hash", "class_name", "file_path", "score", "fused_rank"]].copy()
        tmp["which_list"] = i
        frames.append(tmp)

    if not frames:
        return pd.DataFrame(columns=["item_id", "file_hash", "class_name", "file_path", "score", "fused_rank"])

    all_hits = pd.concat(frames, ignore_index=True)

    # Compute per-row RRF component and sum per item_id
    all_hits["_rrf_component"] = 1.0 / (k + all_hits["fused_rank"].astype(float))

    fused = (all_hits
             .groupby("item_id", as_index=False)
             .agg({
                 "file_hash": "first",
                 "class_name": "first",
                 "file_path": "first",
                 "_rrf_component": "sum",
             })
             .rename(columns={"_rrf_component": "fused_score"}))

    # Sort by fused_score desc and add fused_rank asc (1 is best)
    fused = fused.sort_values("fused_score", ascending=False).reset_index(drop=True)
    fused["fused_rank"] = (fused.index + 1).astype(int)
    return fused


def collapse_to_unique_images(fused: pd.DataFrame) -> List[Dict[str, Any]]:
    """
    Collapse to one candidate per image:
      - Group by file_hash if present, else image_path
      - Prefer class_name == 'whole_image', else keep highest fused_score
    Returns a list of candidates (dicts).
    """
    if fused is None or fused.empty:
        return []

    fused = fused.copy()

    # Key to group by (prefer file_hash; fallback to file_path)
    group_key = "file_hash" if "file_hash" in fused.columns and fused["file_hash"].notna().any() else "file_path"
    fused["__pref"] = (fused["class_name"] != "whole_image").astype(int)  # 0 for whole_image, 1 otherwise

    # Sort so the preferred row is first within each group
    fused = fused.sort_values(
        by=[group_key, "__pref", "fused_score"],
        ascending=[True, True, False]
    )

    # Keep one row per image
    dedup = fused.drop_duplicates(subset=[group_key], keep="first").drop(columns="__pref")

    # Emit candidates
    candidates: List[Dict[str, Any]] = []
    for _, row in dedup.iterrows():
        candidates.append({
            "item_id": row.get("item_id"),
            "file_hash": row.get("file_hash"),
            "file_path": row.get("file_path"),
            "class_name": row.get("class_name"),
            "fused_score": float(row.get("fused_score")),
            "fused_rank": int(row.get("fused_rank")),
            "is_full_image": (row.get("class_name") == "whole_image"),
        })
    return candidates


from typing import Any, Dict, List, Tuple
from PIL import Image

def detect_on_candidates(
    candidates: List[Dict[str, Any]],
    q_norm: str,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    For each candidate image:
      - Run detect_object(image_path, q_norm)
        → returns list of dicts with normalized coords:
           [{'x_min': float, 'y_min': float, 'x_max': float, 'y_max': float}, ...]
      - If boxes found -> LOCALIZED; else -> SEMANTIC_ONLY

    Returns: (localized_list, semantic_only_list)
    """
    localized: List[Dict[str, Any]] = []
    semantic_only: List[Dict[str, Any]] = []

    def _clamp01(x: float) -> float:
        return max(0.0, min(1.0, float(x)))

    def _to_abs_bbox(b: Dict[str, float], w: int, h: int) -> Tuple[int, int, int, int]:
        # Clamp, convert to absolute pixels, and ensure x2>=x1, y2>=y1
        x1 = int(round(_clamp01(b.get("x_min", 0.0)) * w))
        y1 = int(round(_clamp01(b.get("y_min", 0.0)) * h))
        x2 = int(round(_clamp01(b.get("x_max", 1.0)) * w))
        y2 = int(round(_clamp01(b.get("y_max", 1.0)) * h))
        # Fix potential inversions from bad inputs
        if x2 < x1: x1, x2 = x2, x1
        if y2 < y1: y1, y2 = y2, y1
        # Keep inside image
        x1 = max(0, min(x1, w - 1))
        y1 = max(0, min(y1, h - 1))
        x2 = max(0, min(x2, w - 1))
        y2 = max(0, min(y2, h - 1))
        return (x1, y1, x2, y2)

    for c in candidates:
        img_path = c.get("file_path")

        # Load once to know width/height (needed to convert normalized → absolute)
        im = Image.open(img_path).convert("RGB")
        w, h = im.size

        # Run detector (returns list of dicts with normalized coords)
        try:
            boxes = detect_object(im, q_norm) or []
        except Exception:
            boxes = []

        if boxes and w and h:
            # Compute relative area as a proxy for confidence (since none provided)
            def _rel_area(b: Dict[str, float]) -> float:
                x1 = _clamp01(b.get("x_min", 0.0))
                y1 = _clamp01(b.get("y_min", 0.0))
                x2 = _clamp01(b.get("x_max", 1.0))
                y2 = _clamp01(b.get("y_max", 1.0))
                return max(0.0, x2 - x1) * max(0.0, y2 - y1)

            # Pick the largest box (you can change this to first box if you prefer)
            top_box = max(boxes, key=_rel_area)
            bbox_abs = _to_abs_bbox(top_box, w, h)
            conf_proxy = _rel_area(top_box)  # used later for sorting desc

            localized.append({
                "image_path": img_path,
                "file_hash": c.get("file_hash"),
                "fused_rank": c.get("fused_rank"),
                "fused_score": c.get("fused_score"),
                "bbox": bbox_abs,                             # (x1, y1, x2, y2) in pixels
                "bbox_rel": (
                    float(_clamp01(top_box.get("x_min", 0.0))),
                    float(_clamp01(top_box.get("y_min", 0.0))),
                    float(_clamp01(top_box.get("x_max", 1.0))),
                    float(_clamp01(top_box.get("y_max", 1.0))),
                ),                                           # optional: keep normalized too
                "detect_conf": float(conf_proxy),            # area proxy (0..1)
            })
        else:
            semantic_only.append({
                "image_path": img_path,
                "file_hash": c.get("file_hash"),
                "fused_rank": c.get("fused_rank"),
                "fused_score": c.get("fused_score"),
            })

    print(f"Localized: {localized}\n")
    print(f"Semantic only: {semantic_only}\n")
    return localized, semantic_only



def rank_and_materialize(
    localized: List[Dict[str, Any]],
    semantic_only: List[Dict[str, Any]],
    top_k: int
) -> List[Dict[str, Any]]:
    """
    - Sort LOCALIZED by (fused_rank asc, detect_conf desc)
    - Sort SEMANTIC_ONLY by (fused_rank asc)
    - Concatenate: LOCALIZED first
    - De-duplicate per image_path (keep best-scoring bbox/score)
    - Take Top-K
    - Build rows with 'why_matched' info (queries fused via RRF)
    """
    df_loc = pd.DataFrame(localized) if localized else pd.DataFrame(columns=["image_path","file_hash","fused_rank","fused_score","bbox","detect_conf"])
    df_sem = pd.DataFrame(semantic_only) if semantic_only else pd.DataFrame(columns=["image_path","file_hash","fused_rank","fused_score"])

    if not df_loc.empty:
        df_loc = df_loc.sort_values(by=["fused_rank", "detect_conf"], ascending=[True, False])
        df_loc["kind"] = "localized"
    if not df_sem.empty:
        df_sem = df_sem.sort_values(by=["fused_rank"], ascending=[True])
        df_sem["kind"] = "not_localized"

    combined = pd.concat([df_loc, df_sem], ignore_index=True)

    # print(f"Combined: {combined}")

    if combined.empty:
        return []

    # Deduplicate per image_path (keep the first row, which is already best ordered)
    combined = combined.drop_duplicates(subset=["image_path"], keep="first")

    # Take Top-K
    combined = combined.head(top_k).reset_index(drop=True)

    # print(f"Combined after deduplication and Top-K: {combined}")

    # Build final rows with "why it matched"
    final_rows: List[Dict[str, Any]] = []
    for _, r in combined.iterrows():
        final_rows.append({
            "image_path": r.get("image_path"),
            "file_hash": r.get("file_hash"),
            "kind": r.get("kind"),  # "localized" or "not_localized"
            "fused_rank": int(r.get("fused_rank")),
            "fused_score": float(r.get("fused_score")),
            "bbox": tuple(r.get("bbox")) if pd.notna(r.get("bbox")) else None,
            "why_matched": {
                "signals": ["text→embedding similarity", "RRF fused across multi-queries"],
                "notes": "Higher fused_score means consensus across queries; localized uses detector box.",
            }
        })

    return final_rows


# -----------------------------
# Public entrypoint
# -----------------------------
def search_by_text(
    user_text: str,
    top_k: int = 20,
    report=None
) -> List[Dict[str, Any]]:
    """
    Runs the full workflow and returns final rows (dicts) ready for display.

    Args:
      user_text: the user's text query
      top_k: number of results to return
      detector_fn: optional callable(image_path, query_text) -> list of (bbox, confidence)
                   bbox is (x1,y1,x2,y2), confidence is float
                   If None, detection is skipped (semantic-only results).
    """
    if report is None:
        report = lambda *args, **kwargs: None

    TOTAL_STEPS = 8

    # 1) Normalize original text
    print("Step 1: Normalize original text")
    report(step=1, total=TOTAL_STEPS, message="Step 1: Normalize original text")
    q_norm = normalize_text(user_text)

    # 2) Make up to 2 rewrites (short & diverse). We'll pick the best 1–2.
    print("Step 2: Make up to 2 rewrites (short & diverse). We'll pick the best 1–2.")
    report(step=2, total=TOTAL_STEPS, message="Step 2: Make up to 2 rewrites (short & diverse). We'll pick the best 1–2.")
    rewrites = generate_rewrites(q_norm)
    # print(f"Generated rewrites: {rewrites}")

    # 3) Build QUERY_SET = [original + (optional) rewrites]
    print("Step 3: Build QUERY_SET = [original + (optional) rewrites]")
    report(step=3, total=TOTAL_STEPS, message="Step 3: Build QUERY_SET = [original + (optional) rewrites]")
    query_set = build_query_set(q_norm, rewrites)

    # 4) For each query: embed and search caption/text index (N=100 each)
    print("Step 4: For each query: embed and search caption/text index (N=100 each)")
    report(step=4, total=TOTAL_STEPS, message="Step 4: For each query: embed and search caption/text index (N=100 each)")
    cap_hit_lists = embed_and_search(query_set, n_per_list=100)

    if not cap_hit_lists:
        report(step=4, total=TOTAL_STEPS, message="Step 4: For each query: embed and search caption/text index (N=100 each)", done=True)
        return []

    # 5) Fuse caption lists via Reciprocal Rank Fusion (RRF)
    print("Step 5: Fuse caption lists via Reciprocal Rank Fusion (RRF)")
    report(step=5, total=TOTAL_STEPS, message="Step 5: Fuse caption lists via Reciprocal Rank Fusion (RRF)")
    cap_fused = rrf_fuse(cap_hit_lists, k=60)

    if cap_fused.empty:
        report(step=5, total=TOTAL_STEPS, message="Step 5: Fuse caption lists via Reciprocal Rank Fusion (RRF)", done=True)
        return []
    # 6) Collapse to unique images; prefer full-image entries
    print("Step 6: Collapse to unique images; prefer full-image entries")
    report(step=6, total=TOTAL_STEPS, message="Step 6: Collapse to unique images; prefer full-image entries")
    candidates = collapse_to_unique_images(cap_fused)

    # 7) If no candidates, done
    if not candidates:
        report(step=6, total=TOTAL_STEPS, message="Step 6: Collapse to unique images; prefer full-image entries", done=True)
        return []

    # 8) Run detection on candidates
    print("Step 7: Run detection on candidates")
    report(step=7, total=TOTAL_STEPS, message="Step 7: Run detection on candidates")
    localized, semantic_only = detect_on_candidates(candidates, q_norm)

    # 9) Sort, combine, dedup, take Top-K, and explain why
    print("Step 8: Sort, combine, dedup, take Top-K, and explain why")
    report(step=8, total=TOTAL_STEPS, message="Step 8: Sort, combine, dedup, take Top-K, and explain why")
    final_rows = rank_and_materialize(localized, semantic_only, top_k=top_k)
    report(step=8, total=TOTAL_STEPS, message="Step 8: Sort, combine, dedup, take Top-K, and explain why", done=True)

    return final_rows, rewrites


# -----------------------------
# Example usage (uncomment to try after wiring paths)
# -----------------------------
if __name__ == "__main__":
    query = "Double Helix"
    rows = search_by_text(query, top_k=10)
    for r in rows:
        print(f"Row: {r}\n")
        if r["bbox"] :
            print(f"Bbox: {r['bbox']}\n")
            im = Image.open(r["image_path"]).convert("RGB")
            im = im.crop(r["bbox"])
            im.show()
        
        
        print("\n")
