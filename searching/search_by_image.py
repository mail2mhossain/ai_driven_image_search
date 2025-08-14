"""
Simple Search-by-Image Pipeline
--------------------------------
What this script does (in order):

1) Read the image.
2) Run YOLO to find objects; keep the top M by confidence.
3) Make embeddings:
   - Whole image (visual)
   - Each selected object crop (visual)
   - Caption the image -> turn into a short query -> make text embedding
4) Search Chroma:
   - Visual search for whole image + each crop
   - Text search for the query
5) Fuse the ranks using RRF (Reciprocal Rank Fusion).
6) Merge metadata, deduplicate per file (prefer 'whole_image'), sort and take Top-K.
7) Print results.

This is a “manual” path (we don’t use Chroma’s hybrid API). Keep it simple!
"""

from __future__ import annotations
from typing import List, Tuple, Dict, Any, Union
import io
import numpy as np
import pandas as pd
from PIL import Image

# ---- Your modules (adjust names if needed) ----
from vector_manager.chromadb_manager import ChromaDBManager             # your Chroma manager
from embedding_n_indexing.embedding_generator import get_image_embedding, get_text_embedding
from embedding_n_indexing.moondream_adapter import get_caption
from embedding_n_indexing.yolo_detector import extract_bounding_boxes
from searching.query_generator import generate_search_query

# ----------------------
# Easy-to-change knobs
# ----------------------
TOP_M_OBJECTS = 3            # how many top objects to keep (0..3)
N_VISUAL = 100               # how many results to get for each visual search
N_TEXT = 100                 # how many results to get for the text search
SIM_THR_IMG = 0.63           # similarity threshold for image results
SIM_THR_TXT = 0.63           # similarity threshold for text results
RRF_K = 60                   # k value for Reciprocal Rank Fusion
TOP_K_RESULTS = 30           # final number of results we show

# ----------------------
# Step 0: tiny helpers
# ----------------------
def load_image(image_input: Union[str, bytes, Image.Image]) -> Image.Image:
    """Load an image from a file path, bytes, or a PIL Image."""
    if isinstance(image_input, Image.Image):
        return image_input.convert("RGB")
    if isinstance(image_input, (bytes, bytearray)):
        return Image.open(io.BytesIO(image_input)).convert("RGB")
    return Image.open(str(image_input)).convert("RGB")

def short_query_from_caption(caption: str) -> str:
    """Make a short, search-friendly query from a caption."""
    q = " ".join(caption.strip().lower().split())
    return f"photo of {q}".rstrip(".!?,;:")

def rank_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Add a 'rank' column: 1 = best (highest score)."""
    if df.empty:
        return df.assign(rank=pd.Series(dtype=int))
    out = df.copy()
    out["rank"] = out["score"].rank(ascending=False, method="first").astype(int)
    return out

def best_rank_per_item(dfs: List[pd.DataFrame]) -> Dict[str, int]:
    """From several ranked lists, take the best (lowest) rank for each item_id."""
    best: Dict[str, int] = {}
    for df in dfs:
        if df is None or df.empty:
            continue
        rdf = rank_dataframe(df)
        for _id, r in zip(rdf["item_id"].tolist(), rdf["rank"].tolist()):
            best[_id] = min(best.get(_id, r), r)
    return best

def rrf_fuse(visual_best_ranks: Dict[str, int], text_df: pd.DataFrame, k: int) -> Dict[str, float]:
    """
    RRF score = sum(1 / (k + rank)) across lists.
    We use visual ranks from visual_best_ranks and text ranks from text_df.
    """
    fused: Dict[str, float] = {}

    # Visual part
    for _id, vrank in visual_best_ranks.items():
        fused[_id] = fused.get(_id, 0.0) + 1.0 / (k + int(vrank))

    # Text part
    tdf = rank_dataframe(text_df) if text_df is not None else pd.DataFrame()
    if not tdf.empty:
        for _id, trank in zip(tdf["item_id"].tolist(), tdf["rank"].tolist()):
            fused[_id] = fused.get(_id, 0.0) + 1.0 / (k + int(trank))

    return fused

def prefer_whole_image_dedup(df: pd.DataFrame, score_col: str = "fused_score") -> pd.DataFrame:
    """
    Keep only one row per file_hash. Prefer 'whole_image' rows on ties.
    """
    if df.empty or "file_hash" not in df.columns:
        return df
    tmp = df.copy()
    tmp["__pref"] = np.where(tmp.get("class_name", "") == "whole_image", 0, 1)
    tmp = (
        tmp.sort_values(["file_hash", "__pref", score_col], ascending=[True, True, False])
           .drop_duplicates(subset=["file_hash"], keep="first")
           .drop(columns="__pref")
    )
    return tmp

# ----------------------
# Step 1: detect objects
# ----------------------
def detect_top_m(image: Image.Image, m: int) -> List[Tuple[Image.Image, float, str]]:
    """
    Use YOLO helper to get boxes. Return top M as (crop_image, confidence, class_name).
    """
    crops, _, class_names, confidences, _, _ = extract_bounding_boxes(image)
    rows = list(zip(crops, confidences, class_names))
    rows.sort(key=lambda x: x[1], reverse=True)
    m = max(0, min(m, len(rows)))
    return rows[:m]


# ----------------------
# Step 2: make embeddings
# ----------------------
def make_visual_embeddings(image: Image.Image, selected: List[Tuple[Tuple[int,int,int,int], float, str]]) -> Tuple[List[float], List[List[float]]]:
    """
    Return (whole_image_embedding, list_of_object_embeddings).
    """
    q_vis_full = get_image_embedding(image)  # list of floats

    obj_vectors: List[List[float]] = []
    for crop, conf, cls in selected:
        obj_vectors.append(get_image_embedding(crop))
    return q_vis_full, obj_vectors

def make_text_embedding_from_caption(image: Image.Image) -> Tuple[str, str, List[float]]:
    """
    Caption -> short query -> text embedding.
    Returns (caption, short_query, text_vector).
    """
    caption = get_caption(image)
    query = generate_search_query(caption)
    q_txt = get_text_embedding(query)
    return caption, query, q_txt

# ----------------------
# Step 3: search in Chroma
# ----------------------
def search_visual_lists(mgr: ChromaDBManager, vis_full: List[float], vis_objs: List[List[float]]) -> List[pd.DataFrame]:
    """Search visual collection for the whole image and each object crop."""
    full_df = mgr.search_similar_images(
        query_embedding=vis_full,
        top_k=N_VISUAL,
        similarity_threshold=SIM_THR_IMG,
        where=None,
    )
    obj_dfs = []
    for vec in vis_objs:
        df = mgr.search_similar_images(
            query_embedding=vec,
            top_k=N_VISUAL,
            similarity_threshold=SIM_THR_IMG,
            where=None,
        )
        obj_dfs.append(df)
    return [full_df] + obj_dfs

def search_text_list(mgr: ChromaDBManager, q_txt: List[float]) -> pd.DataFrame:
    """Search text collection for the short query embedding."""
    return mgr.search_similar_text(
        query_embedding=q_txt,
        top_k=N_TEXT,
        similarity_threshold=SIM_THR_TXT,
        where=None,
    )

# ----------------------
# Step 4: fuse + finalize
# ----------------------
def finalize_results(
    fused_scores: Dict[str, float],
    visual_dfs: List[pd.DataFrame],
    text_df: pd.DataFrame,
    top_k: int,
) -> pd.DataFrame:
    """
    Build a single table with metadata + fused score, deduplicate per file,
    and take Top-K.
    """
    ids = list(fused_scores.keys())
    if not ids:
        return pd.DataFrame(columns=["item_id","file_path", "file_hash","class_name","bbox_abs","bbox_rel","fused_score"])

    # Combine all DFs we have (visual and text) to get metadata
    candidate_cols = ["item_id","file_path", "file_hash","class_name","bbox_abs","bbox_rel","yolo_conf","timeline","index_time","score","source"]
    pooled = []
    for df in (visual_dfs + [text_df]):
        if df is None or df.empty:
            continue
        use_cols = [c for c in candidate_cols if c in df.columns]
        pooled.append(df[use_cols].copy())

    if not pooled:
        # if nothing to merge, return just ids with fused scores
        bare = pd.DataFrame({"item_id": ids})
        bare["fused_score"] = bare["item_id"].map(fused_scores)
        return bare.sort_values("fused_score", ascending=False).head(top_k)

    merged = pd.concat(pooled, ignore_index=True)
    merged = merged[merged["item_id"].isin(ids)].copy()

    # Prefer whole_image row for each item_id
    merged["__pref"] = np.where(merged.get("class_name", "") == "whole_image", 0, 1)
    if "score" not in merged.columns:
        merged["score"] = 0.0
    meta_by_id = (
        merged.sort_values(["item_id","__pref","score"], ascending=[True, True, False])
              .drop_duplicates(subset=["item_id"], keep="first")
              .drop(columns="__pref")
    )

    # Attach fused scores
    meta_by_id["fused_score"] = meta_by_id["item_id"].map(fused_scores).fillna(0.0)

    # Deduplicate per file_hash (prefer whole_image again)
    meta_by_id = prefer_whole_image_dedup(meta_by_id, score_col="fused_score")

    # Sort and take Top-K
    meta_by_id = meta_by_id.sort_values("fused_score", ascending=False).head(top_k)
    return meta_by_id

def print_results_table(df: pd.DataFrame) -> None:
    """Print a tiny, readable table to the console."""
    if df.empty:
        print("No matches found.")
        return
    print(f"\nTop {len(df)} results:")
    cols = ["item_id","file_path","file_hash","class_name","fused_score"]
    show = [c for c in cols if c in df.columns]
    print(df[show].to_string(index=False))

# ----------------------
# The main function
# ----------------------
def search_by_image(image_input: Union[str, bytes, Image.Image]) -> pd.DataFrame:
    """
    Run the whole pipeline and return a DataFrame of the final Top-K results.
    """
    # Step 1: read image and detect objects
    print("Step 1: read image and detect objects")
    image = load_image(image_input)
    selected = detect_top_m(image, TOP_M_OBJECTS)  # list of (bbox, conf, class)

    # Step 2: make embeddings
    print("Step 2: make embeddings")
    vis_full, vis_objs = make_visual_embeddings(image, selected)
    caption, short_query, q_txt = make_text_embedding_from_caption(image)

    # Step 3: search Chroma
    print("Step 3: search Chroma")
    mgr = ChromaDBManager()
    visual_dfs = search_visual_lists(mgr, vis_full, vis_objs)
    text_df = search_text_list(mgr, q_txt)
    print(f" Df columns: {text_df.columns}")
    print(f" Df columns: {visual_dfs[0].columns}")

    # Step 4: RRF fuse (visual + text)
    print("Step 4: RRF fuse (visual + text)")
    vis_best = best_rank_per_item(visual_dfs)
    fused_scores = rrf_fuse(vis_best, text_df, k=RRF_K)

    # Step 5: finalize table (metadata + fuse + dedup + sort + top-K)
    print("Step 5: finalize table (metadata + fuse + dedup + sort + top-K)")
    final_df = finalize_results(fused_scores, visual_dfs, text_df, TOP_K_RESULTS)

    # Optional: show something on console
    print("\nCaption:", caption)
    print("Query  :", short_query)
    print_results_table(final_df)
    print("\n")

    return final_df


# -------------
# Example use:
# -------------
if __name__ == "__main__":
    df = search_by_image("event_76.png")
    # df is a pandas DataFrame with your Top-K results.
   
