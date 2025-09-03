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

# def best_rank_per_item(dfs: List[pd.DataFrame]) -> Dict[str, int]:
#     """From several ranked lists, take the best (lowest) rank for each item_id."""
#     best: Dict[str, int] = {}
#     for df in dfs:
#         if df is None or df.empty:
#             continue
#         rdf = rank_dataframe(df)
#         for _id, r in zip(rdf["item_id"].tolist(), rdf["rank"].tolist()):
#             best[_id] = min(best.get(_id, r), r)
#     return best

def best_rank_per_item(dfs: List[pd.DataFrame]) -> List[pd.DataFrame]:
    """
    From several ranked lists, return a list of DataFrames
    with all original columns preserved and a 'best_rank' column.
    """
    best: dict[str, int] = {}
    ranked_dfs: List[pd.DataFrame] = []

    # First, compute ranks for each DataFrame
    for df in dfs:
        if df is None or df.empty:
            continue
        rdf = rank_dataframe(df)
        ranked_dfs.append(rdf)
        # Update global best rank tracker
        for _id, r in zip(rdf["item_id"], rdf["rank"]):
            best[_id] = min(best.get(_id, r), r)

    # Add best_rank column to each DataFrame
    out_dfs: List[pd.DataFrame] = []
    for rdf in ranked_dfs:
        rdf = rdf.copy()
        rdf["best_rank"] = rdf["item_id"].map(best)
        out_dfs.append(rdf)

    return out_dfs

def rrf_fuse(
    visual_best_ranks: List[pd.DataFrame], 
    text_df: pd.DataFrame, 
    k: int
) -> pd.DataFrame:
    """
    Apply Reciprocal Rank Fusion (RRF) across visual + text results.

    Args:
      visual_best_ranks: dict of {item_id -> best visual rank}.
      text_df: DataFrame of text results (must have item_id, file_hash, class_name, file_path).
      k: RRF smoothing constant.

    Returns:
      DataFrame with columns:
        item_id, file_hash, class_name, file_path, fused_score, fused_rank
    """

    frames = []

    # Visual part
    if visual_best_ranks:
        visual_rows = []
        for v_df in visual_best_ranks:
            # Iterate through each row in the DataFrame
            for _, row in v_df.iterrows():
                visual_rows.append({
                    "item_id": row["item_id"],
                    "file_hash": row["file_hash"],
                    "class_name": row["class_name"],
                    "file_path": row["file_path"],
                    "fused_rank": int(row["best_rank"]),
                    "_rrf_component": 1.0 / (k + int(row["best_rank"])),
                })
        frames.append(pd.DataFrame(visual_rows))

    # Text part
    if text_df is not None and not text_df.empty:
        tdf = rank_dataframe(text_df)
        text_rows = []
        for _id, trank, fh, cls, fp in zip(
            tdf["item_id"].tolist(),
            tdf["rank"].tolist(),
            tdf.get("file_hash", [None] * len(tdf)),
            tdf.get("class_name", [None] * len(tdf)),
            tdf.get("file_path", [None] * len(tdf)),
        ):
            text_rows.append({
                "item_id": _id,
                "file_hash": fh,
                "class_name": cls,
                "file_path": fp,
                "fused_rank": int(trank),
                "_rrf_component": 1.0 / (k + int(trank)),
            })
        frames.append(pd.DataFrame(text_rows))

    if not frames:
        return pd.DataFrame(columns=["item_id", "file_hash", "class_name", "file_path", "fused_score", "fused_rank"])

    all_hits = pd.concat(frames, ignore_index=True)

    # Group by item_id and sum the RRF components
    # Use safe aggregation - only aggregate columns that exist and have non-null values
    agg_dict = {"_rrf_component": "sum"}
    
    # For metadata columns, use 'first' but handle cases where all values might be None
    for col in ["file_hash", "class_name", "file_path"]:
        if col in all_hits.columns:
            agg_dict[col] = lambda x: next((v for v in x if v is not None), None)
    
    fused = (all_hits
             .groupby("item_id", as_index=False)
             .agg(agg_dict)
             .rename(columns={"_rrf_component": "fused_score"}))

    # Ensure all expected columns exist
    for col in ["file_hash", "class_name", "file_path"]:
        if col not in fused.columns:
            fused[col] = None

    # Sort and assign fused_rank
    fused = fused.sort_values("fused_score", ascending=False).reset_index(drop=True)
    fused["fused_rank"] = (fused.index + 1).astype(int)

    return fused


def _first_non_null(series):
    """Return the first non-null value from a pandas Series."""
    non_null = series.dropna()
    return non_null.iloc[0] if len(non_null) > 0 else None


def prefer_whole_image_dedup(df: pd.DataFrame, 
                            score_col: str = "fused_score",
                            meta_cols: List[str] = None) -> pd.DataFrame:
    """
    Keep only one row per file_hash. Prefer 'whole_image' rows on ties.
    """
    if df.empty or "file_hash" not in df.columns:
        # print("PREFER WHOLE IMAGE DEDUP ...")
        # print("Missing 'file_hash' column.")
        return df

    # Columns to coalesce from other rows in the same file group
    if meta_cols is None:
        meta_cols = [
            "file_path", "file_hash", "class_name", "bbox_abs", "bbox_rel",
            "yolo_conf", "timeline", "index_time", "score", "source",
        ]
    meta_cols = [c for c in meta_cols if c in df.columns]

    tmp = df.copy()

    # Ensure class_name exists to compute preference
    if "class_name" not in tmp.columns:
        tmp["class_name"] = None

    tmp["__pref"] = np.where(tmp["class_name"] == "whole_image", 0, 1)

    # Sort so the first row per file_hash is the preferred one
    tmp = tmp.sort_values(
        by=["file_hash", "__pref", score_col],
        ascending=[True, True, False]
    )

    # Indices of preferred rows
    first_idx = tmp.drop_duplicates(subset=["file_hash"], keep="first").index

    # Build the "winner" table (one row per file_hash)
    winners = tmp.loc[first_idx].copy()

    # Coalesce metadata from the whole group (first non-null)
    agg_dict = {c: _first_non_null for c in meta_cols}
    agg_dict[score_col] = _first_non_null if score_col in meta_cols else "max"  # or keep as-is

    coalesced = (
        tmp.groupby("file_hash", as_index=False)
           .agg(agg_dict)
    )

    # Merge coalesced metadata back into winners; prefer winners' values, fill missing from coalesced
    merged = winners.merge(coalesced, on="file_hash", how="left", suffixes=("", "_co"))
    for c in meta_cols:
        co = f"{c}_co"
        if co in merged.columns:
            merged[c] = merged[c].combine_first(merged[co])
            merged.drop(columns=[co], inplace=True)

    # Clean up
    merged = merged.drop(columns="__pref")

    # If you want stable column order, reindex with original columns when possible
    merged = merged.reindex(columns=[c for c in df.columns if c in merged.columns])

    return merged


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

    dfs = [full_df] + obj_dfs

    return dfs

def search_text_list(mgr: ChromaDBManager, q_txt: List[float]) -> pd.DataFrame:
    """Search text collection for the short query embedding."""
    df = mgr.search_similar_text(
        query_embedding=q_txt,
        top_k=N_TEXT,
        similarity_threshold=SIM_THR_TXT,
        where=None,
    )
    
    return df

# ----------------------
# Step 4: fuse + finalize
# ----------------------
def _coalesce_cols(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """If a merge created col_x/col_y, coalesce them back into `col`."""
    lx, ry = f"{col}_x", f"{col}_y"
    if lx in df.columns or ry in df.columns:
        left  = df[lx] if lx in df.columns else None
        right = df[ry] if ry in df.columns else None
        if left is not None and right is not None:
            df[col] = left.combine_first(right)
        elif left is not None:
            df[col] = left
        else:
            df[col] = right
        df.drop(columns=[c for c in (lx, ry) if c in df.columns], inplace=True)
    return df

def finalize_results(
    fused_df: pd.DataFrame,
    visual_dfs: List[pd.DataFrame],
    text_df: pd.DataFrame,
    top_k: int,
) -> List[Dict[str, Any]]:
    """
    Merge fused results with metadata, deduplicate per file, 
    and return Top-K rows as dicts ready for display.
    """

    if fused_df is None or fused_df.empty:
        return []

    candidate_cols = [
        "item_id", "file_path", "file_hash", "class_name",
        "bbox_abs", "bbox_rel", "yolo_conf", "timeline", 
        "index_time", "score", "source"
    ]

    pooled = []
    for df in (visual_dfs + [text_df]):
        if df is not None and not df.empty:
            use_cols = [c for c in candidate_cols if c in df.columns]
            if use_cols:
                pooled.append(df[use_cols].copy())

    if pooled:
        merged = pd.concat(pooled, ignore_index=True)
        merged = merged[merged["item_id"].isin(fused_df["item_id"])].copy()

        merged["__pref"] = np.where(merged.get("class_name", pd.Series(index=merged.index)) == "whole_image", 0, 1)
        if "score" not in merged.columns:
            merged["score"] = 0.0

        meta_by_id = (
            merged.sort_values(["item_id", "__pref", "score"], ascending=[True, True, False])
                  .drop_duplicates(subset=["item_id"], keep="first")
                  .drop(columns="__pref")
        )

        # Join with fused scores/ranks
        meta_by_id = fused_df.merge(meta_by_id, on="item_id", how="left")

        # --- NEW: coalesce duplicate columns created by the merge ---
        for c in ["file_path", "class_name", "bbox_abs", "bbox_rel",
                  "yolo_conf", "timeline", "index_time", "score", "source", "file_hash"]:
            meta_by_id = _coalesce_cols(meta_by_id, c)

        # Ensure file_hash exists; fall back to item_id if appropriate
        if "file_hash" not in meta_by_id.columns:
            meta_by_id["file_hash"] = np.nan
        meta_by_id["file_hash"] = meta_by_id["file_hash"].fillna(meta_by_id.get("item_id"))

    else:
        # No metadata → just use fused_df, and derive file_hash from item_id if possible
        meta_by_id = fused_df.copy()
        if "file_hash" not in meta_by_id.columns:
            meta_by_id["file_hash"] = meta_by_id.get("item_id")

    # Deduplicate by file (prefer whole_image). This function now falls back if file_hash is absent.
    meta_by_id = prefer_whole_image_dedup(meta_by_id, score_col="fused_score")

    # Sort and take Top-K
    meta_by_id = meta_by_id.sort_values("fused_score", ascending=False).head(top_k).reset_index(drop=True)

    # Convert rows into dicts for output
    final_rows: List[Dict[str, Any]] = []
    for _, r in meta_by_id.iterrows():
        bbox_abs = r.get("bbox_abs")
        if isinstance(bbox_abs, (list, tuple, np.ndarray)):
            bbox = tuple(bbox_abs)
        else:
            bbox = None if pd.isna(bbox_abs) else bbox_abs  # tolerate pre-tupled values

        final_rows.append({
            "image_path": r.get("file_path"),
            "file_hash": r.get("file_hash"),
            "kind": "localized" if pd.notna(r.get("bbox_abs")) else "not_localized",
            "fused_rank": int(r.get("fused_rank")) if pd.notna(r.get("fused_rank")) else None,
            "fused_score": float(r.get("fused_score")),
            "bbox": bbox,
            "why_matched": {
                "signals": ["embedding similarity", "RRF fused across lists"],
                "notes": "Higher fused_score means stronger consensus across search lists.",
            }
        })

    return final_rows


# ----------------------
# The main function
# ----------------------
def search_by_image(image_input: Union[str, bytes, Image.Image], report=None) -> List[Dict[str, Any]]:
    """
    Run the whole pipeline and return a DataFrame of the final Top-K results.
    """
    if report is None:
        report = lambda *args, **kwargs: None

    TOTAL_STEPS = 5

    # Step 1: read image and detect objects
    print("Step 1: read image and detect objects")
    report(step=1, total=TOTAL_STEPS, message="Step 1: read image and detect objects")
    image = load_image(image_input)
    selected = detect_top_m(image, TOP_M_OBJECTS)  # list of (bbox, conf, class)

    # Step 2: make embeddings
    print("Step 2: make embeddings")
    report(step=2, total=TOTAL_STEPS, message="Step 2: make embeddings")
    vis_full, vis_objs = make_visual_embeddings(image, selected)
    caption, short_query, q_txt = make_text_embedding_from_caption(image)

    # Step 3: search Chroma
    print("Step 3: search Chroma")
    report(step=3, total=TOTAL_STEPS, message="Step 3: search Chroma")
    mgr = ChromaDBManager()
    visual_dfs = search_visual_lists(mgr, vis_full, vis_objs)
    text_df = search_text_list(mgr, q_txt)

    if not visual_dfs and text_df.empty:
        report(step=3, total=TOTAL_STEPS, message="Step 3: search Chroma (no matches)", done=True)
        return []

    # Step 4: RRF fuse (visual + text)
    print("Step 4: RRF fuse (visual + text)")
    report(step=4, total=TOTAL_STEPS, message="Step 4: RRF fuse (visual + text)")
    vis_best = best_rank_per_item(visual_dfs)
    fused_scores = rrf_fuse(vis_best, text_df, k=RRF_K)

    if fused_scores.empty:
        report(step=4, total=TOTAL_STEPS, message="Step 4: RRF fuse (visual + text) (no matches)", done=True)
        return []

    # Step 5: finalize table (metadata + fuse + dedup + sort + top-K)
    print("Step 5: finalize table (metadata + fuse + dedup + sort + top-K)")
    report(step=5, total=TOTAL_STEPS, message="Step 5: finalize table (metadata + fuse + dedup + sort + top-K)")
    
    final_df = finalize_results(fused_scores, visual_dfs, text_df, TOP_K_RESULTS)
    report(step=5, total=TOTAL_STEPS, message="Step 5: finalize table (metadata + fuse + dedup + sort + top-K)", done=True)

    # Optional: show something on console
    # print("\nCaption:", caption)
    # print("Query  :", short_query)
    # print_results_table(final_df)
    # print("\n")

    return final_df


# -------------
# Example use:
# -------------
if __name__ == "__main__":
    df = search_by_image("event_76.png")
    # df is a pandas DataFrame with your Top-K results.
