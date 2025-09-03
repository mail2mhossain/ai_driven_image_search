import logging
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union, TypedDict
from pathlib import Path
import chromadb
import numpy as np
import pandas as pd
from chromadb.api import Collection
from embedding_n_indexing.utility import find_project_root

Number = Union[float, int]
Vec1D = Union[np.ndarray, List[Number]]
Vec2D = Union[np.ndarray, List[List[Number]]]


# ---- Typed metadata for clarity (your mirrored collections should share this) ----
class BaseMeta(TypedDict, total=False):
    item_id: str                       # "{file_hash}::full" or "{file_hash}::obj::{i}"
    file_hash: str
    phash: str                         # 16-char hex pHash
    class_name: str                    # "whole_image" or YOLO class
    bbox_abs: List[int]                # [x1,y1,x2,y2] for object entries; None for full
    bbox_rel: List[float]              # normalized [x1,y1,x2,y2], optional
    yolo_conf: float   
    width: int
    height: int
    exif: Dict[str, Any]                # optional
    # Versions
    # image_model_version: str
    # text_model_version: str
    # caption_model_version: Optional[str]
    # detect_model_version: Optional[str]
    pipeline_version: str              # composite fingerprint string/hash
    # Misc
    # index_time: str                    # ISO-8601
    file_path: Optional[str]
    # timeline: Optional[str]            # for video, if applicable



class ChromaDBManager:
    """
    Chroma manager with mirrored image/text collections, strict metadata,
    hybrid RRF search, and post-merge de-duplication (prefer whole_image).
    """

    def __init__(
        self,
        base_name: str = "embeddings",
        distance_metric: str = "cosine",      # "cosine" or "l2"
        batch_size: int = 512,
        rrf_k: int = 60,
    ):
        # Client
        root = find_project_root(Path(__file__).resolve().parent)
        persist_directory = root / "data_folder" / "chroma"
        persist_directory.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(persist_directory))
        self.is_persistent = True

        metric = "cosine" if distance_metric.lower() == "cosine" else "l2"
        self.metric = metric

        # Collections
        image_name = f"{base_name}_images"
        text_name  = f"{base_name}_texts"
        self.image_collection: Collection = self.client.get_or_create_collection(
            name=image_name, metadata={"hnsw:space": metric}
        )
        self.text_collection: Collection = self.client.get_or_create_collection(
            name=text_name, metadata={"hnsw:space": metric}
        )

        self.batch_size = batch_size
        self.rrf_k = rrf_k

        logging.info(
            f"ChromaDBManager(metric={self.metric}, persistent={self.is_persistent}, "
            f"image={image_name}, text={text_name})"
        )

    # ---------------------------
    # Utilities
    # ---------------------------
    @staticmethod
    def _to_2d_list(x: Union[Vec1D, Vec2D]) -> List[List[float]]:
        if isinstance(x, np.ndarray):
            if x.ndim == 1:
                return [x.astype(float).tolist()]
            if x.ndim == 2:
                return x.astype(float).tolist()
            raise ValueError("Embeddings array must be 1D or 2D.")
        if not x:
            raise ValueError("Embeddings cannot be empty.")
        if isinstance(x[0], (list, tuple, np.ndarray)):
            return [list(map(float, row)) for row in x]  # 2D
        return [list(map(float, x))]  # 1D

    @staticmethod
    def _py_primitive(v: Any) -> Optional[Union[str, int, float, bool]]:
        """Coerce numpy scalars to Python primitives; return None if not primitive-compatible."""
        # Handle numpy scalar types
        if isinstance(v, (np.generic,)):
            try:
                v = v.item()
            except Exception:
                return None
        if isinstance(v, (str, int, float, bool)):
            return v
        return None

    @classmethod
    def _sanitize_metadata(cls, md: Dict[str, Any]) -> Dict[str, Any]:
        """
        ChromaDB requires metadata values to be str, int, float, or bool.
        - Drop keys with value None.
        - Coerce numpy scalars to Python primitives.
        - Drop non-primitive containers (lists/tuples/dicts/ndarrays), as they are not
          supported in `where` filters and will fail validation.
        """
        clean: Dict[str, Any] = {}
        for k, v in md.items():
            if v is None:
                continue
            # Disallow containers outright
            if isinstance(v, (list, tuple, dict, np.ndarray)):
                continue
            pv = cls._py_primitive(v)
            if pv is not None:
                clean[k] = pv
        return clean

    def _score_from_distance(self, d: float) -> float:
        if self.metric == "cosine":      # Chroma: cosine distance = 1 - cosine_similarity
            return 1.0 - float(d)
        return 1.0 / (1.0 + float(d))    # L2 -> (0,1]

    @staticmethod
    def _safe_results(results: Dict[str, Any]) -> Tuple[List[str], List[Dict[str, Any]], List[float]]:
        if not results or not results.get("ids"):
            return [], [], []
        ids = results["ids"][0] if isinstance(results["ids"][0], list) else results["ids"]
        metas = results.get("metadatas", [[]])[0] if results.get("metadatas") else [{} for _ in ids]
        dists = results.get("distances", [[]])[0] if results.get("distances") else [0.0 for _ in ids]
        return ids, metas, dists

    @staticmethod
    def _require_keys(meta: BaseMeta, required: Sequence[str], context: str = ""):
        missing = [k for k in required if meta.get(k) is None]
        if missing:
            raise ValueError(f"Metadata missing {missing} in {context or 'metadata'}")

    # Prefer whole_image over objects when multiple rows share same file_hash
    @staticmethod
    def _dedup_prefer_full(df: pd.DataFrame) -> pd.DataFrame:
        if df.empty or "file_hash" not in df.columns or "class_name" not in df.columns:
            return df
        # rank: whole_image first, otherwise by score
        df = df.copy()
        df["__pref"] = np.where(df["class_name"] == "whole_image", 0, 1)
        # keep best per file_hash by (pref, -score)
        df = (df.sort_values(["file_hash", "__pref", "score"], ascending=[True, True, False])
                .drop_duplicates(subset=["file_hash"], keep="first")
                .drop(columns="__pref"))
        return df

    # ---------------------------
    # Persistence (no-op for PersistentClient)
    # ---------------------------
    def persist(self) -> None:
        if not self.is_persistent:
            logging.info("EphemeralClient: nothing to persist.")
        else:
            logging.info("PersistentClient: data is already durable.")

    # ---------------------------
    # Add / Upsert (mirrored)
    # ---------------------------
    def add_item(
        self,
        item_id: str,
        image_embedding: Vec1D,
        text_embedding: Vec1D,
        metadata: BaseMeta,
    ) -> None:
        """
        Add a single item to BOTH collections with identical ids + metadata.
        """
        # Validate metadata
        md = dict(metadata)
        md.setdefault("item_id", item_id)
        self._require_keys(md, [
            "item_id", "file_path", "file_hash", "phash", 
            "class_name", "pipeline_version"
        ], context=f"add_item({item_id})")

        # Sanitize metadata to primitives only
        md = self._sanitize_metadata(md)

        # print(f"Metadata:\n{md}\n")
        img2d = self._to_2d_list(image_embedding)
        txt2d = self._to_2d_list(text_embedding)

        if len(img2d) != 1 or len(txt2d) != 1:
            raise ValueError("add_item expects 1 embedding per modality.")

        self.image_collection.add(ids=[item_id], embeddings=img2d, metadatas=[md])
        self.text_collection.add(ids=[item_id], embeddings=txt2d, metadatas=[md])

    def upsert_item(
        self,
        item_id: str,
        image_embedding: Optional[Vec1D],
        text_embedding: Optional[Vec1D],
        metadata: Optional[BaseMeta] = None,
    ) -> None:
        """
        Upsert one item; if it exists, update embeddings/metadata for the provided modalities.
        """
        md = dict(metadata) if metadata else None
        if md:
            md.setdefault("item_id", item_id)
            md = self._sanitize_metadata(md)

        def _update(coll: Collection, emb: Optional[Vec1D]):
            if emb is None and not md:
                return
            if emb is None:
                coll.update(ids=[item_id], metadatas=[md])
            else:
                coll.update(ids=[item_id], embeddings=self._to_2d_list(emb), metadatas=[md])

        try:
            # Try add first (new item)
            if image_embedding is not None:
                self.image_collection.add(ids=[item_id], embeddings=self._to_2d_list(image_embedding), metadatas=[md or {}])
            if text_embedding is not None:
                self.text_collection.add(ids=[item_id], embeddings=self._to_2d_list(text_embedding), metadatas=[md or {}])
            if image_embedding is None and text_embedding is None and md:
                # metadata-only add (rare)
                self.image_collection.add(ids=[item_id], embeddings=[[0.0]], metadatas=[md])
                self.text_collection.add(ids=[item_id], embeddings=[[0.0]], metadatas=[md])
        except Exception:
            # Fallback to update
            _update(self.image_collection, image_embedding)
            _update(self.text_collection, text_embedding)

    def _query(self, collection: Collection, query_embedding: Vec1D, n_results: int, where: Optional[Dict[str, Any]]):
        emb2d = self._to_2d_list(query_embedding)
        params = {"query_embeddings": emb2d, "n_results": int(max(1, n_results)), "include": ["metadatas", "distances"]}
        if where:
            params["where"] = where
        return collection.query(**params)

    def _results_to_df(self, results: Dict[str, Any], top_k: int, min_score: float, source: str) -> pd.DataFrame:
        ids, metas, dists = self._safe_results(results)
        if not ids:
            return pd.DataFrame(columns=["item_id", "file_hash", "file_path", "class_name", "bbox_abs", "bbox_rel",
                                         "yolo_conf", "timeline", "index_time", "score", "source"])
        rows = []
        for _id, meta, dist in zip(ids, metas, dists):
            score = self._score_from_distance(dist)
            if score < min_score:
                continue
            rows.append({
                "item_id": _id,
                "file_hash": meta.get("file_hash"),
                "file_path": meta.get("file_path"),
                "class_name": meta.get("class_name"),
                "bbox_abs": meta.get("bbox_abs"),
                "bbox_rel": meta.get("bbox_rel"),
                "yolo_conf": meta.get("yolo_conf"),
                "timeline": meta.get("timeline"),
                "index_time": meta.get("index_time"),
                "score": float(score),
                "source": source,
            })
        if not rows:
            return pd.DataFrame(columns=["item_id", "file_hash", "file_path", "class_name", "bbox_abs", "bbox_rel",
                                         "yolo_conf", "timeline", "index_time", "score", "source"])
        df = pd.DataFrame(rows).sort_values("score", ascending=False).head(top_k)
        return df

    # Public searches (each supports where filters)
    def search_similar_images(
        self,
        query_embedding: Vec1D,
        top_k: int = 5,
        similarity_threshold: float = 0.63,
        where: Optional[Dict[str, Any]] = None,
    ) -> pd.DataFrame:
        res = self._query(self.image_collection, query_embedding, n_results=top_k * 3, where=where)
        df = self._results_to_df(res, top_k=top_k, min_score=similarity_threshold, source="image")
        return df

    def search_similar_text(
        self,
        query_embedding: Vec1D,
        top_k: int = 5,
        similarity_threshold: float = 0.63,
        where: Optional[Dict[str, Any]] = None,
    ) -> pd.DataFrame:
        res = self._query(self.text_collection, query_embedding, n_results=top_k * 3, where=where)
        df = self._results_to_df(res, top_k=top_k, min_score=similarity_threshold, source="text")
        return df

    def search_hybrid(
        self,
        image_embedding: Vec1D,
        text_embedding: Vec1D,
        top_k: int = 5,
        similarity_threshold: float = 0.63,
        where: Optional[Dict[str, Any]] = None,
        group_by_file_hash: bool = True,
        prefer_whole_image: bool = True,
        fuse: str = "rrf",   # "rrf" or "mean"
    ) -> pd.DataFrame:
        df_img  = self.search_similar_images(image_embedding, top_k=top_k, similarity_threshold=similarity_threshold, where=where)
        df_txt  = self.search_similar_text(text_embedding,   top_k=top_k, similarity_threshold=similarity_threshold, where=where)

        if df_img.empty and df_txt.empty:
            return pd.DataFrame(columns=["item_id", "file_hash", "class_name", "bbox_abs", "bbox_rel",
                                         "yolo_conf", "timeline", "index_time", "score", "source"])

        # Rank
        def add_rank(df: pd.DataFrame) -> pd.DataFrame:
            if df.empty:
                return df.assign(rank=pd.Series(dtype=int))
            return df.assign(rank=df["score"].rank(ascending=False, method="first").astype(int))

        df_img = add_rank(df_img)
        df_txt = add_rank(df_txt)
        combined = pd.concat([df_img, df_txt], ignore_index=True)

        # Fuse
        if fuse == "rrf":
            k = self.rrf_k
            fused = (combined
                     .groupby("item_id", as_index=False)
                     .agg({
                         "file_hash": "first",
                         "class_name": "first",
                         "bbox_abs": "first",
                         "bbox_rel": "first",
                         "yolo_conf": "first",
                         "timeline": "first",
                         "index_time": "first",
                         "rank": lambda r: (1.0 / (k + r)).sum(),
                         "source": lambda s: ", ".join(sorted(set(s))),
                     })
                     .rename(columns={"rank": "score"}))
        else:
            fused = (combined
                     .groupby("item_id", as_index=False)
                     .agg({
                         "file_hash": "first",
                         "class_name": "first",
                         "bbox_abs": "first",
                         "bbox_rel": "first",
                         "yolo_conf": "first",
                         "timeline": "first",
                         "index_time": "first",
                         "score": "mean",
                         "source": lambda s: ", ".join(sorted(set(s))),
                     }))

        # Optional: collapse to one per file_hash and prefer whole_image
        if group_by_file_hash and "file_hash" in fused.columns:
            # keep best per file_hash by score
            fused = (fused.sort_values(["file_hash", "score"], ascending=[True, False])
                           .drop_duplicates(subset=["file_hash"], keep="first"))
            if prefer_whole_image and "class_name" in fused.columns:
                # Re-run with preference: whole_image first, then score
                fused = self._dedup_prefer_full(fused)

        fused = fused.sort_values("score", ascending=False).head(top_k)
        return fused

    # ---------------------------
    # Where helpers (common filters)
    # ---------------------------
    @staticmethod
    def where_full_image() -> Dict[str, Any]:
        return {"class_name": "whole_image"}

    @staticmethod
    def where_objects() -> Dict[str, Any]:
        return {"class_name": {"$ne": "whole_image"}}

    @staticmethod
    def where_by_file_hash(file_hash: str) -> Dict[str, Any]:
        return {"file_hash": file_hash}

    @staticmethod
    def where_by_class_name(name: str) -> Dict[str, Any]:
        return {"class_name": name}

    # ---------------------------
    # Admin helpers
    # ---------------------------
    def delete_ids(self, ids: List[str], which: str = "both"):
        if which in ("both", "image"):
            self.image_collection.delete(ids=ids)
        if which in ("both", "text"):
            self.text_collection.delete(ids=ids)

    def count(self) -> Dict[str, int]:
        return {"image": self.image_collection.count(), "text": self.text_collection.count()}

    def get_image_collection(self) -> Collection:
        return self.image_collection

    def get_text_collection(self) -> Collection:
        return self.text_collection
