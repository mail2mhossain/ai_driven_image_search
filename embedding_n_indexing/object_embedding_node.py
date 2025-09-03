from typing import Dict, Any
from langgraph.constants import Send
from PIL import Image
from embedding_n_indexing.work_flow_state import EachObjectState, WorkflowState
from langgraph.types import Command
import cv2
from embedding_n_indexing.constants import OBJECT_EMBEDDING
from vector_manager.chromadb_manager import ChromaDBManager
import embedding_n_indexing.embedding_generator as gen
import embedding_n_indexing.moondream_adapter as moondream

chroma = ChromaDBManager()

def embed_object(state: EachObjectState) -> EachObjectState:
    print(f"EMBEDDING OBJECT {state['i']} ...")

    caption = moondream.get_caption(state["cropped_image"])
    image_embedding = gen.get_image_embedding(state["cropped_image"])
    text_embedding  = gen.get_text_embedding(caption or "")

    gen.cleanup_memory()

    # print(f"..... Caption of object {state['i']}: {caption}\n")

    file_hash = state["img_meta"]["file_hash"]
    item_id = f"{file_hash}::obj::{state['i']}"
    W, H = state["image_size_wh"]

    metadata = {
        **state["img_meta"],           # file_path, file_hash, phash, pipeline_version, etc.
        "bbox_abs": state["bbox_abs"],
        "bbox_rel": state["bbox_rel"],
        "class_name": state["class_name"],
        "yolo_conf": state["confidence"],
        "width": W,
        "height": H,
    }

    chroma.add_item(
        item_id=item_id,
        image_embedding=image_embedding,
        text_embedding=text_embedding,
        metadata=metadata,
    )

    return Command(
        update={
            "object_results": [item_id],
        },
    ) 

    

def continue_embedding(state: WorkflowState) -> WorkflowState:
    print("CONTINUE OBJECT EMBEDDING ...")
    sends = []
    image_size_wh = state["image_size_wh"]
    for i, (img, bb, cls, conf, bb_rel) in enumerate(
        zip(state["cropped_images"], state["bounding_boxes"], state["class_names"],
            state["confidences"], state["bbox_rel"])
    ):
        payload = {
            "cropped_image": img, "bbox_abs": bb, "bbox_rel": bb_rel,
            "class_name": cls, "confidence": conf, "image_size_wh": image_size_wh,
            "i": i, "img_meta": state["img_meta"]
        }
        sends.append(Send(OBJECT_EMBEDDING, payload))  
    return sends