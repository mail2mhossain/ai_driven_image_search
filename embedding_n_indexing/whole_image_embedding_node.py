from PIL import Image, ExifTags
from langgraph.types import Command
from embedding_n_indexing.embedding_generator import get_image_embedding, get_text_embedding, cleanup_memory
from embedding_n_indexing.moondream_adapter import get_caption
from vector_manager.chromadb_manager import ChromaDBManager
from embedding_n_indexing.work_flow_state import WorkflowState
from embedding_n_indexing.constants import OBJECT_DETECTION


def embed_whole_image(state: WorkflowState) -> Command:
    print("EMBED WHOLE IMAGE ...")
    meta = state["img_meta"]
    image_bytes = Image.open(state["file_path"]).convert("RGB")

    caption = get_caption(image_bytes)
    image_embedding = get_image_embedding(image_bytes)
    text_embedding = get_text_embedding(caption)

    cleanup_memory()

    print(f"..... Caption of whole image: {caption}\n")
    item_id = f'{meta["file_hash"]}::full'
    # Only include fields that have valid values; avoid inserting None-valued keys
    metadata = {
        **meta,
        "class_name": "whole_image",
    }
    
    chromadb_manager = ChromaDBManager()
    chromadb_manager.add_item(
        item_id=item_id,
        image_embedding=image_embedding,
        text_embedding=text_embedding,
        metadata=metadata,
    )

    return Command(
        goto=OBJECT_DETECTION
    ) 
