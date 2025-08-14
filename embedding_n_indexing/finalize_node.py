from langgraph.graph import END
from langgraph.types import Command
from embedding_n_indexing.work_flow_state import WorkflowState
from embedding_n_indexing.image_catalog import ImageCatalog

def finalize_image(state: WorkflowState) -> Command:
    print("FINALIZING ...")
    # If this image was short-circuited as alias, you wouldn't be here.
    m = state["img_meta"]  # contains: file_hash, phash, file_path, width/height, pipeline_version (or image_model_version), index_time
    image_catalog = ImageCatalog()  

    image_catalog.catalog_insert(
        file_hash=m["file_hash"],
        phash_hex=m["phash"],
        model_version=m["pipeline_version"],
        file_path=m["file_path"],
        width=m.get("width"),
        height=m.get("height"),
        status="indexed",
        canonical_of=None,
        notes=None,
    )
    return Command(goto=END)
