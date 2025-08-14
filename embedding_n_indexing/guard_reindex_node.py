from langgraph.graph import END, StateGraph
from langgraph.types import Command
from embedding_n_indexing.work_flow_state import WorkflowState
from embedding_n_indexing.image_catalog import ImageCatalog
from embedding_n_indexing.phash_computer import hamming_distance_hex
from embedding_n_indexing.constants import LOAD_EXIF


def guard_reindex(state: WorkflowState) -> Command:
    print("GUARD REINDEX ...")
    m  = state["img_meta"]
    fh = m["file_hash"]
    mv = m["pipeline_version"] 
    ph = m["phash"]

    image_catalog = ImageCatalog()  
    threshold = 3  

    # 1) Exact file re-index guard (same model/pipeline)
    if image_catalog.catalog_is_indexed(fh, mv):
        print("FILE ALREADY INDEXED")
        return Command(goto=END)

    # 2) Near-duplicate pHash guard (same model/pipeline only)
    candidates = image_catalog.catalog_find_candidates_by_model(mv)  
    canonical_fh = next(
        (can_fh for (can_fh, can_ph) in candidates
         if hamming_distance_hex(ph, can_ph) <= threshold),
        None
    )

    if canonical_fh:
        # Optional but useful: persist an alias/soft-link for provenance
        try:
            image_catalog.catalog_insert(
                file_hash=fh,
                phash_hex=ph,
                model_version=mv,
                file_path=m["file_path"],
                width=m.get("width"),
                height=m.get("height"),
                status="alias",
                canonical_of=canonical_fh,
                notes=f"phash near-dup (<= {threshold})"
            )
        except Exception as e:
            pass
        print("NEAR DUPLICATE")
        return Command(goto=END)

    # 3) Not indexed and no near-dup -> proceed
    return Command(goto=LOAD_EXIF, update=state)
