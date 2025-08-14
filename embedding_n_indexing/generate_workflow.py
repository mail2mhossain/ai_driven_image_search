from langgraph.graph import StateGraph, START, END
from langgraph.graph.state import CompiledStateGraph
from embedding_n_indexing.work_flow_state import WorkflowState, ImgMeta, EachObjectState
from vector_manager.chromadb_manager import ChromaDBManager
import embedding_n_indexing.embedding_generator
import embedding_n_indexing.moondream_adapter
from embedding_n_indexing.guard_reindex_node import guard_reindex
from embedding_n_indexing.load_exif_node import load_exif
from embedding_n_indexing.whole_image_embedding_node import embed_whole_image
from embedding_n_indexing.object_detector_node import detect_objects
from embedding_n_indexing.object_embedding_node import embed_object, continue_embedding
from embedding_n_indexing.object_preparation_node import prepare_objects
from embedding_n_indexing.finalize_node import finalize_image
from embedding_n_indexing.constants import (
    GUARD_REINDEX,
    LOAD_EXIF,
    EMBED_WHOLE_IMAGE,
    OBJECT_DETECTION,
    OBJECT_EMBEDDING,
    FINALIZE_IMAGE,
)


def embed_n_index_workflow() -> CompiledStateGraph:
    # Main graph
    workflow = StateGraph(WorkflowState)

    workflow.add_node(GUARD_REINDEX, guard_reindex)
    workflow.add_node(LOAD_EXIF, load_exif)
    workflow.add_node(EMBED_WHOLE_IMAGE, embed_whole_image)
    workflow.add_node(OBJECT_DETECTION, detect_objects)
    workflow.add_node(OBJECT_EMBEDDING, embed_object)
    workflow.add_node(FINALIZE_IMAGE, finalize_image)

    workflow.add_edge(START, GUARD_REINDEX)
    workflow.add_conditional_edges(OBJECT_DETECTION, continue_embedding, [OBJECT_EMBEDDING])
    workflow.add_edge(OBJECT_EMBEDDING, FINALIZE_IMAGE)

    graph = workflow.compile()
    
    return graph

    