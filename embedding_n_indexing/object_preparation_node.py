from embedding_n_indexing.work_flow_state import EachObjectState, WorkflowState
from typing import List
from langgraph.types import Command
from embedding_n_indexing.constants import EMBED_OBJECTS_MAP

def prepare_objects(state: WorkflowState) -> Command:
    print("PREPARING OBJECTS ...")
    # Expect these lists from your YOLO step (aligned lengths)
    crops        = state["cropped_images"]       # List[np.ndarray BGR]
    boxes_abs    = state["bounding_boxes"]       # List[Tuple[int,int,int,int]]
    classes      = state["class_names"]          # List[str]
    confs        = state["confidences"]          # List[float]
    boxes_rel    = state["bboxes_rel"]           # List[Tuple[float,float,float,float]]
    size_wh_list = state["sizes_wh"]             # List[Tuple[int,int]] (usually same repeated)

    objects: List[EachObjectState] = []
    for i, (img, bb, cls, conf, bb_rel, wh) in enumerate(
        zip(crops, boxes_abs, classes, confs, boxes_rel, size_wh_list)
    ):
        objects.append({
            "cropped_image": img,
            "bbox_abs": bb,
            "bbox_rel": bb_rel,
            "class_name": cls,
            "confidence": conf,
            "image_size_wh": wh,
            "i": i,
            "img_meta": state["img_meta"],   # carry through file_hash, versions, etc.
        })
    return Command(
        goto=EMBED_OBJECTS_MAP,
        update={"objects": objects}
    )
