from PIL import Image, ExifTags
from langgraph.types import Command
from langgraph.graph import END
from embedding_n_indexing.yolo_detector import extract_bounding_boxes
from embedding_n_indexing.work_flow_state import WorkflowState
from embedding_n_indexing.constants import FINALIZE_IMAGE

def detect_objects(state: WorkflowState) -> Command:
    print("DETECTING OBJECTS ...")
    image_bytes = Image.open(state["file_path"]).convert("RGB")
    
    cropped_images, bounding_boxes, class_names, confidences, bbox_rel, image_size_wh = extract_bounding_boxes(image_bytes)

    if bounding_boxes:
        return Command(
            update={
                "cropped_images": cropped_images,
                "bounding_boxes": bounding_boxes,
                "class_names": class_names,
                "confidences": confidences,
                "bbox_rel": bbox_rel,
                "image_size_wh": image_size_wh,
            }
        )
    else:
        return Command(
            goto=FINALIZE_IMAGE
        )