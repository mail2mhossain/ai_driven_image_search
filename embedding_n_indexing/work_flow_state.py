import operator
from typing import TypedDict, List, Optional, Dict, Any, Tuple
from typing import Annotated, List, TypedDict
import numpy as np
from PIL import Image

class ImgMeta(TypedDict, total=False):
    file_path: str
    file_hash: str
    phash: str
    width: int
    height: int
    exif: Dict[str, Any]
    pipeline_version: str
  
class EachObjectState(TypedDict, total=False):
    cropped_image: np.ndarray         # HxWx3 BGR (OpenCV)
    bbox_abs: Tuple[int,int,int,int]  # (x1,y1,x2,y2)
    bbox_rel: Tuple[float,float,float,float]
    class_name: str
    confidence: float
    image_size_wh: Tuple[int,int]     # (W,H)
    i: int
    img_meta: ImgMeta 


class WorkflowState(TypedDict, total=False):
    # inputs
    file_path: str
    img_meta: ImgMeta
    collect_exif: bool
    cropped_images: List[Image]
    bounding_boxes: List[Tuple[int,int,int,int]]
    class_names: List[str]
    confidences: List[float]
    bbox_rel: List[Tuple[float,float,float,float]]
    image_size_wh: Tuple[int,int]

    object_results: Annotated[list[str], operator.add]




    