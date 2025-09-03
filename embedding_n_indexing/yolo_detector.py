# yolo_detector.py
from typing import List, Tuple, Optional
import numpy as np
import cv2
from ultralytics import YOLO
from PIL import Image

# Load once (change model path/variant as needed)
_MODEL = YOLO("yolov8n.pt")
_MODEL.to("cpu")  # or "cuda" if available

def _decode_image(image_bytes: bytes) -> np.ndarray:
    """Decode raw bytes to BGR image."""
    arr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Failed to decode image bytes.")
    return img

def _clamp_box(x1: int, y1: int, x2: int, y2: int, w: int, h: int) -> Tuple[int, int, int, int]:
    x1 = max(0, min(x1, w - 1))
    y1 = max(0, min(y1, h - 1))
    x2 = max(0, min(x2, w))
    y2 = max(0, min(y2, h))
    if x2 < x1: x1, x2 = x2, x1
    if y2 < y1: y1, y2 = y2, y1
    return x1, y1, x2, y2

def extract_bounding_boxes(
    image: Image,
    conf: float = 0.25,
    iou: float = 0.45,
    max_boxes: Optional[int] = None,
    classes: Optional[List[int]] = None,   # restrict to class IDs if desired
):
    """
    Returns:
      crops            : List[np.ndarray] BGR crops
      bbox_abs         : List[Tuple[int,int,int,int]]  (x1,y1,x2,y2)
      class_names      : List[str]
      confidences      : List[float]
      bbox_rel         : List[Tuple[float,float,float,float]]  (x1/W, y1/H, x2/W, y2/H)
      image_size_wh    : Tuple[int,int] (W,H)
    """
    H, W = image.size

    results = _MODEL(image)

    # Assuming we're processing a single image result
    result = results[0]

    crops, bbox_abs, class_names, confidences, bbox_rel = [], [], [], [], []

    # Iterate over each bounding box detected
    for i, box in enumerate(result.boxes):
        # Extract bounding box coordinates (YOLOv8 returns a tensor with shape [1,4])
        # The coordinates are in [x1, y1, x2, y2] format.
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        bbox_abs.append((x1, y1, x2, y2))
        bbox_rel.append((x1 / W, y1 / H, x2 / W, y2 / H))
        # Get class name
        class_id = int(box.cls[0].item())
        class_name = result.names[class_id]
        class_names.append(class_name)
        
        # Get confidence score
        confidence = float(box.conf[0].item())
        confidences.append(confidence)

        # Crop the image using the bounding box coordinates
        cropped_img = image.crop((x1, y1, x2, y2)).copy()
        # cropped_img.save(f"crop_{i}.png")
        crops.append(cropped_img)


    return crops, bbox_abs, class_names, confidences, bbox_rel, (W, H)


if __name__ == "__main__":
    image = Image.open("event_76.png").convert("RGB")
    extract_bounding_boxes(image)


