import os
import hashlib
from embedding_n_indexing.generate_workflow import embed_n_index_workflow
from embedding_n_indexing.work_flow_state import WorkflowState
from embedding_n_indexing.utility import read_image_bytes, compute_sha256
from embedding_n_indexing.phash_computer import compute_phash


graph = embed_n_index_workflow()

def process_images(folder_path):
    # list all image file from folder_path rtecursively from sub-folder too
    for root, dirs, files in os.walk(folder_path):
        for file in files:
            if file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.webp')):
                file_path = os.path.join(root, file)
                process_image(file_path)

def process_image(file_path):
    image_bytes = read_image_bytes(file_path)
    file_hash = compute_sha256(image_bytes)
    phash = compute_phash(image_bytes)
    image_model_version = "dinov2-giant@1.0.0"
    text_model_version ="bge-large-en-v1.5@1.0.0"
    caption_model_version = "moondream2@2.1.0"
    detect_model_version="yolov8x@0.3.2"
    collect_exif=True

    # For whole image items:
    pipeline_version = hashlib.sha256(f"img={image_model_version};txt={text_model_version};cap={caption_model_version}".encode("utf-8")).hexdigest()
    # For object items (example):
    pipeline_version = hashlib.sha256(f"img={image_model_version};txt={text_model_version};cap={caption_model_version};det={detect_model_version}".encode("utf-8")).hexdigest()

    state = WorkflowState(
    file_path=file_path,
    collect_exif=collect_exif,
    img_meta={
        "file_path": file_path,
        "file_hash": file_hash,
        "phash": phash,
        "pipeline_version": pipeline_version,
        "caption_model_version": caption_model_version,
    })
    graph.invoke(state)