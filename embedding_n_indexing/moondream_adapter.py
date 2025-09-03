import torch
import cv2
import numpy as np 
from transformers import AutoTokenizer, TextIteratorStreamer, AutoModelForCausalLM
from PIL import Image


model = AutoModelForCausalLM.from_pretrained(
    "vikhyatk/moondream2",
    revision="2025-01-09",
    trust_remote_code=True,
    # comment to run on CPU.
    device_map={"": "cuda"}
)

def detect_object(image_bytes, query):
    # image = Image.open(image_path)
    results = model.detect(image_bytes, query)
    objects = results["objects"]
    return objects

def get_caption(image_bytes):
    # image = Image.open(image_path)
    results = model.caption(image_bytes)
    caption = results["caption"]
    return caption


if __name__ == "__main__":
    image_file = "event_76.png"
    image = Image.open(image_file)
    print(get_caption(image))
