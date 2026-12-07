"""Reference embedding for a vision encoder, from the original PyTorch model
and its own image processor. Development tool only; nothing here ships.

python ref_vision.py dinov2 <image> <out.json>
python ref_vision.py siglip2-so400m <image> <out.json>
python ref_vision.py siglip2-base <image> <out.json>
"""
import json, sys
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel

kind, image_path, out_path = sys.argv[1:4]
repo = {
    "dinov2": "facebook/dinov2-base",
    "siglip2-so400m": "google/siglip2-so400m-patch16-256",
    "siglip2-base": "google/siglip2-base-patch16-256",
}[kind]

img = Image.open(image_path).convert("RGB")
proc = AutoImageProcessor.from_pretrained(repo)
model = AutoModel.from_pretrained(repo).eval()
inputs = proc(images=img, return_tensors="pt")
with torch.no_grad():
    if kind == "dinov2":
        emb = model(**inputs).last_hidden_state[0, 0]          # CLS token
    else:
        emb = model.get_image_features(**inputs)[0]
emb = torch.nn.functional.normalize(emb, dim=0)
json.dump(emb.tolist(), open(out_path, "w"))
print(repo, "pixel_values", tuple(inputs["pixel_values"].shape), "dim", emb.numel(), "first 4", emb[:4].tolist())
# Also save the processor's pixel tensor, to compare preprocessing alone.
json.dump(inputs["pixel_values"][0].flatten().tolist(), open(out_path + ".pixels.json", "w"))
