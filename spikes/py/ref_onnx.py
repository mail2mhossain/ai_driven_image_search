"""Reference embedding using the model's own Hugging Face image processor (PIL) and
onnxruntime on the CPU. Checks the Rust preprocessing, not the ONNX export itself.
python ref_onnx.py <model_dir> <onnx file> <image> <out.json> [output-name-part]"""
import json, sys
import numpy as np, onnxruntime as ort
from PIL import Image
from transformers import AutoImageProcessor

model_dir, onnx_file, image_path, out_path = sys.argv[1:5]
want = sys.argv[5] if len(sys.argv) > 5 else ""
proc = AutoImageProcessor.from_pretrained(model_dir)
px = proc(images=Image.open(image_path).convert("RGB"), return_tensors="np")["pixel_values"].astype(np.float32)
s = ort.InferenceSession(onnx_file, providers=["CPUExecutionProvider"])
names = [o.name for o in s.get_outputs()]
name = next((n for n in names if want and want in n), names[0])
out = s.run([name], {s.get_inputs()[0].name: px})[0]
emb = out[0, 0] if out.ndim == 3 else out[0]
emb = emb / np.linalg.norm(emb)
json.dump(emb.tolist(), open(out_path, "w"))
print(type(proc).__name__, "pixels", px.shape, "output", name, out.shape, "first 4", emb[:4].tolist())
