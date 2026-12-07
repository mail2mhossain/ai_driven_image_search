"""Run every single-pass model through spikes/target/release/same on one GPU provider and
print one line per model: CPU time, GPU time, agreement with the CPU output.
gpu_sweep.py <onnxruntime.dll> <dml|cuda> <models_dir>"""
import subprocess, sys
import onnxruntime as ort

dll, ep, root = sys.argv[1], sys.argv[2], sys.argv[3]
# model file, {symbolic or missing dimension name: value}; anything else symbolic becomes 1.
MODELS = [
    ("rfdetr-small/onnx/model.onnx", {"height": 512, "width": 512}),
    ("rfdetr-small/onnx/model_fp16.onnx", {"height": 512, "width": 512}),
    ("dinov2-base/onnx/model_fp16.onnx", {"height": 224, "width": 224}),
    ("siglip2-base/onnx/vision_model_fp16.onnx", {"height": 256, "width": 256}),
    ("siglip2-base/onnx/text_model_fp16.onnx", {"sequence_length": 64}),
    ("siglip2-so400m/onnx/vision_model_fp16.onnx", {"height": 256, "width": 256}),
    ("siglip2-so400m/onnx/text_model_fp16.onnx", {"sequence_length": 64}),
    ("bge-m3/onnx/model_fp16.onnx", {"sequence_length": 32}),
    ("florence2-base/onnx/vision_encoder_fp16.onnx", {"height": 768, "width": 768}),
    ("florence2-base/onnx/vision_encoder.onnx", {"height": 768, "width": 768}),
    ("florence2-base/onnx/encoder_model.onnx", {"encoder_sequence_length": 600}),
    ("gemma-3-4b-it/onnx/vision_encoder_q4f16.onnx", {"height": 896, "width": 896}),
    ("ocr/ppocrv5_mobile_det.onnx", {"__hw": (640, 960)}),
    ("ocr/easyocr_bengali.onnx", {"width": 512}),
    ("opus-mt-bn-en/onnx/encoder_model.onnx", {"sequence_length": 12, "encoder_sequence_length": 12}),
]
so = ort.SessionOptions()
so.log_severity_level = 3
for rel, dims in MODELS:
    path = f"{root}/{rel}"
    try:
        s = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    except Exception as e:
        print(f"{rel}: not loaded ({str(e)[:80]})")
        continue
    args = []
    for i in s.get_inputs():
        shape = []
        for k, d in enumerate(i.shape):
            if isinstance(d, int):
                shape.append(d)
            elif "__hw" in dims and k >= 2:
                shape.append(dims["__hw"][k - 2])
            else:
                shape.append(dims.get(d, 3 if "channel" in str(d) else 1))
        args += ["--in", f"{i.name}=" + ",".join(map(str, shape))]
    del s
    r = subprocess.run([__import__("os").path.abspath("spikes/target/release/same.exe"), dll, path, ep, *args, "--iters", "8"], capture_output=True, text=True, encoding="utf-8", errors="replace")
    line = [l for l in (r.stdout + r.stderr).splitlines() if "cosine" in l or "rror" in l]
    print(line[-1].replace(root + "/", "")[:230] if line else f"{rel}: no result, exit {r.returncode}: {(r.stdout + r.stderr)[-200:]}", flush=True)
