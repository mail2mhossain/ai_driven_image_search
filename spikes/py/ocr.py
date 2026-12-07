"""Phase 0 part B: Bengali + Latin text reading with two ONNX models on the CPU.
Detector: PP-OCRv5 mobile (DB). Recogniser: EasyOCR's first-generation Bengali model (CTC).
ocr.py <det.onnx> <rec.onnx> <chars.txt> <image> [image...]"""
import sys, time
import numpy as np
import onnxruntime as ort
from PIL import Image

# chars.txt comes from ocr_chars.py, code point by code point (Unicode normalisation would split
# three letters). Index 0 of the model's output is the CTC blank.
CHARS = open(sys.argv[3], encoding='utf-8').read()

def components(mask):
    """Boxes (x0, y0, x1, y1) of the connected regions of a small boolean map."""
    h, w = mask.shape
    seen = np.zeros_like(mask)
    out = []
    for y, x in zip(*np.nonzero(mask)):
        if seen[y, x]:
            continue
        stack, seen[y, x] = [(y, x)], True
        x0 = x1 = x; y0 = y1 = y; n = 0
        while stack:
            cy, cx = stack.pop(); n += 1
            x0, x1, y0, y1 = min(x0, cx), max(x1, cx), min(y0, cy), max(y1, cy)
            for ny, nx in ((cy + 1, cx), (cy - 1, cx), (cy, cx + 1), (cy, cx - 1)):
                if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True; stack.append((ny, nx))
        out.append((x0, y0, x1 + 1, y1 + 1, n))
    return out

def detect(det, img):
    w, h = img.size
    s = min(1.0, 960 / max(w, h))
    nw, nh = max(32, round(w * s / 32) * 32), max(32, round(h * s / 32) * 32)
    a = np.asarray(img.resize((nw, nh), Image.BILINEAR), dtype=np.float32)[:, :, ::-1] / 255.0   # BGR
    a = (a - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    prob = det.run(None, {det.get_inputs()[0].name: a.transpose(2, 0, 1)[None].astype(np.float32)})[0][0, 0]
    boxes = []
    for x0, y0, x1, y1, n in components(prob > 0.3):
        bw, bh = x1 - x0, y1 - y0
        if n < 20 or prob[y0:y1, x0:x1].mean() < 0.5:
            continue
        d = bw * bh * 1.5 / (2 * (bw + bh))          # DB "unclip": the map is the shrunk text region
        boxes.append((max(0, (x0 - d) * w / nw), max(0, (y0 - d) * h / nh), min(w, (x1 + d) * w / nw), min(h, (y1 + d) * h / nh)))
    return sorted(boxes, key=lambda b: (round(b[1] / 20), b[0]))

def read(rec, crop):
    g = crop.convert("L")
    nw = max(16, round(g.width * 64 / g.height))
    a = (np.asarray(g.resize((nw, 64), Image.BICUBIC), dtype=np.float32) / 255.0 - 0.5) / 0.5
    p = rec.run(None, {"input": a[None, None]})[0][0]
    ids = p.argmax(-1)
    return "".join(CHARS[i - 1] for k, i in enumerate(ids) if i != 0 and (k == 0 or i != ids[k - 1]))

assert len(CHARS) == 169, len(CHARS)
o = ort.SessionOptions(); o.intra_op_num_threads = 4
det = ort.InferenceSession(sys.argv[1], o, providers=["CPUExecutionProvider"])
rec = ort.InferenceSession(sys.argv[2], o, providers=["CPUExecutionProvider"])
for f in sys.argv[4:]:
    img = Image.open(f).convert("RGB")
    t = time.time(); boxes = detect(det, img); td = time.time() - t
    t = time.time(); lines = [read(rec, img.crop(tuple(map(int, b)))) for b in boxes]; tr = time.time() - t
    print(f"{f}: {len(boxes)} regions, detect {td*1e3:.0f} ms, read {tr*1e3:.0f} ms")
    for b, l in zip(boxes, lines):
        print("   ", [int(v) for v in b], l)
