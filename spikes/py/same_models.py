"""Run two decoders with the same inputs on the CPU and compare every output: checks that a
rewritten model computes what the original does.
same_models.py <a.onnx> <b.onnx> <seq> <past> [<seq> <past> ...]"""
import sys
import numpy as np
import onnxruntime as ort

NP = {"tensor(float)": np.float32, "tensor(float16)": np.float16, "tensor(int64)": np.int64}
so = ort.SessionOptions()
so.log_severity_level = 3
sa = ort.InferenceSession(sys.argv[1], so, providers=["CPUExecutionProvider"])
sb = ort.InferenceSession(sys.argv[2], so, providers=["CPUExecutionProvider"])
rest = list(map(int, sys.argv[3:]))
for seq, past in zip(rest[::2], rest[1::2]):
    sym = {"batch_size": 1, "sequence_length": seq, "past_sequence_length": past, "total_sequence_length": seq + past}
    rng = np.random.default_rng(7)
    feed = {}
    for i in sa.get_inputs():
        shape = [d if isinstance(d, int) else sym.get(d, 1) for d in i.shape]
        t = NP[i.type]
        feed[i.name] = np.ones(shape, t) if t is np.int64 else rng.uniform(-1, 1, shape).astype(t)
    a, b = sa.run(None, feed), sb.run(None, feed)
    worst = (1.0, "")
    for o, x, y in zip(sa.get_outputs(), a, b):
        x, y = x.astype(np.float64).ravel(), y.astype(np.float64).ravel()
        cos = float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-30)) if x.size else 1.0
        if x.shape != y.shape:
            cos = -1.0
        worst = min(worst, (cos, o.name))
    x, y = a[0].ravel(), b[0].ravel()
    print(f"seq {seq} past {past}: logits largest difference {np.abs(x.astype(np.float64) - y).max():.5f} (largest value {np.abs(x).max():.2f}); "
          f"lowest cosine over {len(a)} outputs {worst[0]:.6f} at {worst[1]}", flush=True)
