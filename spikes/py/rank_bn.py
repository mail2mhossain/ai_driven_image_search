"""Does the English version of a Bengali query find the photo better than the Bengali query?

rank_bn.py <image_dir> <siglip_text.onnx> <tokenizer.json> <queries.tsv> name=<file> [name=<file> ...]

queries.tsv: target image(s), comma separated <TAB> English query <TAB> Bengali query.
Each name=<file> is one translation per line, in the same order (for example opus=..., gemma=...).
image_dir holds i_<image>.json vectors (unit length) from the SigLIP 2 image encoder.

For every query the rank of the best target image is printed for: the English query, the
Bengali query, each translation alone, and each translation searched beside the Bengali
query, joined in two ways: "bn+x" by reciprocal rank fusion of the two rankings (as the
app's WeightedRrf does) and "bn|x" by taking the higher of the two scores for each photo.
With STRIP=1 in the environment a final full stop is removed from every translation."""
import glob, json, os, sys
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

idir, model, tokp, tsv = sys.argv[1:5]
trs = dict(a.split("=", 1) for a in sys.argv[5:])
names = sorted(os.path.basename(p)[2:-5] for p in glob.glob(os.path.join(idir, "i_*.json")))
I = np.array([json.load(open(os.path.join(idir, f"i_{n}.json"))) for n in names], dtype=np.float32)
rows = [l.rstrip("\n").split("\t") for l in open(tsv, encoding="utf-8") if l.strip()]
strip = (lambda x: x.rstrip(" .")) if os.environ.get("STRIP") else (lambda x: x)
tr = {k: [strip(l.strip()) for l in open(v, encoding="utf-8") if l.strip()] for k, v in trs.items()}
for k, v in tr.items():
    assert len(v) == len(rows), f"{k}: {len(v)} lines for {len(rows)} queries"
tok = Tokenizer.from_file(tokp)
so = ort.SessionOptions(); so.intra_op_num_threads = 4
sess = ort.InferenceSession(model, so, providers=["CPUExecutionProvider"])
ins = [i.name for i in sess.get_inputs()]


def embed(text):
    ids = tok.encode(text.lower()).ids[:64]
    n = len(ids); ids = ids + [0] * (64 - n)
    feed = {"input_ids": np.array([ids], dtype=np.int64)}
    if "attention_mask" in ins:
        feed["attention_mask"] = np.array([[1] * n + [0] * (64 - n)], dtype=np.int64)
    v = sess.run(["pooler_output"], feed)[0][0].astype(np.float32)
    return v / np.linalg.norm(v)


def ranks(score):  # rank of every image, 1 = best
    order = np.argsort(-score); r = np.empty(len(score), dtype=int); r[order] = np.arange(1, len(score) + 1)
    return r


def rrf(a, b, k=60):
    return ranks(1.0 / (k + ranks(a)) + 1.0 / (k + ranks(b)))


if len(sys.argv) > 5 and os.environ.get("CHECK"):
    ref = np.array(json.load(open(os.environ["CHECK"])), dtype=np.float32)
    print("check against stored vector: cosine", float(embed("a woman sitting on a rooftop") @ ref))
cols = ["en", "bn"] + list(tr) + [f"bn+{k}" for k in tr] + [f"bn|{k}" for k in tr]
out = {c: [] for c in cols}
print("\t".join(cols) + "\ttarget\tBengali | " + " | ".join(tr))
for qi, (targets, en, bn) in enumerate(rows):
    t = [names.index(x) for x in targets.split(",")]
    s_bn = I @ embed(bn)
    res = {"en": ranks(I @ embed(en)), "bn": ranks(s_bn)}
    for k in tr:
        s = I @ embed(tr[k][qi])
        res[k] = ranks(s); res[f"bn+{k}"] = rrf(s_bn, s); res[f"bn|{k}"] = ranks(np.maximum(s_bn, s))
    best = {c: int(min(res[c][t])) for c in cols}
    for c in cols:
        out[c].append(best[c])
    print("\t".join(str(best[c]) for c in cols) + f"\t{targets.split(',')[0]}\t{bn} | " + " | ".join(tr[k][qi] for k in tr))
n = len(rows)
print()
for label, f in (("top result", lambda r: r == 1), ("in top 3", lambda r: r <= 3), ("in top 5", lambda r: r <= 5)):
    print(f"{label:>10}: " + "  ".join(f"{c} {sum(map(f, out[c]))}/{n}" for c in cols))
print(f"{'mean rank':>10}: " + "  ".join(f"{c} {np.mean(out[c]):.2f}" for c in cols))
