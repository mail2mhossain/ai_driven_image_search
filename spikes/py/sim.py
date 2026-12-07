"""sim.py <out_dir> <img_prefix> <txt_prefix>: text-to-image cosine table from probe JSON files."""
import json, sys, glob, os
d, ip, tp = sys.argv[1:4]
imgs = sorted(glob.glob(os.path.join(d, ip + "*.json")))
txts = sorted(glob.glob(os.path.join(d, tp + "*.json")))
I = {os.path.basename(p)[len(ip):-5]: json.load(open(p)) for p in imgs}
print(" " * 8 + " ".join(f"{k[:10]:>10}" for k in I))
for p in txts:
    t = json.load(open(p))
    row = [sum(a * b for a, b in zip(t, v)) for v in I.values()]
    best = max(range(len(row)), key=row.__getitem__)
    print(f"{os.path.basename(p)[len(tp):-5]:>8} " + " ".join(f"{x:>10.4f}" for x in row) + f"   best={list(I)[best]}")
