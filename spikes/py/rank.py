"""rank.py <image_dir> <text_dir>: for each text file q_<target>__<label>.json, the rank of image
i_<target>.json among all i_*.json by cosine (1 = best), its score and the best other score."""
import json, sys, glob, os
idir, tdir = sys.argv[1:3]
I = {os.path.basename(p)[2:-5]: json.load(open(p)) for p in sorted(glob.glob(os.path.join(idir, "i_*.json")))}
for p in sorted(glob.glob(os.path.join(tdir, "q_*.json"))):
    name = os.path.basename(p)[2:-5]; target, label = name.split("__")
    t = json.load(open(p))
    sc = sorted(((sum(a * b for a, b in zip(t, v)), k) for k, v in I.items()), reverse=True)
    rank = [k for _, k in sc].index(target) + 1
    mine = dict((k, s) for s, k in sc)[target]
    other = next(s for s, k in sc if k != target)
    print(f"{label:>8} {target:>11}  rank {rank:>2} of {len(I)}  score {mine:.3f}  best other {other:.3f} ({next(k for s,k in sc if k!=target)})")
