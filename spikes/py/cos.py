"""Cosine similarity and largest difference between embedding files (JSON lists).
python cos.py a.json b.json [c.json ...]   -> compares every file with the first."""
import json, math, sys

def load(p):
    return json.load(open(p))

a = load(sys.argv[1])
na = math.sqrt(sum(x * x for x in a))
for p in sys.argv[2:]:
    b = load(p)
    if len(a) != len(b):
        print(f"{p}: length {len(b)} != {len(a)}")
        continue
    nb = math.sqrt(sum(x * x for x in b))
    cos = sum(x * y for x, y in zip(a, b)) / (na * nb)
    md = max(abs(x - y) for x, y in zip(a, b))
    print(f"{p}: cosine {cos:.6f}  max abs diff {md:.5f}")
