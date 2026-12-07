"""Compare the export's tokenizer.json (with NFKC in place of its empty normaliser) with the
original Marian tokenizer: source.spm pieces looked up in vocab.json.
mt_tok.py <model_dir> <queries.txt>"""
import json, sys
import sentencepiece as spm
from tokenizers import Tokenizer

d = sys.argv[1]
tj = json.load(open(f"{d}/tokenizer.json", encoding="utf-8"))
tj["normalizer"] = {"type": "NFKC"}
tok = Tokenizer.from_str(json.dumps(tj))
sp = spm.SentencePieceProcessor(model_file=f"{d}/ref/source.spm")
vocab = json.load(open(f"{d}/ref/vocab.json", encoding="utf-8"))
same = 0
lines = [l.strip() for l in open(sys.argv[2], encoding="utf-8") if l.strip()]
for l in lines:
    ref = [vocab.get(p, vocab["<unk>"]) for p in sp.encode(l, out_type=str)] + [0]
    got = tok.encode(l).ids
    same += ref == got
    if ref != got:
        print("DIFF", l, "\n  ref", ref, sp.encode(l, out_type=str), "\n  got", got, tok.encode(l).tokens)
print(f"{same} of {len(lines)} identical")
