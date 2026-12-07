"""ref_tok.py <model_dir> <text>...: reference token ids from the Hugging Face tokenizer."""
import sys
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(sys.argv[1])
for t in sys.argv[2:]:
    ids = tok(t.lower(), padding="max_length", max_length=64, truncation=True)["input_ids"]
    n = len([i for i in ids if i != 0])
    print(n, ids[:n])
