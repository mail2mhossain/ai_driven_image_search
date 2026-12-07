"""FTS5 on Bengali: does unicode61 keep vowel signs inside a word? Fix with the categories option."""
import sqlite3, sys
sys.stdout.reconfigure(encoding="utf-8")
docs = ["কাল সকালে নদীর ধারে", "কালো বিড়াল", "কুল গাছ", "সৈকতে সূর্যাস্ত", "ঢাকা বিশ্ববিদ্যালয়"]
con = sqlite3.connect(":memory:")
T = {"t_default": "unicode61", "t_marks": "unicode61 categories 'L* N* Co Mn Mc'", "t_trigram": "trigram"}
for k, t in T.items():
    con.execute(f'create virtual table {k} using fts5(body, tokenize="{t}")')
    con.executemany(f"insert into {k}(body) values (?)", [(d,) for d in docs])
for q in ["কাল", "কালো", "কিল", "কুল", "সৈকত", "সৈকতে", "বিশ্ব", "বিদ্যালয়", "নদী"]:
    out = []
    for k in T:
        for lab, ex in (("", f'"{q}"'), ("*", f'"{q}"*')):
            if k == "t_trigram" and lab: continue
            out.append(f"{k[2:]}{lab}={[r[0] for r in con.execute(f'select rowid from {k} where {k} match ?', (ex,))]}")
    print(q, " ", "  ".join(out))
