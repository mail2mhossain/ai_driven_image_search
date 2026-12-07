"""FTS5 on Bengali words: unicode61 (default and with marks kept) against trigram."""
import sqlite3, sys
sys.stdout.reconfigure(encoding="utf-8")
docs = ["কক্সবাজার সমুদ্র সৈকতে সূর্যাস্ত", "ঢাকা বিশ্ববিদ্যালয়ের কার্জন হল", "বিয়ের অনুষ্ঠানে লাল শাড়ি পরা কনে",
        "পহেলা বৈশাখ ১৪৩১ মঙ্গল শোভাযাত্রা", "Cox's Bazar sunset 2024", "রিকশায় বসা দুই বন্ধু", "কাল সকালে নদীর ধারে", "কালো বিড়াল"]
queries = ["সৈকত", "সৈকতে", "বিশ্ববিদ্যালয়", "শাড়ি", "১৪৩১", "কাল", "কালো", "বিড়াল", "বিয়ে", "sunset", "রিকশা", "নদী"]
con = sqlite3.connect(":memory:")
print("sqlite", sqlite3.sqlite_version)
toks = {"unicode61": "unicode61", "unicode61 remove_diacritics 0": "unicode61 remove_diacritics 0", "trigram": "trigram"}
for name, t in toks.items():
    con.execute(f"create virtual table t{len(name)} using fts5(body, tokenize=\"{t}\")")
    con.executemany(f"insert into t{len(name)}(body) values (?)", [(d,) for d in docs])
for q in queries:
    print(f"\nquery {q}")
    for name in toks:
        for label, expr in (("exact ", f'"{q}"'), ("prefix", f'"{q}"*')):
            if name == "trigram" and label == "prefix": continue
            try:
                rows = [r[0] for r in con.execute(f"select rowid from t{len(name)} where t{len(name)} match ?", (expr,))]
            except Exception as ex:
                rows = f"error {ex}"
            print(f"  {name:32} {label} -> {rows}")
