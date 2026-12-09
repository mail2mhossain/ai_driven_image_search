"""Count how many of the Bengali words on each photo the reader returned exactly.

    ocr_words.py <truth.tsv> <ocr output> [<ocr output> ...]

truth.tsv: file name, TAB, the words on the sign separated by spaces.
A word counts when it equals one of the reader's words after punctuation is removed.
"""
import collections, re, sys, unicodedata

norm = lambda s: unicodedata.normalize("NFC", s)
words = lambda s: [w for w in re.split(r"[\s|;:,.।!?()\[\]{}'\"_/&@]+", norm(s).replace("-", "")) if w]
truth = collections.OrderedDict()
for line in open(sys.argv[1], encoding="utf-8"):
    if line.strip():
        name, text = line.rstrip("\n").split("\t")
        truth[name] = norm(text).split()

for path in sys.argv[2:]:
    got, cur = collections.defaultdict(list), None
    for line in open(path, encoding="utf-8"):
        m = re.match(r"\S*?([^/\\]+\.jpg): \d+ regions", line)
        if m:
            cur = m.group(1)
        elif cur and line.startswith("    ["):
            got[cur] += words(line.split("]", 1)[1])
    total = hit = 0
    print(path)
    for name, want in truth.items():
        have = collections.Counter(got[name])
        ok = []
        for w in want:
            key = "".join(words(w))
            if have[key] > 0:
                have[key] -= 1
                ok.append(w)
        total += len(want); hit += len(ok)
        print("  %s %2d/%2d  missed: %s" % (name, len(ok), len(want), " ".join(w for w in want if w not in ok)))
    print("  all  %d/%d" % (hit, total))
