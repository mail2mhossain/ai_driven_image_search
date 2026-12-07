"""Write the Bengali model's character table from EasyOCR's config.py to a text file, without
running that file. ocr_chars.py <config.py> <out.txt>"""
import ast, sys

tree = ast.parse(open(sys.argv[1], encoding="utf-8").read())
found = None
for node in ast.walk(tree):
    if isinstance(node, ast.Dict):
        for k, v in zip(node.keys, node.values):
            if isinstance(k, ast.Constant) and k.value == "bengali_g1" and isinstance(v, ast.Dict):
                for k2, v2 in zip(v.keys, v.values):
                    if isinstance(k2, ast.Constant) and k2.value == "characters":
                        found = ast.literal_eval(v2)
print(len(found), "characters")
open(sys.argv[2], "w", encoding="utf-8", newline="").write(found)
