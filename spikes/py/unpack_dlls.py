"""Copy every .dll out of the given zip archives into one folder (flat).
unpack_dlls.py <out_dir> <archive.zip> [archive.zip ...]"""
import os, sys, zipfile

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
for path in sys.argv[2:]:
    with zipfile.ZipFile(path) as z:
        for info in z.infolist():
            name = os.path.basename(info.filename)
            if name.lower().endswith(".dll"):
                with z.open(info) as src, open(os.path.join(out, name), "wb") as dst:
                    while chunk := src.read(1 << 20):
                        dst.write(chunk)
                print(f"{info.file_size:>12}  {name}")
