import io
from functools import lru_cache
from typing import Tuple
import numpy as np
from PIL import Image, ImageOps


def hamming_distance_hex(h1: str, h2: str) -> int:
    """64-bit hex -> Hamming distance."""
    return int(bin(int(h1, 16) ^ int(h2, 16)).count("1"))

    
def phash_lookup_similar(phash: str, max_distance: int = 3):
    """
    Return list of near-duplicate entries within Hamming distance <= max_distance.
    Each entry: {"file_hash": ..., "model_version": ...}
    """
    hits = []
    for p, entries in _PHASH_CATALOG.items():
        if hamming_distance_hex(phash, p) <= max_distance:
            hits.extend(entries)
    return hits

def compute_phash(b: bytes) -> str:
    """
    Compute a 64-bit perceptual hash (pHash) as a 16-char lowercase hex string.
    Algorithm: 32x32 grayscale -> 2D DCT -> 8x8 low-frequency block.
    Threshold by median of the 8x8 block excluding the DC term.
    """
    # 1) Decode, fix EXIF orientation, handle alpha, grayscale, resize to 32x32
    try:
        with Image.open(io.BytesIO(b)) as im:
            im = ImageOps.exif_transpose(im)
            if im.mode in ("RGBA", "LA"):
                # Composite on white to preserve appearance
                bg = Image.new("RGB", im.size, (255, 255, 255))
                bg.paste(im, mask=im.getchannel("A"))
                im = bg
            im = im.convert("L")
            try:
                im = im.resize((32, 32), Image.Resampling.LANCZOS)
            except AttributeError:
                im = im.resize((32, 32), Image.ANTIALIAS)
    except Exception as e:
        raise ValueError(f"Invalid image bytes: {e}")

    arr = np.asarray(im, dtype=np.float32)

    # 2) 2D DCT (type-II, orthonormal)
    D = _dct_matrix(32)
    dct = D @ arr @ D.T

    # 3) Take the top-left 8x8 (including DC at [0,0])
    block = dct[:8, :8]

    # 4) Median of AC coefficients only (exclude DC)
    ac = block.flatten()
    ac = np.concatenate([ac[:1], ac[1:]])  # same array; just being explicit
    ac_no_dc = ac[1:]  # drop DC term
    med = np.median(ac_no_dc)

    # 5) Build 64-bit hash: compare each of the 64 coeffs to median
    #    (DC compared as well; median was computed without it)
    bits = (block.flatten() >= med).astype(np.uint8)

    h = 0
    for bit in bits:
        h = (h << 1) | int(bit)

    return f"{h:016x}"

@lru_cache(maxsize=None)
def _dct_matrix(n: int) -> np.ndarray:
    # Orthonormal DCT-II basis (float32 throughout)
    k = np.arange(n, dtype=np.float32)[:, None]   # rows (k)
    j = np.arange(n, dtype=np.float32)[None, :]   # cols (n)
    D = np.cos((np.pi / n) * (j + 0.5) * k).astype(np.float32)

    alpha = np.full((n, 1), np.sqrt(2.0 / n, dtype=np.float32), dtype=np.float32)
    alpha[0, 0] = 1.0 / np.sqrt(n, dtype=np.float32)
    D = alpha * D

    # Protect cached matrix from accidental writes
    D.setflags(write=False)
    return D
