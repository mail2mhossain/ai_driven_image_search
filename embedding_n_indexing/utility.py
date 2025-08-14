import hashlib
from pathlib import Path

def find_project_root(start: Path) -> Path:
    """
    Heuristic: look upward for a folder that contains 'data_folder'.
    If not found, fallback to start.
    """
    cur = start.resolve()
    for _ in range(6):  # don't walk forever
        if (cur / "data_folder").exists():
            return cur
        if cur.parent == cur:
            break
        cur = cur.parent
    return start.resolve()


def read_image_bytes(path: str) -> bytes:
    with open(path, "rb") as f:
        return f.read()

def compute_sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()

