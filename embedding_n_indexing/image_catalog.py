import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from embedding_n_indexing.utility import find_project_root
class ImageCatalog:
    def __init__(
        self,
    ):
        """
        """
        self.db_path = None

        self._initialize_db()

    def _initialize_db(self):
        root = find_project_root(Path(__file__).resolve().parent)
        self.db_path = root / "data_folder" / "image_catalog.db"
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.db_path = str(self.db_path)

        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()

            cursor.execute("""
                CREATE TABLE IF NOT EXISTS image_catalog (
                file_hash     TEXT NOT NULL,
                phash_hex     TEXT NOT NULL,
                model_version TEXT NOT NULL,
                file_path     TEXT NOT NULL,
                width         INTEGER,
                height        INTEGER,
                indexed_at    TEXT NOT NULL,
                status        TEXT NOT NULL DEFAULT 'indexed',
                canonical_of  TEXT,
                notes         TEXT,
                PRIMARY KEY (file_hash, model_version)
                );""")

            cursor.execute("CREATE INDEX IF NOT EXISTS idx_image_catalog_phash ON image_catalog (phash_hex);")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_image_catalog_model ON image_catalog (model_version);")

    def catalog_is_indexed(self, file_hash: str, model_version: str) -> bool:
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cur = cursor.execute("SELECT 1 FROM image_catalog WHERE file_hash=? AND model_version=? LIMIT 1",
                        (file_hash, model_version))
            return cur.fetchone() is not None

    def catalog_insert(self, file_hash, phash_hex, model_version, file_path,
                   width=None, height=None, status="indexed", canonical_of=None, notes=None):
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("""INSERT OR REPLACE INTO image_catalog
                (file_hash, phash_hex, model_version, file_path, width, height, indexed_at, status, canonical_of, notes)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (file_hash, phash_hex, model_version, file_path, width, height,
                datetime.now(timezone.utc).isoformat(), status, canonical_of, notes))
          

    def catalog_find_candidates_by_model(self, model_version: str):
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            # Narrow by same model (fast), then compute Hamming in Python
            cur = cursor.execute("""SELECT file_hash, phash_hex FROM image_catalog
                         WHERE model_version=? AND status='indexed'""", (model_version,))
            return cur.fetchall()  # list of (file_hash, phash_hex)
   