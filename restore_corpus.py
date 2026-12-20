"""Restore the bundled public corpus once, without replacing an existing database."""
from pathlib import Path
from contextlib import closing
import gzip
import hashlib
import json
import os
import sqlite3
import tempfile

ROOT = Path(__file__).resolve().parent
CORPUS = ROOT / "corpus"
TARGETS = {
    "spectra": ROOT / "Scientific_PDF_Cleaner_v2.1.3_Source/data/retrieval/spectra.sqlite",
    "scientific_rag": ROOT / "Scientific_PDF_Cleaner_v2.1.3_Source/data/retrieval/scientific_rag.sqlite",
    "current_candidate": ROOT / "纳米文献知识图谱/data/current_candidate.sqlite",
}

def restore(name, path, spec):
    if path.exists():
        print("Using existing database:", path.name)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    temp = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    tmp = Path(temp.name)
    try:
        with temp:
            for part in spec["parts"]:
                data = (CORPUS / part["name"]).read_bytes()
                if hashlib.sha256(data).hexdigest() != part["sha256"]:
                    raise ValueError("Corrupt download: " + part["name"])
                block = gzip.decompress(data)
                digest.update(block)
                temp.write(block)
        if digest.hexdigest() != spec["sha256"] or tmp.stat().st_size != spec["size"]:
            raise ValueError("Incorrect database checksum: " + name)
        with closing(sqlite3.connect(tmp.as_uri()+"?mode=ro&immutable=1", uri=True)) as db:
            if db.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
                raise ValueError("SQLite integrity check failed: " + name)
        if os.name == "nt":
            tmp.rename(path)
        else:
            os.link(tmp, path)
        print("Restored:", path.name)
    finally:
        tmp.unlink(missing_ok=True)

if __name__ == "__main__":
    manifest = json.loads((CORPUS / "manifest.json").read_text(encoding="utf-8"))
    for key, dest in TARGETS.items():
        restore(key, dest, manifest[key])
