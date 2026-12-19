"""Run source tests without loading a working database or personal .env."""
from pathlib import Path
import argparse
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
APP = "Scientific_PDF_Cleaner_v2.1.3_Source"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", action="store_true", help="Check bundled corpus in a new directory")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="nano-check-") as directory:
        root = Path(directory)
        project = root / APP
        for component in ("src", "tests", "config"):
            shutil.copytree(ROOT / APP / component, project / component,
                            ignore=shutil.ignore_patterns("__pycache__", "*.egg-info", ".env*", "verified_identities.json"))
        env = dict(os.environ, PYTHONPATH=str(project / "src"), PYTHONUTF8="1", HF_HUB_OFFLINE="1")
        for key in tuple(env):
            if key.startswith(("DEEPSEEK_", "DASHSCOPE_", "BAILIAN_", "GRAPHRAG_")):
                env.pop(key)
        subprocess.run([sys.executable, "-m", "pytest", "-q", "--tb=short", "tests"],
                       cwd=project, env=env, check=True)
        if args.corpus:
            import restore_corpus as public
            import json
            from contextlib import closing
            import sqlite3
            manifest = json.loads((public.CORPUS / "manifest.json").read_text(encoding="utf-8"))
            for name in public.TARGETS:
                dest = root / (name + ".sqlite")
                public.restore(name, dest, manifest[name])
                with closing(sqlite3.connect(dest.as_uri()+"?mode=ro", uri=True)) as db:
                    tables = ("documents", "chunks", "chunks_fts", "embeddings") if name=="scientific_rag" else ("nk_graph_node", "nk_evidence_ref")
                    counts = [db.execute("SELECT count(*) FROM "+table).fetchone()[0] for table in tables]
                    if not all(counts) or (name=="scientific_rag" and
                            (len(set(counts[1:])) != 1 or db.execute("SELECT 1 FROM query_logs LIMIT 1").fetchone())):
                        raise ValueError("Empty or inconsistent corpus, or query logs found")
                    print(dict(zip(tables, counts)))


if __name__ == "__main__":
    main()
