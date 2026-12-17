from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from chiral_rag.retrieval_store import connect_retrieval, retrieval_status


class ConcurrentOpenTest(unittest.TestCase):
    def test_cold_open_then_read_during_write(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "cold.sqlite"

            def read(_):
                db = connect_retrieval(path)
                try:
                    return retrieval_status(db)["chunk_count"]
                finally:
                    db.close()

            with ThreadPoolExecutor(max_workers=8) as pool:
                self.assertEqual(list(pool.map(read, range(24))), [0] * 24)
                writer = connect_retrieval(path)
                try:
                    writer.execute("BEGIN IMMEDIATE")
                    self.assertEqual(pool.submit(read, 0).result(timeout=5), 0)
                finally:
                    writer.close()
