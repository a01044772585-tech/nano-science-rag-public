from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

try:
    from reportlab.lib.pagesizes import letter
    from reportlab.pdfgen import canvas
except ImportError:  # reportlab is only used to generate the HTTP test fixture.
    canvas = None

from chiral_rag import webapp
from chiral_rag.retrieval_store import connect_retrieval


@unittest.skipIf(canvas is None, "reportlab not installed; skipping generated-PDF web test")
class WebAppTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        webapp.PROJECT_ROOT = root
        webapp.DATA_ROOT = root / "data"
        webapp.PDF_ROOT = webapp.DATA_ROOT / "pdfs"
        webapp.PARSED_ROOT = webapp.DATA_ROOT / "parsed"
        webapp.REPORT_ROOT = webapp.DATA_ROOT / "reports"
        webapp.DB_PATH = webapp.DATA_ROOT / "rag.db"
        for folder in (webapp.PDF_ROOT, webapp.PARSED_ROOT, webapp.REPORT_ROOT):
            folder.mkdir(parents=True, exist_ok=True)
        self.pdf = root / "fixture.pdf"
        self._make_pdf(self.pdf)
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), webapp.RAGRequestHandler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.server.server_port}"

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=3)
        self.temp.cleanup()

    @staticmethod
    def _make_pdf(path: Path) -> None:
        pdf = canvas.Canvas(str(path), pagesize=letter)
        y = 750
        lines = [
            ("Synthetic Chiral Gold Study", 16),
            ("Alice Author and Bob Author", 10),
            ("Department of Materials, Example University", 9),
            ("alice@example.edu", 9),
            ("Abstract", 13),
            ("We investigate chiral gold assemblies using circular dichroism spectroscopy.", 10),
            ("1. Introduction", 13),
            ("Chiral gold nanorods show orientation-sensitive optical responses [12].", 10),
            ("2. Results and Discussion", 13),
            ("The maximum dissymmetry factor was 0.021 at 708 nm.", 10),
            ("This result is attributed to orientation-dependent plasmonic coupling.", 10),
            ("References", 13),
            ("[12] A. Author, Journal 2023, 1, 1.", 9),
        ]
        for line, size in lines:
            pdf.setFont("Helvetica-Bold" if size >= 13 else "Helvetica", size)
            pdf.drawString(55, y, line)
            y -= 27 if size >= 13 else 20
        pdf.save()

    def _request(self, path: str, body: bytes | None = None, headers: dict | None = None) -> tuple[int, bytes]:
        request = urllib.request.Request(self.base + path, data=body, headers=headers or {})
        with urllib.request.urlopen(request, timeout=30) as response:
            return response.status, response.read()

    def test_current_pages_import_and_search_contracts(self) -> None:
        from unittest.mock import patch
        for path in ("/", "/retrieval"):
            status, home = self._request(path)
            self.assertEqual(status, 200)
            self.assertIn("纳米科学RAG".encode(), home)
            self.assertIn(b'id="query"', home)
            self.assertIn(b"workbench-ui.js", home)
        self.assertIn(b'id="stats"', self._request("/database")[1])
        with patch.object(webapp, "_load_models", return_value=(None, None)) as load:
            self.assertTrue(json.loads(self._request("/api/model-ready")[1])["ready"])
            load.assert_called_once_with("hybrid_rrf_rerank")
        pdf = self.pdf.read_bytes()
        with patch.object(webapp, "_start_import", return_value={"status":"queued"}) as start:
            status, raw = self._request("/api/import-pdf", pdf,
                {"X-Filename":"fixture.pdf", "Content-Type":"application/pdf"})
            self.assertEqual(status, 202)
            start.assert_called_once_with("fixture.pdf", pdf)
            self.assertEqual(json.loads(raw)["status"], "queued")
        query = "What was the maximum dissymmetry factor and wavelength?"
        evidence = {"results":[{"text_clean":"0.021 at 708 nm"}]}
        panel = {"spectra":[{"id":"fixture","readings":["708 nm"]}]}
        with patch.object(webapp, "numerical_spectra", return_value=(panel, [])) as numeric, patch.object(webapp, "_retrieve_report", return_value=evidence) as retrieve:
            status, raw = self._request("/api/search", json.dumps(
                {"query":query, "top_k":3}).encode(), {"Content-Type":"application/json"})
            self.assertEqual(status, 200)
            retrieve.assert_called_once_with(query, "hybrid_rrf_rerank", 3, doi_filter="")
            numeric.assert_called_once_with(query, evidence["results"], "")
            self.assertEqual(json.loads(raw), {**evidence, **panel})

    def test_generation_config_exposes_safe_nano_prompt(self) -> None:
        status, raw = self._request("/api/generation-config")
        config = json.loads(raw)
        self.assertEqual(status, 200)
        self.assertEqual(config["prompt_id"], "nano-rag-human-v0.3")
        self.assertIn("prompt_manifest", config)


class DocumentPairApiTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        webapp.DB_PATH = root / "retrieval.sqlite"
        connection = connect_retrieval(webapp.DB_PATH)
        try:
            with connection:
                connection.executemany(
                    """INSERT INTO documents(
                    document_id, title, doi, context_id, document_role, context_title,
                    source_pdf, source_hash, stage1_folder, pipeline_version,
                    chunk_schema_version, imported_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    [
                        (
                            "main-api", "Main API Paper", "10.1000/api", "doi:10.1000/api",
                            "main", "Main API Paper", "main.pdf", "main-hash", "main-folder",
                            "3.2.0", "v2", "now",
                        ),
                        (
                            "si-api", "Unknown Supplement", None, "document:si-api",
                            "supplementary", "Unknown Supplement", "si.pdf", "si-hash", "si-folder",
                            "3.2.0", "v2", "now",
                        ),
                    ],
                )
        finally:
            connection.close()
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), webapp.RAGRequestHandler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.server.server_port}"

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=3)
        self.temp.cleanup()

    def _json_request(self, path: str, payload: dict | None = None) -> tuple[int, dict]:
        body = None if payload is None else json.dumps(payload).encode("utf-8")
        headers = {} if body is None else {"Content-Type": "application/json"}
        request = urllib.request.Request(self.base + path, data=body, headers=headers)
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, json.loads(response.read())

    def test_lists_documents_and_pairs_unmatched_si(self) -> None:
        status, before = self._json_request("/api/documents")
        self.assertEqual(status, 200)
        si_before = next(item for item in before["documents"] if item["document_id"] == "si-api")
        self.assertFalse(si_before["paired"])

        status, paired = self._json_request(
            "/api/pair-si",
            {"supplementary_document_id": "si-api", "main_document_id": "main-api"},
        )
        self.assertEqual(status, 200)
        self.assertEqual(paired["doi"], "10.1000/api")
        self.assertEqual(paired["status"]["unpaired_supplementary_count"], 0)

        _, after = self._json_request("/api/documents")
        si_after = next(item for item in after["documents"] if item["document_id"] == "si-api")
        self.assertTrue(si_after["paired"])
        self.assertEqual(si_after["pairing_source"], "manual")

