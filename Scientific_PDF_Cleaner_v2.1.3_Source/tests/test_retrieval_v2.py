from __future__ import annotations

import json
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np

from chiral_rag.retrieval_engine_v2 import (
    _dominant_lane, _query_specs, reciprocal_rank_fusion, retrieve,
)
from chiral_rag.context_export import export_doi_context_files
from chiral_rag.retrieval_models import HashingEmbedder, _resolve_local_snapshot
from chiral_rag.retrieval_pipeline import build_retrieval_index
from chiral_rag.retrieval_store import (
    connect_retrieval, document_catalog, pair_supplementary_document, retrieval_status, load_embedding_matrix,
)


class DummyReranker:
    def score(self, query: str, documents: list[str], batch_size: int = 1) -> np.ndarray:
        del query, batch_size
        return np.asarray([1.0 if "94.5%" in document else 0.0 for document in documents])


def _chunk(chunk_id: str, ordinal: int, text: str, previous=None, following=None) -> dict:
    return {
        "chunk_id": chunk_id,
        "document_id": "doc-test",
        "ordinal": ordinal,
        "sentence_start": ordinal,
        "sentence_end": ordinal,
        "source_unit_start": ordinal + 1,
        "source_unit_end": ordinal + 1,
        "text_raw": text,
        "text_clean": text,
        "token_count": 20,
        "char_count": len(text),
        "page_start": 1,
        "page_end": 1,
        "section_path": ["Results"],
        "dominant_functions": ["result"],
        "boundary_objects": {"method": ["catalysis"]},
        "start_reason": "document_start" if ordinal == 0 else "B_i_threshold",
        "end_reason": "document_end" if following is None else "B_i_threshold",
        "previous_chunk_id": previous,
        "next_chunk_id": following,
        "sentence_spans": [{
            "sentence_id": f"s{ordinal}", "sentence_ordinal": ordinal,
            "unit_order": ordinal + 1, "page": 1,
            "clean_start": 0, "clean_end": len(text),
            "raw_start": 0, "raw_end": len(text),
            "clean_text": text, "raw_text": text,
        }],
    }


class RetrievalV2Test(unittest.TestCase):
    def test_query_specs_and_dominant_lane_preserve_semantic_transfer_provenance(self) -> None:
        specs = _query_specs("target material", [
            {"lane": "conceptual_bridge", "query": "functional mechanism"},
            {"lane": "analogical", "query": "other material transferable method"},
        ])
        self.assertEqual([item["lane"] for item in specs], [
            "direct", "conceptual_bridge", "analogical",
        ])
        self.assertEqual(_dominant_lane([
            {"lane": "direct", "bm25_rank": 30},
            {"lane": "analogical", "bm25_rank": 1},
        ]), "analogical")

    def test_resolves_cached_snapshot_without_hub_lookup(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            snapshot = Path(temporary) / "models--BAAI--demo" / "snapshots" / "revision"
            snapshot.mkdir(parents=True)
            (snapshot / "config.json").write_text("{}", encoding="utf-8")
            self.assertEqual(_resolve_local_snapshot("BAAI/demo", temporary), str(snapshot))

    def _write_stage1(self, root: Path, name: str = "paper") -> Path:
        folder = root / name
        folder.mkdir(parents=True)
        summary = {
            "pipeline_version": "2.2.0", "chunk_schema_version": "flat-weak-guided-ner-ready-v1",
            "title": "Aerobic Alcohol Oxidation", "source_pdf": "paper.pdf",
        }
        chunks = [
            _chunk("chunk-a", 0, "Unrelated microscopy used a gold nanoparticle.", following="chunk-b"),
            _chunk("chunk-b", 1, "The Cu/TEMPO catalyst produced aldehyde in 94.5% yield.", previous="chunk-a"),
        ]
        (folder / "00_summary.json").write_text(json.dumps(summary), encoding="utf-8")
        (folder / "06_chunks.json").write_text(json.dumps(chunks), encoding="utf-8")
        return folder

    def test_build_index_deduplicates_and_retrieves_all_modes(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            stage1 = root / "stage1"
            self._write_stage1(stage1, "paper-one")
            self._write_stage1(stage1, "paper-copy")
            db = root / "retrieval.sqlite"
            report = build_retrieval_index(stage1, db, model_id="hashing-v1")
            self.assertEqual(report["status"]["document_count"], 1)
            self.assertEqual(report["status"]["chunk_count"], 2)
            self.assertEqual(report["new_embeddings"], 2)
            self.assertEqual(report["import"]["duplicate_documents"], 1)

            second = build_retrieval_index(stage1, db, model_id="hashing-v1")
            self.assertEqual(second["new_embeddings"], 0)
            connection = connect_retrieval(db)
            try:
                self.assertEqual(retrieval_status(connection)["embeddings"][0]["n"], 2)
                embedding_text = connection.execute(
                    "SELECT embedding_text FROM chunks WHERE chunk_id='chunk-b'"
                ).fetchone()[0]
                self.assertIn("Retrieval context: Functions: result; Objects: catalysis", embedding_text)
                bm25 = retrieve(connection, "Cu/TEMPO 94.5% yield", "bm25", top_k=2, log_query=False)
                self.assertEqual(bm25["results"][0]["chunk_id"], "chunk-b")
                transferred = retrieve(
                    connection, "gold nanoparticle", "bm25", top_k=2, log_query=False,
                    query_variants=[{
                        "lane": "analogical", "query": "Cu TEMPO catalyst aldehyde",
                        "purpose": "transfer a reaction-control module",
                        "transfer_basis": "control logic only; chemistry differs",
                    }],
                )
                self.assertEqual(
                    {item["chunk_id"] for item in transferred["results"]},
                    {"chunk-a", "chunk-b"},
                )
                analog = next(item for item in transferred["results"] if item["chunk_id"] == "chunk-b")
                self.assertEqual(analog["evidence_role"], "analogical_candidate")
                self.assertEqual(analog["query_provenance"][0]["transfer_basis"],
                                 "control logic only; chemistry differs")
                dense = retrieve(
                    connection, "Cu TEMPO aldehyde yield", "dense",
                    embedder=HashingEmbedder(), model_id="hashing-v1", top_k=2, log_query=False,
                )
                self.assertEqual(len(dense["results"]), 2)
                with patch("chiral_rag.retrieval_engine_v2.load_embedding_matrix", wraps=load_embedding_matrix) as matrix_load:
                    multi_dense = retrieve(
                        connection, "gold particle", "dense", embedder=HashingEmbedder(),
                        model_id="hashing-v1", top_k=2, log_query=False,
                        query_variants=[{"lane": "analogical", "query": "Cu TEMPO catalyst"}],
                    )
                    self.assertEqual(matrix_load.call_count, 1)
                    self.assertEqual({item["chunk_id"] for item in multi_dense["results"]}, {"chunk-a", "chunk-b"})
                reranked = retrieve(
                    connection, "best aldehyde yield", "hybrid_rrf_rerank",
                    embedder=HashingEmbedder(), reranker=DummyReranker(), model_id="hashing-v1",
                    bm25_candidates=2, dense_candidates=2, rrf_candidates=2,
                    top_k=2, log_query=False,
                )
                self.assertEqual(reranked["results"][0]["chunk_id"], "chunk-b")
                self.assertEqual(reranked["results"][0]["rerank_rank"], 1)
            finally:
                connection.close()

    def test_main_article_dedup_uses_doi_and_exact_normalized_title(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            stage1 = root / "stage1"
            title = "Autonomous Synthesis of Chiral Nanoparticles"
            definitions = (
                ("a-doi", "doc-doi", "10.1000/article.1", "Shared catalyst original full text."),
                ("b-renamed-copy", "doc-copy", "", "Shared catalyst slightly different parser output."),
                ("c-distinct-doi", "doc-distinct", "10.1000/article.2", "Shared catalyst distinct publication."),
            )
            for folder_name, document_id, doi, text in definitions:
                folder = stage1 / folder_name
                folder.mkdir(parents=True)
                chunk = _chunk(f"chunk-{document_id}", 0, text)
                chunk["document_id"] = document_id
                summary = {
                    "pipeline_version": "3.2.0",
                    "chunk_schema_version": "flat-weak-guided-doi-context-v2",
                    "title": title, "context_title": title, "document_role": "main",
                    "source_pdf": f"{folder_name}.pdf",
                }
                if doi:
                    summary.update({"doi": doi, "context_id": f"doi:{doi}"})
                (folder / "00_summary.json").write_text(json.dumps(summary), encoding="utf-8")
                (folder / "06_chunks.json").write_text(json.dumps([chunk]), encoding="utf-8")

            report = build_retrieval_index(stage1, root / "retrieval.sqlite", model_id="hashing-v1")
            self.assertEqual(report["status"]["document_count"], 2)
            self.assertEqual(report["import"]["duplicate_documents"], 1)
            connection = connect_retrieval(root / "retrieval.sqlite")
            try:
                scoped = retrieve(
                    connection, "shared catalyst", "bm25", top_k=10, log_query=False,
                    doi_filter="https://doi.org/10.1000/article.2",
                )
            finally:
                connection.close()
            self.assertTrue(scoped["results"])
            self.assertEqual({item["doi"] for item in scoped["results"]}, {"10.1000/article.2"})

    def test_new_parse_in_same_stage_folder_replaces_old_document_identity(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            stage1 = root / "stage1"
            folder = stage1 / "paper"
            folder.mkdir(parents=True)
            summary = {
                "pipeline_version": "2.6.1",
                "chunk_schema_version": "flat-weak-guided-doi-context-v2",
                "title": "Targeted OCR Replacement Study",
                "context_title": "Targeted OCR Replacement Study",
                "document_role": "main",
                "doi": "10.1000/reparse.1",
                "context_id": "doi:10.1000/reparse.1",
                "source_pdf": "paper.pdf",
            }
            old_chunk = _chunk("chunk-old", 0, "O l d parser text with damaged spacing.")
            old_chunk["document_id"] = "doc-old"
            (folder / "00_summary.json").write_text(json.dumps(summary), encoding="utf-8")
            (folder / "06_chunks.json").write_text(json.dumps([old_chunk]), encoding="utf-8")
            db = root / "retrieval.sqlite"
            build_retrieval_index(stage1, db, model_id="hashing-v1")

            summary["pipeline_version"] = "2.6.4"
            new_chunk = _chunk("chunk-new", 0, "New OCR text with intact words.")
            new_chunk["document_id"] = "doc-new"
            (folder / "00_summary.json").write_text(json.dumps(summary), encoding="utf-8")
            (folder / "06_chunks.json").write_text(json.dumps([new_chunk]), encoding="utf-8")
            report = build_retrieval_index(stage1, db, model_id="hashing-v1")

            self.assertEqual(report["status"]["document_count"], 1)
            self.assertEqual(report["status"]["chunk_count"], 1)
            self.assertEqual(report["import"]["removed_stale_chunks"], 1)
            connection = connect_retrieval(db)
            try:
                row = connection.execute(
                    "SELECT document_id, pipeline_version FROM documents"
                ).fetchone()
                self.assertEqual((row["document_id"], row["pipeline_version"]), ("doc-new", "2.6.4"))
                self.assertEqual(
                    connection.execute("SELECT chunk_id FROM chunks").fetchone()["chunk_id"],
                    "chunk-new",
                )
            finally:
                connection.close()

    def test_main_and_si_share_doi_context_and_export_dataset_names(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            stage1 = root / "stage1"
            for name, document_id, role, text in (
                ("main", "doc-main", "main", "The reactor was optimized by reinforcement learning."),
                ("si", "doc-si", "supplementary", "The SI reports a residence time of 45 seconds."),
            ):
                folder = stage1 / name
                folder.mkdir(parents=True)
                chunk = _chunk(f"chunk-{name}", 0, text)
                chunk["document_id"] = document_id
                summary = {
                    "pipeline_version": "2.3.0",
                    "chunk_schema_version": "flat-weak-guided-doi-context-v2",
                    "title": "AlphaFlow reactor study" if role == "main" else "Supporting Information for AlphaFlow reactor study",
                    "context_title": "AlphaFlow reactor study",
                    "document_role": role, "source_pdf": f"{name}.pdf",
                }
                if role == "main":
                    summary.update({
                        "doi": "10.1038/example.1", "context_id": "doi:10.1038/example.1",
                    })
                (folder / "00_summary.json").write_text(json.dumps(summary), encoding="utf-8")
                (folder / "06_chunks.json").write_text(json.dumps([chunk]), encoding="utf-8")
            db = root / "retrieval.sqlite"
            report = build_retrieval_index(stage1, db, model_id="hashing-v1")
            self.assertEqual(report["status"]["document_count"], 2)
            self.assertEqual(report["status"]["context_count"], 1)
            self.assertEqual(report["status"]["supplementary_count"], 1)
            self.assertEqual(report["status"]["linked_supplementary_count"], 1)
            self.assertEqual(report["status"]["unpaired_supplementary_count"], 0)
            self.assertEqual(report["import"]["paired_supplements"], 1)
            connection = connect_retrieval(db)
            try:
                link = connection.execute("SELECT * FROM document_context_links").fetchone()
                self.assertEqual(link["main_document_id"], "doc-main")
                self.assertEqual(link["supplementary_document_id"], "doc-si")
                result = retrieve(connection, "45 seconds", "bm25", top_k=2, log_query=False)
                self.assertEqual(result["results"][0]["document_role"], "supplementary")
                self.assertEqual(result["results"][0]["doi"], "10.1038/example.1")
                self.assertEqual(result["results"][0]["main_document_id"], "doc-main")
                self.assertEqual(
                    set(result["results"][0]["related_document_ids"]), {"doc-main", "doc-si"},
                )
                exported = export_doi_context_files(connection, root / "exports")
            finally:
                connection.close()
            self.assertEqual(exported["file_count"], 3)
            names = {Path(path).name for path in exported["files"]}
            self.assertEqual(names, {
                "10.1038_example.1_single-hop.json",
                "10.1038_example.1_multi-hop.json",
                "10.1038_example.1_synthesis-conditions.json",
            })
            payload = json.loads((root / "exports" / "10.1038_example.1_multi-hop.json").read_text())
            self.assertEqual({doc["role"] for doc in payload["documents"]}, {"main", "supplementary"})

    def test_manual_si_pair_is_visible_durable_and_invalidates_only_si_vectors(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            stage1 = root / "stage1"
            definitions = (
                (
                    "main", "doc-main-manual", "main", "Catalytic Nanoparticle Synthesis",
                    "The main article reports a chiral nanoparticle synthesis.",
                ),
                (
                    "si", "doc-si-manual", "supplementary", "Instrument export tables",
                    "The SI records a zeta potential of minus 24 mV.",
                ),
            )
            for folder_name, document_id, role, title, text in definitions:
                folder = stage1 / folder_name
                folder.mkdir(parents=True)
                chunk = _chunk(f"chunk-{folder_name}-manual", 0, text)
                chunk["document_id"] = document_id
                summary = {
                    "pipeline_version": "3.2.0",
                    "chunk_schema_version": "flat-weak-guided-doi-context-v2",
                    "title": title, "context_title": title,
                    "document_role": role, "source_pdf": f"{folder_name}.pdf",
                }
                if role == "main":
                    summary.update({
                        "doi": "10.1000/manual.1", "context_id": "doi:10.1000/manual.1",
                    })
                (folder / "00_summary.json").write_text(json.dumps(summary), encoding="utf-8")
                (folder / "06_chunks.json").write_text(json.dumps([chunk]), encoding="utf-8")

            db = root / "retrieval.sqlite"
            build_retrieval_index(stage1, db, model_id="hashing-v1")
            connection = connect_retrieval(db)
            try:
                self.assertEqual(retrieval_status(connection)["unpaired_supplementary_count"], 1)
                result = pair_supplementary_document(
                    connection, "doc-si-manual", "doc-main-manual",
                )
                self.assertEqual(result["doi"], "10.1000/manual.1")
                self.assertEqual(result["invalidated_embedding_count"], 1)
                catalog = {item["document_id"]: item for item in document_catalog(connection)}
                self.assertTrue(catalog["doc-si-manual"]["paired"])
                self.assertEqual(catalog["doc-si-manual"]["pairing_source"], "manual")
                self.assertEqual(catalog["doc-si-manual"]["main_document_id"], "doc-main-manual")
                si_vector_count = connection.execute(
                    """SELECT COUNT(*) FROM embeddings e JOIN chunks c ON c.chunk_id=e.chunk_id
                    WHERE c.document_id='doc-si-manual'"""
                ).fetchone()[0]
                self.assertEqual(si_vector_count, 0)
            finally:
                connection.close()

            # A later incremental scan must not overwrite the manual decision.
            build_retrieval_index(stage1, db, model_id="hashing-v1")
            connection = connect_retrieval(db)
            try:
                catalog = {item["document_id"]: item for item in document_catalog(connection)}
                self.assertEqual(catalog["doc-si-manual"]["doi"], "10.1000/manual.1")
                self.assertEqual(catalog["doc-si-manual"]["pairing_source"], "manual")
                self.assertEqual(retrieval_status(connection)["unpaired_supplementary_count"], 0)
            finally:
                connection.close()

    def test_publisher_reporting_form_is_not_imported(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            folder = root / "stage1" / "reporting-summary"
            folder.mkdir(parents=True)
            summary = {
                "pipeline_version": "2.5.0",
                "chunk_schema_version": "flat-weak-guided-doi-context-v2",
                "title": "Nature Portfolio Reporting Summary",
                "document_role": "supplementary",
                "document_subtype": "reporting_summary",
                "database_eligible": False,
            }
            chunk = _chunk("chunk-form", 0, "Corresponding author reporting form")
            (folder / "00_summary.json").write_text(json.dumps(summary), encoding="utf-8")
            (folder / "06_chunks.json").write_text(json.dumps([chunk]), encoding="utf-8")
            report = build_retrieval_index(root / "stage1", root / "retrieval.sqlite", model_id="hashing-v1")
            self.assertEqual(report["status"]["document_count"], 0)
            self.assertEqual(report["import"]["skipped_folders"], 1)

    def test_existing_v1_database_is_migrated_in_place(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            db = Path(temporary) / "old.sqlite"
            import sqlite3
            old = sqlite3.connect(db)
            old.execute(
                """CREATE TABLE documents (
                document_id TEXT PRIMARY KEY, title TEXT NOT NULL, source_pdf TEXT,
                source_hash TEXT NOT NULL, stage1_folder TEXT NOT NULL,
                pipeline_version TEXT NOT NULL, chunk_schema_version TEXT NOT NULL,
                imported_at TEXT NOT NULL)"""
            )
            old.execute(
                "INSERT INTO documents VALUES ('old','Old paper',NULL,'h','f','2.2.1','v1','now')"
            )
            old.commit(); old.close()
            migrated = connect_retrieval(db)
            try:
                row = migrated.execute(
                    "SELECT context_id, document_role, context_title FROM documents WHERE document_id='old'"
                ).fetchone()
                self.assertEqual(row["context_id"], "document:old")
                self.assertEqual(row["document_role"], "main")
                self.assertEqual(row["context_title"], "Old paper")
            finally:
                migrated.close()

    def test_rrf_rewards_shared_high_rank(self) -> None:
        ranking = reciprocal_rank_fusion(
            [("a", 10.0), ("b", 9.0)], [("b", 0.9), ("c", 0.8)], rrf_k=60,
        )
        self.assertEqual(ranking[0][0], "b")

    def test_rechunk_replaces_ids_with_reused_ordinals(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            stage1 = root / "stage1"
            folder = self._write_stage1(stage1)
            db = root / "retrieval.sqlite"
            build_retrieval_index(stage1, db, model_id="hashing-v1")
            replacement = [
                _chunk("chunk-new-a", 0, "Updated first evidence.", following="chunk-new-b"),
                _chunk("chunk-new-b", 1, "Updated second evidence.", previous="chunk-new-a", following="chunk-new-c"),
                _chunk("chunk-new-c", 2, "New third evidence.", previous="chunk-new-b"),
            ]
            (folder / "06_chunks.json").write_text(json.dumps(replacement), encoding="utf-8")
            report = build_retrieval_index(stage1, db, model_id="hashing-v1")
            self.assertEqual(report["import"]["removed_stale_chunks"], 2)
            self.assertEqual(report["status"]["chunk_count"], 3)
            self.assertEqual(report["status"]["embeddings"][0]["n"], 3)


if __name__ == "__main__":
    unittest.main()
