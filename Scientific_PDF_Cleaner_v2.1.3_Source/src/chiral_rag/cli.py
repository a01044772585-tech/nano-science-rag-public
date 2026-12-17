from __future__ import annotations

import argparse
import json
from pathlib import Path

from .database import connect
from .context_export import export_doi_context_files
from .evaluation import evaluate_file
from .generator import answer
from .pipeline import ingest_directory, ingest_file
from .retrieval import expand_evidence, hybrid_search
from .retrieval_engine_v2 import RETRIEVAL_MODES, retrieve
from .retrieval_evaluation_v2 import evaluate_retrieval
from .retrieval_models import (
    DEFAULT_EMBEDDING_MODEL, DEFAULT_RERANKER_MODEL, CrossEncoderReranker, load_embedder,
)
from .retrieval_pipeline import build_retrieval_index
from .retrieval_store import connect_retrieval, retrieval_status
from .stage1_pipeline import run_stage1, run_stage1_from_markdown
from .weak_guided_chunking import BoundaryWeights, WeakGuidedConfig
from .webapp import serve


def _project_default(relative: str) -> str:
    return str(Path.cwd() / relative)


def command_ingest(args: argparse.Namespace) -> None:
    common = {
        "db_path": args.db,
        "parsed_dir": args.parsed_dir,
        "reports_dir": args.reports_dir,
        "parser_backend": args.parser,
        "strategies": tuple(args.strategies.split(",")),
    }
    source = Path(args.input)
    summaries = ingest_directory(source, **common) if source.is_dir() else [ingest_file(source, **common)]
    print(json.dumps(summaries, ensure_ascii=False, indent=2))


def _search(args: argparse.Namespace, ask: bool) -> None:
    connection = connect(args.db)
    try:
        results = hybrid_search(connection, args.query, args.version, args.limit)
        evidence = expand_evidence(connection, results, max_units=args.context_units)
        if ask:
            print(answer(args.query, evidence))
        else:
            for index, item in enumerate(evidence, start=1):
                section = " > ".join(item.section_path) or "Unsectioned"
                print(f"\n[E{index}] score={item.score:.6f} dense={item.dense_rank} sparse={item.sparse_rank}")
                print(f"{item.title} | {section} | pages {item.page_start}-{item.page_end}")
                print(item.text)
    finally:
        connection.close()


def command_stats(args: argparse.Namespace) -> None:
    connection = connect(args.db)
    try:
        documents = connection.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
        rows = connection.execute("SELECT version, COUNT(*) AS n FROM children GROUP BY version ORDER BY version").fetchall()
        print(f"documents: {documents}")
        for row in rows:
            print(f"{row['version']}: {row['n']} children")
    finally:
        connection.close()


def command_evaluate(args: argparse.Namespace) -> None:
    report = evaluate_file(args.db, args.questions, args.version, args.k)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


def command_serve(args: argparse.Namespace) -> None:
    serve(host=args.host, port=args.port, open_browser=args.open_browser)


def command_preprocess(args: argparse.Namespace) -> None:
    config = WeakGuidedConfig(
        weights=BoundaryWeights(
            semantic=args.w1, function=args.w2, paragraph=args.w3,
            heading=args.w4, object=args.w5,
        ),
        threshold=args.threshold,
        chunk_min_tokens=args.chunk_min_tokens,
        chunk_max_tokens=args.chunk_max_tokens,
        object_lexicon_path=args.object_lexicon,
    )
    source = Path(args.input)
    if source.suffix.lower() in {".md", ".markdown"}:
        summary = run_stage1_from_markdown(
            source, args.output, source_pdf=args.source_pdf, config=config,
            remove_inline_citations=not args.preserve_inline_citations,
            doi=args.doi, document_role=args.document_role,
            context_title=args.context_title, context_guidance=args.context_guidance,
        )
    else:
        summary = run_stage1(
            source, args.output, project_root=Path(__file__).resolve().parents[2],
            config=config, mineru_backend=args.mineru_backend,
            mineru_method=args.mineru_method, reuse_mineru=not args.force_mineru,
            remove_inline_citations=not args.preserve_inline_citations,
            doi=args.doi, document_role=args.document_role,
            context_title=args.context_title, context_guidance=args.context_guidance,
        )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def command_build_index(args: argparse.Namespace) -> None:
    report = build_retrieval_index(
        stage1_root=args.stage1_root, db_path=args.db, model_id=args.model,
        model_revision=args.model_revision, model_cache=args.model_cache,
        batch_size=args.batch_size, device=args.device,
        skip_embeddings=args.skip_embeddings, progress=print,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


def command_index_status(args: argparse.Namespace) -> None:
    connection = connect_retrieval(args.db)
    try:
        print(json.dumps(retrieval_status(connection), ensure_ascii=False, indent=2))
    finally:
        connection.close()


def command_export_contexts(args: argparse.Namespace) -> None:
    connection = connect_retrieval(args.db)
    try:
        report = export_doi_context_files(connection, args.output)
    finally:
        connection.close()
    print(json.dumps(report, ensure_ascii=False, indent=2))


def command_retrieve(args: argparse.Namespace) -> None:
    embedder = None
    reranker = None
    if args.mode != "bm25":
        embedder = load_embedder(
            args.model, cache_dir=args.model_cache,
            revision=args.model_revision, device=args.device,
        )
    if args.mode == "hybrid_rrf_rerank":
        reranker = CrossEncoderReranker(
            model_id=args.reranker, cache_dir=args.model_cache, device=args.device,
        )
    connection = connect_retrieval(args.db)
    try:
        report = retrieve(
            connection, args.query, args.mode, embedder=embedder, reranker=reranker,
            model_id=args.model, model_revision=args.model_revision,
            bm25_candidates=args.bm25_candidates,
            dense_candidates=args.dense_candidates,
            rrf_candidates=args.rrf_candidates, top_k=args.top_k,
            rrf_k=args.rrf_k, rerank_batch_size=args.rerank_batch_size,
            log_query=not args.no_log,
        )
    finally:
        connection.close()
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return
    print(f"Mode: {report['mode']} | latency: {report['latency_ms']['total']:.1f} ms")
    for index, result in enumerate(report["results"], start=1):
        section = " > ".join(result["section_path"]) or "Unsectioned"
        scores = (
            f"BM25={result['bm25_score']} dense={result['dense_score']} "
            f"RRF={result['rrf_score']} rerank={result['rerank_score']}"
        )
        print(f"\n[E{index}] {result['title']} | {section} | pages {result['page_start']}-{result['page_end']}")
        print(scores)
        print(result["text_clean"])


def command_evaluate_retrieval(args: argparse.Namespace) -> None:
    modes = tuple(item.strip() for item in args.modes.split(",") if item.strip())
    needs_dense = any(mode != "bm25" for mode in modes)
    needs_reranker = "hybrid_rrf_rerank" in modes
    embedder = load_embedder(
        args.model, cache_dir=args.model_cache,
        revision=args.model_revision, device=args.device,
    ) if needs_dense else None
    reranker = CrossEncoderReranker(
        model_id=args.reranker, cache_dir=args.model_cache, device=args.device,
    ) if needs_reranker else None
    connection = connect_retrieval(args.db)
    try:
        report = evaluate_retrieval(
            connection, args.questions, modes, embedder=embedder, reranker=reranker,
            model_id=args.model, model_revision=args.model_revision,
            k_values=tuple(args.k or (5, 10, 20, 50)), bm25_candidates=args.bm25_candidates,
            dense_candidates=args.dense_candidates, rrf_candidates=args.rrf_candidates,
            rrf_k=args.rrf_k, rerank_batch_size=args.rerank_batch_size,
        )
    finally:
        connection.close()
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    print(rendered)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered, encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Structured scientific-paper RAG prototype")
    sub = parser.add_subparsers(dest="command", required=True)
    ingest = sub.add_parser("ingest", help="Parse, clean, chunk and index PDFs")
    ingest.add_argument("--input", default=_project_default("data/pdfs"))
    ingest.add_argument("--db", default=_project_default("data/rag.db"))
    ingest.add_argument("--parsed-dir", default=_project_default("data/parsed"))
    ingest.add_argument("--reports-dir", default=_project_default("data/reports"))
    ingest.add_argument("--parser", choices=["auto", "pdfplumber", "docling"], default="auto")
    ingest.add_argument("--strategies", default="fixed,structure,abstract_guided")
    ingest.set_defaults(func=command_ingest)

    for name, do_ask in (("search", False), ("ask", True)):
        search = sub.add_parser(name, help="Search evidence" if not do_ask else "Search and answer")
        search.add_argument("query")
        search.add_argument("--db", default=_project_default("data/rag.db"))
        search.add_argument("--version", default="abstract_guided-v1")
        search.add_argument("--limit", type=int, default=8)
        search.add_argument("--context-units", type=int, default=10)
        search.set_defaults(func=lambda args, flag=do_ask: _search(args, flag))

    stats = sub.add_parser("stats", help="Show indexed document/chunk counts")
    stats.add_argument("--db", default=_project_default("data/rag.db"))
    stats.set_defaults(func=command_stats)

    evaluate = sub.add_parser("evaluate", help="Evaluate retrieval with JSONL questions")
    evaluate.add_argument("--questions", default=_project_default("data/eval/questions.jsonl"))
    evaluate.add_argument("--db", default=_project_default("data/rag.db"))
    evaluate.add_argument("--version", default="abstract_guided-v1")
    evaluate.add_argument("-k", type=int, default=5)
    evaluate.add_argument("--output")
    evaluate.set_defaults(func=command_evaluate)

    server = sub.add_parser("serve", help="Start the local browser interface")
    server.add_argument("--host", default="127.0.0.1")
    server.add_argument("--port", type=int, default=8765)
    server.add_argument("--open-browser", action="store_true")
    server.set_defaults(func=command_serve)

    preprocess = sub.add_parser("preprocess", help="MinerU, conservative cleaning and flat abstract-guided chunking")
    preprocess.add_argument("--input", required=True, help="PDF or existing MinerU Markdown")
    preprocess.add_argument("--output", required=True)
    preprocess.add_argument("--source-pdf", help="Original PDF when --input is existing MinerU Markdown")
    preprocess.add_argument("--doi", help="DOI shared by the main article and its SI")
    preprocess.add_argument(
        "--document-role", choices=["auto", "main", "supplementary"], default="auto",
        help="File role inside a DOI context bundle",
    )
    preprocess.add_argument("--context-title", help="Canonical main-article title for this DOI context")
    preprocess.add_argument(
        "--context-guidance",
        help="Main-article abstract used as weak guidance when an SI file has no abstract",
    )
    preprocess.add_argument("--mineru-backend", default="pipeline")
    preprocess.add_argument("--mineru-method", default="auto")
    preprocess.add_argument("--force-mineru", action="store_true")
    preprocess.add_argument("--threshold", type=float, default=0.48)
    preprocess.add_argument("--w1", type=float, default=0.30, help="semantic-change weight")
    preprocess.add_argument("--w2", type=float, default=0.25, help="abstract-function-change weight")
    preprocess.add_argument("--w3", type=float, default=0.15, help="paragraph-boundary weight")
    preprocess.add_argument("--w4", type=float, default=0.20, help="heading-change weight")
    preprocess.add_argument("--w5", type=float, default=0.10, help="object-change weight")
    preprocess.add_argument("--chunk-min-tokens", type=int, default=160)
    preprocess.add_argument("--chunk-max-tokens", type=int, default=520)
    preprocess.add_argument("--object-lexicon")
    preprocess.add_argument(
        "--preserve-inline-citations", action="store_true",
        help="Preserve bibliographic citation markers; the default is to remove them",
    )
    preprocess.set_defaults(func=command_preprocess)

    build_index = sub.add_parser("build-index", help="Build the auditable SQLite/FTS5 and exact-dense index")
    build_index.add_argument("--stage1-root", default=_project_default("data/stage1"))
    build_index.add_argument("--db", default=_project_default("data/retrieval/scientific_rag.sqlite"))
    build_index.add_argument("--model", default=DEFAULT_EMBEDDING_MODEL)
    build_index.add_argument("--model-revision", default="")
    build_index.add_argument("--model-cache", default=_project_default(".retrieval-models"))
    build_index.add_argument("--batch-size", type=int, default=2)
    build_index.add_argument("--device", default="cpu")
    build_index.add_argument("--skip-embeddings", action="store_true")
    build_index.set_defaults(func=command_build_index)

    index_status = sub.add_parser("index-status", help="Show retrieval database counts and embedding versions")
    index_status.add_argument("--db", default=_project_default("data/retrieval/scientific_rag.sqlite"))
    index_status.set_defaults(func=command_index_status)

    export_contexts = sub.add_parser(
        "export-contexts",
        help="Export complete DOI-level main+SI contexts using dataset-compatible filenames",
    )
    export_contexts.add_argument("--db", default=_project_default("data/retrieval/scientific_rag.sqlite"))
    export_contexts.add_argument("--output", default=_project_default("data/doi_contexts"))
    export_contexts.set_defaults(func=command_export_contexts)

    retrieve_parser = sub.add_parser("retrieve", help="Run BM25, dense, RRF or cross-encoder retrieval")
    retrieve_parser.add_argument("query")
    retrieve_parser.add_argument("--db", default=_project_default("data/retrieval/scientific_rag.sqlite"))
    retrieve_parser.add_argument("--mode", choices=RETRIEVAL_MODES, default="hybrid_rrf_rerank")
    retrieve_parser.add_argument("--model", default=DEFAULT_EMBEDDING_MODEL)
    retrieve_parser.add_argument("--model-revision", default="")
    retrieve_parser.add_argument("--reranker", default=DEFAULT_RERANKER_MODEL)
    retrieve_parser.add_argument("--model-cache", default=_project_default(".retrieval-models"))
    retrieve_parser.add_argument("--device", default="cpu")
    retrieve_parser.add_argument("--bm25-candidates", type=int, default=100)
    retrieve_parser.add_argument("--dense-candidates", type=int, default=100)
    retrieve_parser.add_argument("--rrf-candidates", type=int, default=50)
    retrieve_parser.add_argument("--rrf-k", type=int, default=60)
    retrieve_parser.add_argument("--rerank-batch-size", type=int, default=1)
    retrieve_parser.add_argument("--top-k", type=int, default=8)
    retrieve_parser.add_argument("--json", action="store_true")
    retrieve_parser.add_argument("--no-log", action="store_true")
    retrieve_parser.set_defaults(func=command_retrieve)

    retrieval_eval = sub.add_parser("evaluate-retrieval", help="Evaluate BM25, dense, RRF and reranking")
    retrieval_eval.add_argument("--questions", required=True)
    retrieval_eval.add_argument("--db", default=_project_default("data/retrieval/scientific_rag.sqlite"))
    retrieval_eval.add_argument("--modes", default=",".join(RETRIEVAL_MODES))
    retrieval_eval.add_argument("--model", default=DEFAULT_EMBEDDING_MODEL)
    retrieval_eval.add_argument("--model-revision", default="")
    retrieval_eval.add_argument("--reranker", default=DEFAULT_RERANKER_MODEL)
    retrieval_eval.add_argument("--model-cache", default=_project_default(".retrieval-models"))
    retrieval_eval.add_argument("--device", default="cpu")
    retrieval_eval.add_argument("--bm25-candidates", type=int, default=100)
    retrieval_eval.add_argument("--dense-candidates", type=int, default=100)
    retrieval_eval.add_argument("--rrf-candidates", type=int, default=50)
    retrieval_eval.add_argument("--rrf-k", type=int, default=60)
    retrieval_eval.add_argument("--rerank-batch-size", type=int, default=1)
    retrieval_eval.add_argument("-k", type=int, action="append")
    retrieval_eval.add_argument("--output")
    retrieval_eval.set_defaults(func=command_evaluate_retrieval)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
