from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .text import hashing_embedding
from .request_reuse import query_embedding, score_documents


DEFAULT_EMBEDDING_MODEL = "BAAI/bge-base-en-v1.5"
DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
DEFAULT_QUERY_INSTRUCTION = (
    "Retrieve scientific passages containing direct evidence needed to answer the question."
)
DEFAULT_RERANK_INSTRUCTION = (
    "Judge whether the scientific passage contains direct evidence needed to answer the query."
)


def _resolve_local_snapshot(model_id: str, cache_dir: str | Path | None) -> str | None:
    """Return a complete cached Hugging Face snapshot without network probes."""
    if not cache_dir:
        return None
    repository = Path(cache_dir).resolve() / ("models--" + model_id.replace("/", "--"))
    snapshots = repository / "snapshots"
    if not snapshots.is_dir():
        return None
    candidates = sorted(
        (path for path in snapshots.iterdir() if path.is_dir() and (path / "config.json").is_file()),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    return str(candidates[0]) if candidates else None


@dataclass
class HashingEmbedder:
    model_id: str = "hashing-v1"
    revision: str = ""
    dimension: int = 1024

    def encode_documents(self, texts: list[str], batch_size: int = 16) -> np.ndarray:
        del batch_size
        return np.vstack([hashing_embedding(text, self.dimension) for text in texts])

    def encode_query(self, query: str) -> np.ndarray:
        return hashing_embedding(query, self.dimension)


class SentenceTransformerEmbedder:
    def __init__(
        self,
        model_id: str = DEFAULT_EMBEDDING_MODEL,
        revision: str = "",
        cache_dir: str | Path | None = None,
        query_instruction: str = DEFAULT_QUERY_INSTRUCTION,
        device: str = "cpu",
        max_seq_length: int = 1024,
    ) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as error:
            raise RuntimeError(
                f"检索模型依赖导入失败，请检查检索环境。{error}"
            ) from error
        local_snapshot = _resolve_local_snapshot(model_id, cache_dir)
        load_target = local_snapshot or model_id
        kwargs = {"device": device}
        if local_snapshot:
            kwargs["local_files_only"] = True
        elif cache_dir:
            kwargs["cache_folder"] = str(Path(cache_dir).resolve())
        if revision:
            kwargs["revision"] = revision
        self.model = SentenceTransformer(load_target, **kwargs)
        if max_seq_length > 0:
            self.model.max_seq_length = min(
                int(self.model.max_seq_length), int(max_seq_length)
            )
        self.model_id = model_id
        self.revision = revision
        self.query_instruction = query_instruction
        get_dimension = getattr(
            self.model, "get_embedding_dimension",
            self.model.get_sentence_embedding_dimension,
        )
        self.dimension = int(get_dimension())

    def encode_documents(self, texts: list[str], batch_size: int = 4) -> np.ndarray:
        return np.asarray(self.model.encode(
            texts, batch_size=batch_size, normalize_embeddings=True,
            convert_to_numpy=True, show_progress_bar=len(texts) > batch_size,
        ), dtype=np.float32)

    def encode_query(self, query: str) -> np.ndarray:
        return query_embedding(self, query, lambda: self._encode_query(query))

    def _encode_query(self, query: str) -> np.ndarray:
        prompts = getattr(self.model, "prompts", {}) or {}
        if "query" in prompts:
            kwargs = {"prompt_name": "query"}
        elif self.model_id.startswith("BAAI/bge-"):
            kwargs = {"prompt": "Represent this sentence for searching relevant passages: "}
        else:
            kwargs = {"prompt": f"Instruct: {self.query_instruction}\nQuery: "}
        vector = self.model.encode(
            [query], normalize_embeddings=True, convert_to_numpy=True, **kwargs,
        )[0]
        return np.asarray(vector, dtype=np.float32)


class CrossEncoderReranker:
    def __init__(
        self,
        model_id: str = DEFAULT_RERANKER_MODEL,
        cache_dir: str | Path | None = None,
        instruction: str = DEFAULT_RERANK_INSTRUCTION,
        device: str = "cpu",
    ) -> None:
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as error:
            raise RuntimeError(
                f"检索模型依赖导入失败，请检查检索环境。{error}"
            ) from error
        local_snapshot = _resolve_local_snapshot(model_id, cache_dir)
        load_target = local_snapshot or model_id
        kwargs = {"device": device}
        if local_snapshot:
            kwargs["local_files_only"] = True
        elif cache_dir:
            kwargs["cache_folder"] = str(Path(cache_dir).resolve())
        if model_id.startswith("Qwen/Qwen3-Reranker"):
            kwargs["prompts"] = {"scientific": instruction}
            kwargs["default_prompt_name"] = "scientific"
        self.model = CrossEncoder(load_target, **kwargs)
        self.model_id = model_id

    def score(self, query: str, documents: list[str], batch_size: int = 1) -> np.ndarray:
        if not documents:
            return np.empty((0,), dtype=np.float32)
        scores = score_documents(self, query, documents,
                                 lambda missing: self._score(query, missing, batch_size))
        return np.asarray(scores, dtype=np.float32).reshape(-1)

    def _score(self, query: str, documents: list[str], batch_size: int) -> np.ndarray:
        scores = self.model.predict(
            [(query, document) for document in documents],
            batch_size=batch_size, show_progress_bar=False,
        )
        return np.asarray(scores, dtype=np.float32).reshape(-1)


def load_embedder(
    model_id: str,
    cache_dir: str | Path | None = None,
    revision: str = "",
    device: str = "cpu",
):
    if model_id == "hashing-v1":
        return HashingEmbedder()
    return SentenceTransformerEmbedder(
        model_id=model_id, revision=revision, cache_dir=cache_dir, device=device,
    )
