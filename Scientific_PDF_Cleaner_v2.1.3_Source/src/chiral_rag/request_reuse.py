"""Bounded, request-local reuse. Never share scientific decisions across requests."""
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from functools import wraps
import hashlib
import json


_CURRENT = ContextVar('rag_request_reuse', default=None)


def input_key(*values):
    return hashlib.sha256(json.dumps(values, ensure_ascii=False, sort_keys=True,
                                    default=str).encode('utf-8')).hexdigest()


def query_key(value):
    # Preserve scientific case, signs, units and punctuation. No semantic merging.
    return ' '.join(str(value or '').split())


class RequestReuse:
    def __init__(self):
        self.scores = {}
        self.embeddings = {}
        self.audits = {}
        self.counts = Counter()

    def summary(self):
        return {'scope': 'single_request', **{
            name: self.counts[name] for name in (
                'rerank_pairs_requested', 'rerank_pairs_computed', 'rerank_pairs_reused',
                'query_embeddings_computed', 'query_embeddings_reused',
                'audit_calls_saved', 'duplicate_queries_skipped',
            )}}


def current_reuse():
    return _CURRENT.get()


@contextmanager
def request_scope():
    work = RequestReuse()
    token = _CURRENT.set(work)
    try:
        yield work
    finally:
        _CURRENT.reset(token)


def request_scoped(function):
    @wraps(function)
    def wrapped(*args, **kwargs):
        with request_scope():
            return function(*args, **kwargs)
    return wrapped


def reuse_summary():
    work = current_reuse()
    return work.summary() if work else {}


def note_duplicate_query():
    work = current_reuse()
    if work:
        work.counts['duplicate_queries_skipped'] += 1


def score_documents(model, query, documents, compute):
    """Return scores in input order, computing only unseen exact query/text pairs."""
    work = current_reuse()
    if work is None:
        return compute(documents)
    keys = [input_key(id(model), query, document) for document in documents]
    missing = {}
    for key, document in zip(keys, documents):
        if key not in work.scores:
            missing.setdefault(key, document)
    values = {key: work.scores[key] for key in keys if key in work.scores}
    if missing:
        scores = list(compute(list(missing.values())))
        if len(scores) != len(missing):
            raise ValueError('reranker_count_mismatch')
        for key, score in zip(missing, scores):
            values[key] = float(score)
            if len(work.scores) < 8192:
                work.scores[key] = float(score)
    work.counts['rerank_pairs_requested'] += len(keys)
    work.counts['rerank_pairs_computed'] += len(missing)
    work.counts['rerank_pairs_reused'] += len(keys) - len(missing)
    return [values[key] for key in keys]


def query_embedding(model, query, compute):
    work = current_reuse()
    if work is None:
        return compute()
    key = input_key(id(model), query)
    if key in work.embeddings:
        work.counts['query_embeddings_reused'] += 1
        return work.embeddings[key].copy()
    value = compute()
    work.counts['query_embeddings_computed'] += 1
    if len(work.embeddings) < 256:
        work.embeddings[key] = value.copy()
    return value


def cached_audit(key):
    work = current_reuse()
    if work is None or key not in work.audits:
        return None
    result = deepcopy(work.audits[key])
    work.counts['audit_calls_saved'] += 1
    # Original invocation remains in its own hop; do not bill/count it again.
    result.update(usage={}, api_calls=0, llm_called=False, latency_ms=0.0,
                  audit_reused=True, reuse_reason='identical_ordered_audit_input')
    return result


def remember_audit(key, result):
    work = current_reuse()
    if work is not None and len(work.audits) < 32 and result.get('grounding_valid') and not result.get('llm_error'):
        work.audits[key] = deepcopy(result)
