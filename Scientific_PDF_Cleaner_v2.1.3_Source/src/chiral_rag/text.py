from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Iterable

import numpy as np


TOKEN_RE = re.compile(
    r"[A-Za-z]+(?:[-'][A-Za-z0-9]+)*|[A-Za-z]*\d+(?:\.\d+)?[A-Za-z%−+\-/]*|[\u4e00-\u9fff]",
    re.UNICODE,
)

ABBREVIATIONS = {
    "fig.", "eq.", "ref.", "refs.", "et al.", "i.e.", "e.g.", "vs.",
    "dr.", "prof.", "inc.", "no.", "vol.", "approx.", "ca.",
}


def normalize_space(text: str) -> str:
    text = text.replace("\u00ad", "")
    text = text.replace("\u00a0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\s*\n\s*", "\n", text)
    return text.strip()


def join_wrapped_lines(lines: Iterable[str]) -> str:
    output = ""
    for raw in lines:
        line = normalize_space(raw)
        if not line:
            continue
        if not output:
            output = line
        elif output.endswith("-") and re.match(r"^[a-z]", line):
            output = output[:-1] + line
        elif line[0] in ",.;:!?)]}%" or output.endswith("("):
            output += line
        else:
            output += " " + line
    return normalize_space(output)


def protected_scientific_spans(text: str) -> list[tuple[int, int]]:
    """Offsets where a split would tear a formula, DOI, or HTML cell/tag."""
    pattern = re.compile(r'(?<!\\)\$\$[\s\S]*?(?<!\\)\$\$|(?<!\\)\$[^$]*?(?<!\\)\$|\\\([\s\S]*?\\\)|\\\[[\s\S]*?\\\]|<(?:td|th|sup|sub)\b[^>]*>[\s\S]*?</(?:td|th|sup|sub)>|<[^>]+>|(?:https?://\S+|10\.\d{4,9}/\S+)', re.I)
    return [(match.start(), match.end()) for match in pattern.finditer(text)]


def split_sentences(text: str) -> list[str]:
    text = normalize_space(text).replace("\n", " ")
    if not text:
        return []
    out: list[str] = []
    start = 0
    protected = protected_scientific_spans(text)
    for index, char in enumerate(text):
        if char not in ".!?。！？":
            continue
        if any(a <= index < b for a, b in protected):
            continue
        left = text[max(start, index - 12): index + 1].lower()
        if char == "." and any(left.endswith(a) for a in ABBREVIATIONS):
            continue
        if char == "." and index > 0 and index + 1 < len(text):
            if text[index - 1].isdigit() and text[index + 1].isdigit():
                continue
        next_index = index + 1
        while next_index < len(text) and text[next_index] in "\"')]} ":
            next_index += 1
        if next_index < len(text) and char in ".!?" and text[next_index].islower():
            continue
        sentence = text[start:next_index].strip()
        if sentence:
            out.append(sentence)
        start = next_index
    tail = text[start:].strip()
    if tail:
        out.append(tail)
    return out or [text]


def search_tokens(text: str) -> list[str]:
    tokens = TOKEN_RE.findall(text.lower())
    chinese = [tok for tok in tokens if len(tok) == 1 and "\u4e00" <= tok <= "\u9fff"]
    if len(chinese) >= 2:
        ctext = "".join(chinese)
        tokens.extend(ctext[i:i + 2] for i in range(len(ctext) - 1))
    return tokens


def estimate_tokens(text: str) -> int:
    words = re.findall(r"[A-Za-z0-9][A-Za-z0-9_+−\-/.]*", text)
    chinese = re.findall(r"[\u4e00-\u9fff]", text)
    other = re.findall(r"[^\w\s]", text, re.UNICODE)
    return max(1, int(len(words) * 1.28 + len(chinese) + len(other) * 0.18))


def stable_id(*parts: str, length: int = 16) -> str:
    value = "\x1f".join(parts).encode("utf-8", errors="ignore")
    return hashlib.sha1(value).hexdigest()[:length]


def hashing_embedding(text: str, dim: int = 1024) -> np.ndarray:
    """Deterministic, dependency-light baseline vector; replaceable by BGE-M3."""
    vector = np.zeros(dim, dtype=np.float32)
    tokens = search_tokens(text)
    features = list(tokens)
    features.extend(f"{a}::{b}" for a, b in zip(tokens, tokens[1:]))
    for feature in features:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        number = int.from_bytes(digest, "little")
        index = number % dim
        sign = 1.0 if (number >> 8) & 1 else -1.0
        vector[index] += sign
    norm = float(np.linalg.norm(vector))
    if norm:
        vector /= norm
    return vector


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denominator) if denominator else 0.0


def percentile(values: list[float], q: float, default: float) -> float:
    if not values:
        return default
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    low = math.floor(position)
    high = math.ceil(position)
    if low == high:
        return ordered[low]
    return ordered[low] * (high - position) + ordered[high] * (position - low)
