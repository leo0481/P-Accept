"""Offline retrieval by topic, approach and evaluation setting.

The shipped ICLR indexes contain unordered term IDs for three parts of each
abstract and a low-rank term projection. They contain no reviews or decisions.
The lexical scorer works on other catalogs and local PDFs without an index.
"""
from __future__ import annotations

from collections import Counter
from functools import lru_cache
from pathlib import Path
import re
import unicodedata

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.preprocessing import normalize

_WORD = re.compile(r"[^\W_]+")
_METHOD = re.compile(
    r"\b(?:we (?:introduce|propose|present|develop|design|derive|formulate)|"
    r"our (?:approach|method|model|framework|algorithm)|to (?:address|overcome|tackle))\b", re.I)
_EVALUATION = re.compile(
    r"\b(?:benchmarks?|experiments?|datasets?|evaluat\w+|empirical\w*|outperform\w*|"
    r"accuracy|ablation\w*|results? (?:show|demonstrate)|compared (?:to|with))\b", re.I)
_STOP = ENGLISH_STOP_WORDS | {"paper", "propose", "proposed", "introduce", "demonstrate", "show"}


def terms(text: str) -> list[str]:
    words = _WORD.findall(unicodedata.normalize("NFKC", text).casefold())
    return [w for w in words if len(w) > 1 and not w.isdecimal() and w not in _STOP]


def facets(text: str) -> tuple[str, str, str]:
    """Assign sentences by cues. Omit missing evidence instead of inventing a match."""
    problem, method, evidence = [], [], []
    for sentence in re.split(r"(?<=[.!?])\s+", text[:3000].strip()):
        if _METHOD.search(sentence):
            method.append(sentence)
        elif _EVALUATION.search(sentence):
            evidence.append(sentence)
        elif method:
            method.append(sentence)
        else:
            problem.append(sentence)
    return " ".join(problem), " ".join(method), " ".join(evidence)


def _phrases(text: str) -> list[str]:
    words = terms(text)
    return words + [a + " " + b for a, b in zip(words, words[1:])]


def _features(title: str, keywords: str, area: str, body: list[str]) -> Counter:
    # Boost title occurrences. Never create bigrams between unordered abstract terms.
    return Counter(_phrases(title) * 3 + _phrases(keywords) * 2 + terms(area) + body)


def _counts(rows: list[Counter], vocabulary: dict[str, int]) -> sparse.csr_matrix:
    values, indices, ptr = [], [], [0]
    for row in rows:
        for word, count in row.items():
            if word in vocabulary:
                values.append(count)
                indices.append(vocabulary[word])
        ptr.append(len(values))
    return sparse.csr_matrix((values, indices, ptr), shape=(len(rows), len(vocabulary)), dtype=np.float32)


def _bm25(rows: list[Counter]):
    vocab = dict.fromkeys(word for row in rows for word in row)
    vocab = {word: i for i, word in enumerate(vocab)}
    matrix = _counts(rows, vocab)
    if not vocab:
        return vocab, matrix
    length = np.asarray(matrix.sum(axis=1)).ravel()
    df = np.bincount(matrix.indices, minlength=len(vocab))
    idf = np.log((len(rows) + 1) / (df + 0.5))
    # BM25 term saturation with mild length normalization for sparse catalog metadata.
    penalty = 1.2 * (0.5 + 0.5 * length / length.mean())
    matrix.data *= 2.2 / (matrix.data + np.repeat(penalty, np.diff(matrix.indptr)))
    matrix.data *= idf[matrix.indices]
    return vocab, matrix


def _project(rows, vocab, basis):
    counts = _counts(rows, vocab)
    counts.data = np.log1p(counts.data)
    return normalize(counts @ basis)


def _unit(scores):
    peak = float(scores.max(initial=0))
    return np.maximum(scores, 0) / peak if peak > 0 else np.zeros_like(scores)


class PeerIndex:
    """Only publication metadata and abstract features enter retrieval."""

    def __init__(self, records, index_path: Path | None = None):
        self.vectors = None
        extra = [[] for _ in records]
        if index_path is not None:
            with np.load(index_path, allow_pickle=False) as index:
                if index["ids"].tolist() != [row[0] for row in records]:
                    raise ValueError("Peer index does not match the preset. Rebuild the search index.")
                words = index["terms"].tolist()
                self.vocab = {term: i for i, term in enumerate(words)}
                self.basis = np.zeros((len(words), int(index["dimensions"])), dtype=np.float32)
                np.put_along_axis(self.basis, index["axes"], index["values"].astype(np.float32), axis=1)
                self.basis *= index["scale"][:, None]
                vectors = []
                for facet in ("problem", "method", "evaluation"):
                    bags = [[words[i] for i in row if i >= 0] for row in index[facet].tolist()]
                    for body, bag in zip(extra, bags):
                        body.extend(bag)
                    vectors.append(_project([Counter(bag) for bag in bags], self.vocab, self.basis))
                self.vectors = vectors
        rows = [_features(title, keywords, area, body or terms(abstract))
                for (_, title, keywords, area, abstract), body in zip(records, extra)]
        self.words, self.matrix = _bm25(rows)

    def score(self, title: str, abstract: str) -> np.ndarray:
        query = Counter(_phrases(title) * 3 + _phrases(abstract[:3000]))
        weights = _counts([query], self.words)
        weights.data = np.log1p(weights.data)
        lexical = _unit((self.matrix @ weights.T).toarray().ravel())
        if self.vectors is None:
            return lexical

        problem, method, evidence = facets(abstract)
        parts = [Counter(terms(title) * 2 + terms(problem)), Counter(terms(method)), Counter(terms(evidence))]
        projected = _project(parts, self.vocab, self.basis)
        semantic = np.zeros_like(lexical)
        weight = 0.0
        for share, docs, q in zip((0.55, 0.30, 0.15), self.vectors, projected):
            if np.any(q):
                semantic += share * np.maximum(0, np.einsum("ij,j->i", docs, q))
                weight += share
        if weight == 0:
            return lexical
        return np.clip(0.60 * lexical + 0.40 * semantic / weight, 0, 1)


@lru_cache(maxsize=2)
def _catalog_index(records, path, stamp):
    return PeerIndex(records, path)


def catalog_scores(papers, title: str, abstract: str, path: Path | None = None):
    def record(p):
        tags = p.get("keywords") or ""
        if isinstance(tags, list):
            tags = " ".join(tags)
        return (p.get("id"), p.get("title") or "", tags, p.get("area") or "", p.get("abstract") or "")
    rows = tuple(record(p) for p in papers)
    index = _catalog_index(rows, path, path.stat().st_mtime_ns if path else None)
    return index.score(title, abstract)


def local_scores(title: str, abstract: str, peers: list[tuple[str, str]]) -> np.ndarray:
    """Never cache private queries or local manuscripts."""
    rows = [(None, t, "", "", body[:3000]) for t, body in peers]
    return PeerIndex(rows).score(title, abstract)
