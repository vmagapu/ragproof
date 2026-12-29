"""Retrieval: lexical, vector, and hybrid fusion.

BM25 is implemented here in pure Python — it is the baseline every vector
index must beat, and you can't demand that comparison if standing it up
costs a dependency. Embedders are callables you supply, so the vector side
is provider-agnostic and tests run on deterministic fakes.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

from .corpus import Chunk

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float                # what the results are ordered by
    bm25: float | None = None   # the scores behind it, where that search ran
    vector: float | None = None


Where = Mapping[str, str]


def _allowed(chunks: Sequence[Chunk], where: Where | None) -> list[int]:
    """The chunks a filter leaves. Applied before ranking, so filtering never costs results."""
    for key in where or ():
        if not any(key in c.metadata for c in chunks):
            raise ValueError(f"no document has '{key}' in its metadata")
    return [i for i, c in enumerate(chunks) if all(c.metadata.get(k) == v for k, v in (where or {}).items())]


def fill_budget(hits: Sequence[Hit], max_words: int) -> list[Hit]:
    """The best hits that fit in `max_words`, stopping at the first that does not."""
    out, used = [], 0
    for hit in hits:
        used += hit.chunk.words
        if used > max_words:
            break
        out.append(hit)
    return out


class BM25Index:
    """Okapi BM25 (k1/b standard defaults)."""

    def __init__(self, chunks: Sequence[Chunk], k1: float = 1.5, b: float = 0.75):
        if not chunks:
            raise ValueError("empty corpus")
        self.chunks = list(chunks)
        self.k1, self.b = k1, b
        self._tf: list[Counter] = [Counter(tokenize(c.text)) for c in self.chunks]
        self._doc_len = [sum(tf.values()) for tf in self._tf]
        self._avg_len = sum(self._doc_len) / len(self._doc_len) or 1.0
        df: Counter = Counter()
        for tf in self._tf:
            df.update(tf.keys())
        n = len(self.chunks)
        # BM25+-style floor keeps idf non-negative for very common terms.
        self._idf = {
            term: max(0.0, math.log((n - d + 0.5) / (d + 0.5) + 1.0))
            for term, d in df.items()
        }

    def _score(self, q_terms: list[str], i: int) -> float:
        tf = self._tf[i]
        s = 0.0
        norm = self.k1 * (1 - self.b + self.b * self._doc_len[i] / self._avg_len)
        for term in q_terms:
            f = tf.get(term, 0)
            if f:
                s += self._idf.get(term, 0.0) * (f * (self.k1 + 1)) / (f + norm)
        return s

    def search(self, query: str, k: int | None = 10, where: Where | None = None) -> list[Hit]:
        q_terms = tokenize(query)
        scored = [(self._score(q_terms, i), self.chunks[i]) for i in _allowed(self.chunks, where)]
        scored.sort(key=lambda t: (-t[0], t[1].id))
        return [Hit(c, s, bm25=s) for s, c in scored[:k] if s > 0]


Embedder = Callable[[list[str]], list[list[float]]]


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


class VectorIndex:
    """Exact cosine search over an embedder you supply. Exact beats
    approximate until your corpus proves otherwise — measure first."""

    def __init__(
        self,
        chunks: Sequence[Chunk],
        embedder: Embedder,
        vectors: list[list[float]] | None = None,  # already computed, from a saved index
    ):
        if not chunks:
            raise ValueError("empty corpus")
        self.chunks = list(chunks)
        self._embedder = embedder
        self.vectors = embedder([c.text for c in self.chunks]) if vectors is None else vectors
        if len(self.vectors) != len(self.chunks):
            raise ValueError(f"the embedder returned {len(self.vectors)} vectors for {len(self.chunks)} chunks")

    def search(self, query: str, k: int | None = 10, where: Where | None = None) -> list[Hit]:
        qv = self._embedder([query])[0]
        if len(qv) != len(self.vectors[0]):
            raise ValueError("the embedder's vectors changed size since the index was built")
        scored = [(_cosine(qv, self.vectors[i]), self.chunks[i]) for i in _allowed(self.chunks, where)]
        scored.sort(key=lambda t: (-t[0], t[1].id))
        return [Hit(c, s, vector=s) for s, c in scored[:k]]


def reciprocal_rank_fusion(
    result_lists: Sequence[Sequence[Hit]], k: int | None = 10, rrf_k: int = 60
) -> list[Hit]:
    """Combine ranked lists by RRF — robust to incomparable score scales,
    which is exactly the situation when fusing BM25 with cosine. Each hit
    keeps the scores it came with, because the fused one means nothing alone."""
    fused: dict[str, float] = {}
    seen: dict[str, Hit] = {}
    for hits in result_lists:
        for rank, hit in enumerate(hits, 1):
            cid = hit.chunk.id
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (rrf_k + rank)
            old = seen.get(cid, hit)
            seen[cid] = Hit(
                hit.chunk,
                0.0,
                bm25=hit.bm25 if old.bm25 is None else old.bm25,
                vector=hit.vector if old.vector is None else old.vector,
            )
    ranked = sorted(fused.items(), key=lambda t: (-t[1], t[0]))
    return [Hit(seen[cid].chunk, score, seen[cid].bm25, seen[cid].vector) for cid, score in ranked[:k]]


class HybridRetriever:
    """BM25 + vectors, fused. The default architecture worth measuring
    against — lexical catches exact terms (names, codes, numbers), vectors
    catch paraphrase; each covers the other's blind spot."""

    def __init__(self, chunks: Sequence[Chunk], embedder: Embedder, vectors: list[list[float]] | None = None):
        self.bm25 = BM25Index(chunks)
        self.vectors = VectorIndex(chunks, embedder, vectors)

    def search(self, query: str, k: int | None = 10, where: Where | None = None) -> list[Hit]:
        # Both sides rank everything, so asking for more results never reorders the first ones.
        lexical = self.bm25.search(query, None, where)
        semantic = self.vectors.search(query, None, where)
        scores = {h.chunk.id: h.bm25 for h in lexical}
        semantic = [Hit(h.chunk, h.score, scores.get(h.chunk.id, 0.0), h.vector) for h in semantic]
        return reciprocal_rank_fusion([lexical, semantic], k)
