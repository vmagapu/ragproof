"""Run the same questions against several setups, and say which is really better.

Every setup gets the same number of words. Counting chunks instead would
favor big ones, because five big chunks hold more text than five small ones.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Sequence

from .corpus import Chunk, Chunking, Document, split_all
from .diagnose import CAUSES, DEFAULT_BUDGET, Outcome, Question, check_questions, diagnose
from .retrieval import BM25Index, Embedder, HybridRetriever, VectorIndex

MODES = ("bm25", "vector", "hybrid")
MIN_QUESTIONS = 10  # below this, a lucky streak looks like certainty

_SETUP = re.compile(r"(?:(bm25|vector|hybrid) )?(window|structure) (\d+)(?:/(\d+))?( \+context)?")


@dataclass(frozen=True)
class Setup:
    chunking: Chunking = Chunking(overlap_words=40)
    mode: str = "bm25"

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"unknown search '{self.mode}'. Use {', '.join(MODES)}")

    def __str__(self) -> str:
        return f"{self.mode} {self.chunking}"


def parse_setup(text: str) -> Setup:
    """`window 200/40`, `structure 200 +context` or `hybrid window 100`."""
    m = _SETUP.fullmatch(" ".join(text.split()))
    if not m:
        raise ValueError(f"cannot read setup '{text}'. Examples: 'window 200/40', 'hybrid structure 200 +context'")
    return Setup(Chunking(m[2], int(m[3]), int(m[4] or 0), bool(m[5])), m[1] or "bm25")


Retriever = BM25Index | VectorIndex | HybridRetriever


def build(
    chunks: Sequence[Chunk], mode: str, embedder: Embedder | None = None, vectors: list[list[float]] | None = None
) -> Retriever:
    if mode == "bm25":
        return BM25Index(chunks)
    if embedder is None:
        raise ValueError(f"{mode} search needs an embedder")
    return (VectorIndex if mode == "vector" else HybridRetriever)(chunks, embedder, vectors)


@dataclass(frozen=True)
class Result:
    setup: Setup
    chunks: int
    outcomes: tuple[Outcome, ...]

    @property
    def found_rate(self) -> float:
        return sum(o.found for o in self.outcomes) / len(self.outcomes)

    @property
    def causes(self) -> dict[str, int]:
        counts = Counter(o.cause for o in self.outcomes)
        return {c: counts[c] for c in CAUSES if counts[c]}

    @property
    def misses(self) -> tuple[Outcome, ...]:
        return tuple(o for o in self.outcomes if not o.found)


def evaluate(
    setup: Setup,
    documents: Sequence[Document],
    questions: Sequence[Question],
    budget: int = DEFAULT_BUDGET,
    embedder: Embedder | None = None,
) -> Result:
    check_questions(questions)
    if setup.chunking.max_words > budget:
        raise ValueError(f"'{setup}' makes chunks that do not fit in a budget of {budget} words")
    chunks = split_all(documents, setup.chunking)
    retriever = build(chunks, setup.mode, embedder)

    def rank(text, where):
        return retriever.search(text, None, where)

    return Result(setup, len(chunks), tuple(diagnose(q, documents, chunks, rank, budget) for q in questions))


@dataclass(frozen=True)
class Change:
    """How much more often a setup found the evidence than the baseline did."""

    mean: float
    low: float
    high: float

    def __str__(self) -> str:
        return f"{self.mean:+.0%} ({self.low:+.0%} to {self.high:+.0%})"


@dataclass(frozen=True)
class Comparison:
    budget: int
    results: tuple[Result, ...]  # the first is the baseline
    changes: tuple[Change, ...]  # one for each of the others

    @property
    def questions(self) -> int:
        return len(self.results[0].outcomes)

    def _proven(self, better: bool) -> list[Result]:
        if self.questions < MIN_QUESTIONS:
            return []
        pairs = zip(self.results[1:], self.changes)
        return [r for r, c in pairs if (c.low > 1e-9 if better else c.high < -1e-9)]

    @property
    def better(self) -> list[Result]:
        """Setups that are better than the baseline by more than luck explains, best first."""
        return sorted(self._proven(better=True), key=lambda r: -r.found_rate)

    @property
    def worse(self) -> list[Result]:
        return self._proven(better=False)

    def verdict(self) -> str:
        base = self.results[0].setup
        if self.questions < MIN_QUESTIONS:
            return f"No clear winner: {self.questions} questions are too few to tell a change from luck."
        if self.better:
            return f"Better than '{base}': " + ", ".join(f"'{r.setup}'" for r in self.better) + "."
        if len(self.worse) == len(self.changes):
            return f"'{base}' is better than every other setup here."
        text = "No clear winner: the differences are small enough to be luck. More questions would help."
        if self.worse:
            text += f" Worse than '{base}': " + ", ".join(f"'{r.setup}'" for r in self.worse) + "."
        return text


def compare(
    setups: Sequence[Setup],
    documents: Sequence[Document],
    questions: Sequence[Question],
    budget: int = DEFAULT_BUDGET,
    embedder: Embedder | None = None,
) -> Comparison:
    """The first setup is the baseline. Trying many setups makes a lucky one
    likely, so each interval is widened until all of them hold together 95% of the time."""
    if len(setups) < 2:
        raise ValueError("a comparison needs at least two setups")
    if len(set(setups)) != len(setups):
        raise ValueError("the same setup appears twice")
    try:
        from evalgate.stats import mean_interval, t_critical
    except ImportError as e:
        raise RuntimeError("comparing setups needs evalgate: install ragproof[compare]") from e

    results = tuple(evaluate(s, documents, questions, budget, embedder) for s in setups)
    confidence = 1 - 0.05 / (len(setups) - 1)
    base = [o.found for o in results[0].outcomes]
    changes = []
    for r in results[1:]:
        interval = mean_interval([o.found - b for o, b in zip(r.outcomes, base)])
        half = t_critical(interval.n - 1, confidence) * interval.sd / interval.n**0.5 if interval.n > 1 else 1.0
        changes.append(Change(interval.mean, max(-1.0, interval.mean - half), min(1.0, interval.mean + half)))
    return Comparison(budget, results, tuple(changes))
