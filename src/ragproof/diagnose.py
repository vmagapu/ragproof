"""Why was the evidence missed?

A question is labeled with a quote from the document that answers it. Unlike
a chunk id, a quote stays valid however the documents are split, so the same
questions can test any setup, and each miss can be traced to one cause.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Mapping, Sequence

from .corpus import Chunk, Document
from .retrieval import Hit, fill_budget

FOUND = "found"
NOT_IN_DOCUMENTS = "not in the documents"
SPLIT = "split across chunks"
FILTERED = "removed by a filter"
RANKED_LOW = "ranked too low"
CAUSES = (NOT_IN_DOCUMENTS, SPLIT, FILTERED, RANKED_LOW)

DEFAULT_BUDGET = 1000

# (question, filter) -> every matching chunk, best first
Ranker = Callable[[str, "Mapping[str, str] | None"], Sequence[Hit]]


def _plain(text: str) -> str:
    return " ".join(text.split())


@dataclass(frozen=True)
class Question:
    text: str
    evidence: tuple[str, ...]  # quotes from the documents. Any one of them answers the question
    where: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.text.strip():
            raise ValueError("a question needs text")
        if not self.evidence or not all(_plain(e) for e in self.evidence):
            raise ValueError(f"'{self.text}' needs a quote that answers it")

    def answered_by(self, text: str) -> bool:
        text = _plain(text)
        return any(_plain(e) in text for e in self.evidence)


def load_questions(path: str | Path) -> list[Question]:
    """JSONL: {"question": "...", "evidence": "a quote, or a list of them", "where": {...}}"""
    out: list[Question] = []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        try:
            row = json.loads(line)
            quotes = row["evidence"]
            quotes = (quotes,) if isinstance(quotes, str) else tuple(quotes)
            out.append(Question(row["question"], quotes, row.get("where", {})))
        except (ValueError, KeyError, TypeError, AttributeError) as e:
            raise ValueError(f"{path}:{n}: {type(e).__name__}: {e}") from e
    check_questions(out)
    return out


def check_questions(questions: Sequence[Question]) -> None:
    if not questions:
        raise ValueError("no questions")
    if len({(q.text, tuple(sorted(q.where.items()))) for q in questions}) != len(questions):
        raise ValueError("the same question appears twice, which would count it twice")


@dataclass(frozen=True)
class Outcome:
    question: Question
    cause: str                 # FOUND, or one of CAUSES
    rank: int | None = None    # of the best chunk that holds the evidence
    words_needed: int | None = None  # the budget that would have reached it

    @property
    def found(self) -> bool:
        return self.cause == FOUND

    def __str__(self) -> str:
        detail = ""
        if self.cause == RANKED_LOW:
            if self.rank is None:
                detail = ": it shares no words with the question"
            else:
                detail = f": rank {self.rank}, which needs a budget of {self.words_needed:,} words"
        elif self.cause in (NOT_IN_DOCUMENTS, SPLIT):
            detail = f': "{self.question.evidence[0]}"'
        return f"{self.question.text}\n    {self.cause}{detail}"


def diagnose(
    question: Question,
    documents: Sequence[Document],
    chunks: Sequence[Chunk],
    rank: Ranker,
    budget: int = DEFAULT_BUDGET,
) -> Outcome:
    """Follow the evidence from the documents to the context, and say where it was lost."""
    if budget < 1:
        raise ValueError(f"the word budget must be at least 1, got {budget}")
    hits = rank(question.text, question.where or None)
    place = next((n for n, h in enumerate(hits, 1) if question.answered_by(h.chunk.text)), None)
    if place:
        needed = sum(h.chunk.words for h in hits[:place])
        cause = FOUND if place <= len(fill_budget(hits, budget)) else RANKED_LOW
        return Outcome(question, cause, place, needed)
    if not any(question.answered_by(d.body) for d in documents):
        return Outcome(question, NOT_IN_DOCUMENTS)
    holders = [c for c in chunks if question.answered_by(c.text)]
    if not holders:
        return Outcome(question, SPLIT)
    if not any(all(c.metadata.get(k) == v for k, v in question.where.items()) for c in holders):
        return Outcome(question, FILTERED)
    return Outcome(question, RANKED_LOW)
