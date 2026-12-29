"""Grounded answering: cite or refuse.

The contract: every answer is assembled from numbered context chunks, must
cite them, and when retrieval is too weak to support an answer the system
refuses BEFORE the model is called. An unsupported answer is a worse
failure than no answer — and the refusal is also cheaper.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Sequence

from .retrieval import Hit

Model = Callable[[str], str]

_PROMPT = """Answer the question using ONLY the numbered context below.

Rules:
- Cite every claim with its source number in square brackets, e.g. [1] or [2][3].
- If the context does not contain the answer, reply exactly: INSUFFICIENT CONTEXT
- Do not use knowledge outside the context.

[CONTEXT]
{context}

[QUESTION]
{question}

[ANSWER]"""

_CITATION = re.compile(r"\[(\d+)\]")


@dataclass(frozen=True)
class GroundedAnswer:
    answered: bool
    text: str
    citations: tuple[str, ...]      # chunk ids actually cited
    refusal_reason: str | None = None


def format_context(hits: Sequence[Hit]) -> str:
    return "\n\n".join(f"[{i}] ({h.chunk.id}) {h.chunk.text}" for i, h in enumerate(hits, 1))


def answer(
    question: str,
    hits: Sequence[Hit],
    model: Model,
    min_hits: int = 1,
    min_bm25: float | None = None,
    min_vector: float | None = None,
) -> GroundedAnswer:
    """The retrieval gate runs first: too few hits, or no hit that reaches the
    floor you calibrated, means refuse without spending a model call. A floor
    names its score, because BM25, cosine and fused scores are on different
    scales: a cosine floor of 0.35 would refuse every fused result. Then the citation contract is ENFORCED, not requested:
    an answer with no valid citations is converted to a refusal."""
    weak = None
    if not hits or len(hits) < min_hits:
        weak = f"{len(hits)} hits"
    for name, floor in (("bm25", min_bm25), ("vector", min_vector)):
        if weak or floor is None:
            continue
        scores = [getattr(h, name) for h in hits]
        if None in scores:
            raise ValueError(f"a {name} floor needs hits from a search that has {name} scores")
        if not max(scores) >= floor:
            weak = f"best {name} score {max(scores):.4f} is below {floor}"
    if weak:
        return GroundedAnswer(False, "", (), refusal_reason=f"retrieval too weak: {weak}")

    raw = model(_PROMPT.format(context=format_context(hits), question=question)).strip()

    if raw.upper().startswith("INSUFFICIENT CONTEXT"):
        return GroundedAnswer(False, "", (), refusal_reason="model: insufficient context")

    cited_numbers = {int(n) for n in _CITATION.findall(raw)}
    valid = {n for n in cited_numbers if 1 <= n <= len(hits)}
    if not valid:
        return GroundedAnswer(
            False, "", (), refusal_reason="answer carried no valid citations — rejected"
        )

    return GroundedAnswer(
        answered=True,
        text=raw,
        citations=tuple(hits[n - 1].chunk.id for n in sorted(valid)),
    )
