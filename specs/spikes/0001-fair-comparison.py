"""SPIKE for spec 0001. Reference only: it never ships, and nothing imports it.

Question: can ragproof compare chunk sizes fairly, and say why it missed?
Answer: yes, if questions are labeled with a quote, and every setup gets the
same number of words. Counting the top 5 chunks favors big chunks, because
5 big chunks hold more text. On this corpus the two methods disagree: 400-word
chunks come first by top 5, and behind 200-word chunks at every budget from 600
to 2,000 words. The gap shrinks as the budget grows, and no setup is a proven winner
at 1,000 words.

PROVES THE APPROACH: Q labels by quote, and run() fills a word budget and
names the cause of each miss.
SHORTCUTS: BM25 only, a crude structural() splitter, one small corpus, and
34 questions Claude wrote after reading it. Do not quote the scores as a benchmark.

Run, with ragproof and evalgate installed, on agentic-sdlc-playbook at 6cd05ad:
  python specs/spikes/0001-fair-comparison.py path/to/agentic-sdlc-playbook/playbook 1000
"""
import re, sys
from pathlib import Path
from ragproof.corpus import Chunk, chunk_document
from ragproof.retrieval import BM25Index
from evalgate.stats import mean_interval

DOCS = {p.stem: p.read_text() for p in sorted(Path(sys.argv[1]).glob("*.md"))}
BUDGET = int(sys.argv[2])
Q = [  # (question, evidence quoted from the source)
("Who decides the risk level, the author or the files?", "Tiering is determined by what the change touches, not by what the author intends."),
("What review does a database schema change need?", "Full review by a code owner **+ eval gate**"),
("Can a payment change be merged by an agent alone?", "Agent drafts only; may not self-iterate on secured paths"),
("Who may raise a tier during review?", "let any reviewer *escalate* a tier with one click, no justification required"),
("What do auditors want recorded about agent work?", "**immutable record of what the agent proposed vs. what a human changed**"),
("How many eval cases should we start with?", "50 honest cases beat 5,000 synthetic ones"),
("What should happen to evals after an outage?", "*each production failure becomes a case before the fix merges*"),
("When must an LLM grader be measured again?", "re-calibrated whenever the judge's model or prompt changes"),
("What does overriding a failing gate require?", "named owner, written rationale, expiry date, visible to everyone"),
("When should the full evaluation suite run?", "smoke evals per commit, full suites pre-merge for gated tiers, exhaustive suites nightly"),
("Is it fine to rerun evals until they succeed?", "Rerunning until green, switching judges mid-stream, or trimming embarrassing cases are the eval-era equivalents of deleting failing tests."),
("Whose credentials should an agent use?", "credentials scoped to the task, never the engineer's own"),
("How often does the governance group meet?", "Monthly, one hour, decision-makers only"),
("How do we stop runaway API costs?", "Caps enforce *before* the call on runaway paths."),
("Should governance come before enabling teams?", "Teams instinctively govern first and enable second"),
("How is prompt injection handled?", "untrusted content never becomes instructions on secured paths"),
("How long is the pilot with the first teams?", "Phase 1 — Lighthouse (6–8 weeks)"),
("Which teams should go first?", "a respected skeptic-curious tech lead"),
("Why do mandates fail?", "usage curves that collapse the week attention moves elsewhere"),
("What makes a playbook trustworthy?", "A playbook without documented failures reads as marketing and is discarded as marketing."),
("How should training be organized?", "**Enablement by role, not by tool.**"),
("How much history do we need before starting?", "Capture 8–12 weeks of pre-rollout data before any lighthouse team starts."),
("Can we track AI usage of each engineer?", "**3. Team-level, never individual.**"),
("Does productivity fall at first?", "Weeks 2–6 of any team's onboarding typically *degrade* throughput while habits rebuild."),
("What replaces cost per story point?", "Replace with total cost per merged change, by tier: people, model spend and eval spend"),
("How long should a specification be?", "One page is a limit, not a target."),
("Can the prototype code be shipped?", "**The spike never ships.**"),
("What if the spec turns out to be wrong halfway?", "**Stop and re-scope.** Do not edit the spec to match what the code turned out to do and carry on."),
("Do we keep sprints?", "**keep the sprint, change what flows through it, and do not drop Scrum on day one.**"),
("What is the scrum master's job now?", "Watches the new bottlenecks: the review queue and the decision queue"),
("What happens to velocity?", "Retire them once cycle time by tier and change failure rate are in place."),
("Which decisions always stay with people?", "Three gates stay human, permanently"),
("What does a manager do now?", "growing judgment in their people, and making priority calls"),
("How many vacation days do engineers get?", "Engineers get 25 days of vacation"),  # not in the corpus
]
norm = lambda s: " ".join(s.split())
def window(size, overlap): return [c for d, t in DOCS.items() for c in chunk_document(d, t, size, overlap)]
def structural(size):
    """SHORTCUT: headings start a chunk, blocks are never cut."""
    out = []
    for d, t in DOCS.items():
        head, buf, n = "", [], 0
        def flush():
            nonlocal buf
            if buf: out.append(Chunk(f"{d}#{len(out)}", d, norm(head + " " + " ".join(buf)), len(out)))
            buf = []
        for b in re.split(r"\n\s*\n|\n(?=- |\d\. )", t):
            if b.startswith("#"): flush(); head = b; continue
            if buf and len(" ".join(buf + [b]).split()) > size: flush()
            buf.append(b)
        flush()
    return out
def run(chunks, k=None, budget=None):
    idx, got, why = BM25Index(chunks), [], []
    for q, ev in Q:
        ev = norm(ev); hits = idx.search(q, len(chunks)); used, kept = 0, []
        for h in hits:
            w = len(h.chunk.text.split())
            if k and len(kept) == k or budget and used + w > budget: break
            kept.append(h); used += w
        ok = any(ev in h.chunk.text for h in kept); got.append(float(ok))
        rank = next((i for i, h in enumerate(hits, 1) if ev in h.chunk.text), None)
        why.append("found" if ok else "not in corpus" if not any(ev in norm(t) for t in DOCS.values())
                   else "split" if not any(ev in c.text for c in chunks) else "no shared words" if rank is None else "ranked low")
    return got, why
from collections import Counter
C = {f"window {s}/{o}": window(s, o) for s, o in ((40,0),(40,8),(100,0),(100,20),(200,40),(400,80))} | {f"structure {s}": structural(s) for s in (100, 200)}
print(f"{'':16}{'chunks':>7}{'top 5':>8}{f'{BUDGET} words':>11}   why, at {BUDGET} words")
R = {}
for name, ch in C.items():
    a, _ = run(ch, k=5); b, why = run(ch, budget=BUDGET); R[name] = b
    print(f"{name:16}{len(ch):7}{sum(a)/len(a):8.0%}{sum(b)/len(b):11.0%}   {dict(Counter(why))}")
print("\nchange against window 200/40, at the same budget")
for name in C: print(f"{name:16}", mean_interval([x - y for x, y in zip(R[name], R['window 200/40'])]))
