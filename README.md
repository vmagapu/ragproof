# ragproof

**RAG you can measure — because when a grounded answer is wrong, it's usually the retrieval, and "usually" deserves a number.**

[![tests](https://github.com/vmagapu/ragproof/actions/workflows/ci.yml/badge.svg)](https://github.com/vmagapu/ragproof/actions)

Most RAG content stops at "it retrieved something and the answer sounded right." In production — I run RAG at [MoneyCompass](https://getmoneycompass.com) on PostgreSQL + pgvector, and shipped it at marketplace scale before that — the discipline that matters is different: **retrieval is a measured component with its own regression story, and grounding is an enforced contract: cite or refuse.** This repo is that discipline at its smallest honest size.

## Why did it miss?

Say a support bot gets "Can I return an opened box?" wrong, although your policy covers it. Label the question with a **quote** from the document that answers it:

```json
{"question": "Can I return an opened box?", "evidence": "Opened boxes can be returned within 30 days"}
```

```bash
ragproof compare docs/ questions.jsonl
```

ragproof follows the quote from the document to the context window, and says where it was lost:

| Cause | What to fix |
|---|---|
| not in the documents | The content, or a mistyped quote. The report shows the quote to check |
| split across chunks | Chunk size, overlap, or splitting by structure |
| removed by a filter | The filter, or the document's metadata |
| ranked too low | Search. The report gives the rank, and the word budget that would have reached it |

A quote stays valid however you split the documents. Chunk ids do not, so questions labeled with them cannot compare chunk sizes.

## Which setup is better?

The same command tests several setups on the same questions. The first is the baseline:

```bash
ragproof compare docs/ questions.jsonl \
  --setup "window 200/40" --setup "structure 200 +context" --setup "hybrid window 200/40" --embedder my_app:embed
```

Without `--setup`, it tests the four below. This is real output, from 34 questions, written after reading the text, about the chapters of a [sibling repo](https://github.com/vmagapu/agentic-sdlc-playbook):

```
34 questions, 1,000 words of context each

setup                        chunks  found  change                  misses
bm25 window 200/40               38    74%  baseline                1 not in the documents, 8 ranked too low
bm25 window 200/40 +context      38    74%  +0% (-11% to +11%)      1 not in the documents, 8 ranked too low
bm25 structure 200               53    71%  -3% (-10% to +4%)       1 not in the documents, 9 ranked too low
bm25 structure 200 +context      53    71%  -3% (-10% to +4%)       1 not in the documents, 9 ranked too low

No clear winner: the differences are small enough to be luck. More questions would help.

What 'bm25 window 200/40' missed, and why:
  Can a payment change be merged by an agent alone?
    ranked too low: rank 8, which needs a budget of 1,545 words
  ...
```

- **Every setup gets the same number of words**, 1,000 by default. Comparing the top 5 chunks favors big chunks, because five big chunks hold more text.
- **"No clear winner" is an answer.** Each change has a 95% interval, widened for the number of setups tried, because trying many makes a lucky one likely. With few questions, most differences are not proven.
- **Use real questions from users.** Questions written in the document's own words score high and tell you little.

A setup is `[bm25|vector|hybrid] window|structure SIZE[/OVERLAP] [+context]`:

- `window` slides over words. `structure` follows headings, paragraphs, list items and tables. It never mixes two sections, and repeats the header row in every piece of a table. It understands Markdown with `#` headings.
- `+context` puts the document title and headings in front of each chunk, so search can match them. Those words count toward the budget.

Structure and context sound better, and in this small test they were not proven better. That is why they are options. Measure them on your own documents.

## Search a saved index

```bash
ragproof index docs/ --split structure --context --out index.db
ragproof search index.db "Can I return an opened box?" --where region=EU --docs docs/
```

The index is one SQLite file. It refuses a different embedder, and warns when the documents changed. Metadata comes from `key: value` lines between two `---` lines at the top of a file. Filters apply before ranking, so a filtered search still fills its budget. Every chunk knows its headings and its exact position in the source.

## Cite or refuse

Grounding is a contract, enforced. The answer path refuses *before* the model call when retrieval is too weak, requires citations against the numbered context, and **turns an answer with no valid citation into a refusal**:

```python
result = answer(question, hits, model, min_vector=0.35)
if result.answered:
    print(result.text, result.citations)   # ('returns.md#3', 'returns.md#7')
else:
    print(result.refusal_reason)           # "retrieval too weak: best vector score 0.2100 is below 0.35"
```

A floor names its score, `min_bm25` or `min_vector`, because the scores are on different scales. One valid citation is enough for now: checking every claim is planned for v0.3.

## What's inside

| Module | What it does |
|---|---|
| `corpus` | Reads documents and splits them, by words or by structure |
| `retrieval` | Pure-Python Okapi BM25 · exact-cosine vector index over any embedder callable · hybrid fusion via reciprocal rank fusion |
| `diagnose` | Finds the cause of each miss |
| `compare` | Tests setups on the same questions and word budget |
| `store` | The saved index |
| `answer` | The retrieval gate + the citation contract |
| `metrics` | recall@k, hit_rate@k and MRR over labeled chunk ids, for when the chunks are fixed |

Design choices worth arguing about (please do): **BM25 is implemented, not imported** — it's the baseline every vector index must beat, and you can't demand that comparison if standing it up costs a dependency. **Exact search over approximate** until your corpus proves otherwise — measure first. **RRF for fusion** because BM25 scores and cosine similarities live on incomparable scales. **Embedders are callables** — provider-agnostic, and the tests run on a deterministic fake with no network.

## Install

```bash
pip install git+https://github.com/vmagapu/ragproof                         # zero dependencies
pip install "ragproof[compare] @ git+https://github.com/vmagapu/ragproof"   # + evalgate, to compare setups
```

### Moving from v0.1

- `answer(min_top_score=...)` is replaced by `min_bm25` and `min_vector`. The old floor was compared with the fused score in hybrid search, so the documented 0.35 refused everything.
- Chunk text keeps its original line breaks, instead of joining all words with spaces.
- Hybrid search ranks every chunk before cutting to `k`, so the order can differ slightly from v0.1.

## The family

This is the retrieval leg of a set of small, zero-dependency pieces extracted from the same production philosophy: [finance-engines-mcp](https://github.com/vmagapu/finance-engines-mcp) (deterministic tools for model judgment) · [evalgate](https://github.com/vmagapu/evalgate) (eval gates — point it at `answer()` outputs for the answer-quality side) · [modelgate](https://github.com/vmagapu/modelgate) (the metered model call behind `Model`) · [agentic-sdlc-playbook](https://github.com/vmagapu/agentic-sdlc-playbook) (how an organization adopts all of this). The model gets judgment; deterministic code gets the numbers; everything gets measured.

— [Vish Magapu](https://vmagapu.github.io) · MIT
