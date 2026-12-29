"""One section per acceptance criterion of spec 0001. No model, no network."""

import hashlib
import json
import random
import sqlite3
import subprocess
import sys
import warnings

import pytest

from ragproof import cli
from ragproof.answer import answer
from ragproof.compare import Comparison, Result, Setup, compare, evaluate, parse_setup
from ragproof.corpus import Chunking, Document, count_words, load_documents, parse_document, split, split_all
from ragproof.diagnose import (
    FILTERED,
    FOUND,
    NOT_IN_DOCUMENTS,
    RANKED_LOW,
    SPLIT,
    Outcome,
    Question,
    diagnose,
    load_questions,
)
from ragproof.retrieval import BM25Index, Hit, HybridRetriever, fill_budget, tokenize
from ragproof.store import Index, StaleIndexWarning


def embed(texts, salt=""):
    out = []
    for t in texts:
        v = [0.1] * 32
        for token in tokenize(t):
            v[int(hashlib.md5((salt + token).encode()).hexdigest(), 16) % 32] += 1.0
        out.append(v)
    return out


def other_embedder(texts):
    return embed(texts, salt="other")


def filler(n, word="filler"):
    return " ".join(f"{word}{i}" for i in range(n))


POLICY = parse_document(
    "returns.md",
    """---
title: Returns policy
region: EU
---
Welcome to our shop.

## Opened items

Opened boxes can be returned within 30 days
if you have the receipt.

- Bring the receipt.
- Bring the box.

### Fees

| Item | Fee | Notes |
|---|---|---|
| Phone | 10 EUR | Charged once per phone |
| Laptop | 25 EUR | Charged once per laptop |
| Cable | none | Keep the cable |

## Shipping

```
# not a heading
```

We pay for the return label.
""",
)


# ---------- AC1 and AC2 ----------


def _diagnose(quote, *, budget=1000, chunking=Chunking("structure", 40), where=None, docs=(POLICY,), text="opened boxes"):
    chunks = split_all(docs, chunking)
    index = BM25Index(chunks)
    question = Question(text, (quote,), where or {})
    return diagnose(question, docs, chunks, lambda q, w: index.search(q, None, w), budget)


def test_each_miss_gets_its_own_cause():  # proves: 0001-AC1
    quote = "Opened boxes can be returned within 30 days"
    assert _diagnose(quote).cause == FOUND
    assert _diagnose("Opened boxes can be returned within 90 days").cause == NOT_IN_DOCUMENTS
    assert _diagnose(quote, chunking=Chunking("window", 5)).cause == SPLIT
    us = Document("us.md", "Opened boxes are final sale.", {"region": "US"})
    assert _diagnose(quote, docs=(POLICY, us), where={"region": "US"}).cause == FILTERED
    assert _diagnose("We pay for the return label", text="opened boxes").cause == RANKED_LOW


def test_ranked_too_low_reports_the_rank_and_the_budget_that_would_reach_it():  # proves: 0001-AC1
    docs = [Document(f"d{i}", "refund " * (5 - i) + filler(10)) for i in range(4)] + [Document("z", "refund rule is here " + filler(30))]
    out = _diagnose("rule is here", docs=docs, text="refund", budget=30)
    assert out.cause == RANKED_LOW and out.rank == 5
    assert _diagnose("rule is here", docs=docs, text="refund", budget=out.words_needed).cause == FOUND
    assert _diagnose("rule is here", docs=docs, text="refund", budget=out.words_needed - 1).cause == RANKED_LOW


def test_sharing_no_words_is_explained():  # proves: 0001-AC1
    out = _diagnose("We pay for the return label", text="zebra")
    assert out.cause == RANKED_LOW and out.rank is None
    assert "shares no words" in str(out)


@pytest.mark.parametrize("kind", ["window", "structure"])
def test_spacing_and_line_breaks_in_a_quote_do_not_matter(kind):  # proves: 0001-AC2
    for quote in ("within 30 days if you have", "within  30\n\n days\tif you have "):
        assert _diagnose(quote, chunking=Chunking(kind, 60)).cause == FOUND


def test_one_question_can_test_any_way_of_splitting():  # proves: 0001-AC2
    question = [Question("opened boxes", ("within 30 days",))]
    for setup in ("window 30/10", "window 200", "structure 25", "structure 200 +context"):
        assert evaluate(parse_setup(setup), [POLICY], question).found_rate == 1.0, setup


@pytest.mark.parametrize("row", ['{"question": "q"}', '{"question": "q", "evidence": " "}', '{"question": "q", "evidence": []}', "nope", "[]"])
def test_unusable_questions_are_refused(tmp_path, row):  # proves: 0001-AC2
    (tmp_path / "q.jsonl").write_text(row)
    with pytest.raises(ValueError, match="q.jsonl:1"):
        load_questions(tmp_path / "q.jsonl")


# ---------- AC3 ----------


def test_every_setup_fills_the_same_word_budget():  # proves: 0001-AC3
    # The evidence always ranks second, behind a chunk full of the search word.
    docs = [Document("a", "refund " * 100), Document("b", "refund rule is here " + filler(96))]
    question = [Question("refund", ("rule is here",))]
    assert evaluate(parse_setup("window 100"), docs, question, 199).found_rate == 0.0
    assert evaluate(parse_setup("window 100"), docs, question, 200).found_rate == 1.0


def test_budget_stops_at_the_first_chunk_that_does_not_fit():  # proves: 0001-AC3
    hits = BM25Index(split_all([Document("a", "x " * 60), Document("b", "x " + filler(80)), Document("c", "x " + filler(90, "y"))])).search("x", None)
    assert [h.chunk.doc_id for h in fill_budget(hits, 150)] == ["a", "b"]
    assert [h.chunk.doc_id for h in fill_budget(hits, 141)] == ["a", "b"]
    assert [h.chunk.doc_id for h in fill_budget(hits, 140)] == ["a"]


def test_chunks_bigger_than_the_budget_are_refused():  # proves: 0001-AC3
    with pytest.raises(ValueError, match="do not fit"):
        evaluate(parse_setup("window 500"), [POLICY], [Question("q", ("30 days",))], 400)


# ---------- AC4 ----------


def _corpus(n, broken):
    """n rules. A window of 10 words cuts the first `broken` of them in half."""
    docs, questions = [], []
    for i in range(n):
        lead = 7 if i < broken else 0
        docs.append(Document(f"d{i:03}", f"{filler(lead)} topic{i} rule number {i} applies {filler(12)}".strip()))
        questions.append(Question(f"topic{i}", (f"topic{i} rule number {i} applies",)))
    return docs, questions


WHOLE, CUT = parse_setup("window 200"), parse_setup("window 10")


def test_a_real_difference_names_a_winner():  # proves: 0001-AC4
    result = compare([CUT, WHOLE], *_corpus(40, 20))
    assert [r.setup for r in result.better] == [WHOLE]
    assert result.changes[0].mean == 0.5 and 0 < result.changes[0].low < 0.5 < result.changes[0].high
    assert "Better than 'bm25 window 10'" in result.verdict()
    assert "is better than every other setup" in compare([WHOLE, CUT], *_corpus(40, 20)).verdict()


def test_a_small_difference_names_no_winner():  # proves: 0001-AC4
    result = compare([CUT, WHOLE], *_corpus(40, 2))
    assert result.results[1].found_rate > result.results[0].found_rate
    assert result.better == [] and "No clear winner" in result.verdict()


def test_too_few_questions_name_no_winner():  # proves: 0001-AC4
    result = compare([CUT, WHOLE], *_corpus(9, 9))
    assert result.changes[0].mean == 1.0
    assert result.better == [] and "9 questions are too few" in result.verdict()


def test_intervals_widen_with_the_number_of_setups():  # proves: 0001-AC4
    data = _corpus(40, 6)
    two = compare([CUT, WHOLE], *data)
    many = compare([CUT, WHOLE, *(parse_setup(f"window {n}") for n in range(300, 320))], *data)
    assert two.changes[0].mean == many.changes[0].mean
    assert two.changes[0].low > 0 > many.changes[0].low  # the same evidence no longer singles it out


def test_equal_setups_rarely_produce_a_winner(monkeypatch):  # proves: 0001-AC4
    rng = random.Random(1)
    questions = [Question(f"q{i}", ("x",)) for i in range(40)]
    setups = [parse_setup(f"window {n}") for n in range(10, 16)]

    def luck(setup, documents, qs, budget, embedder):
        return Result(setup, 1, tuple(Outcome(q, FOUND if rng.random() < 0.7 else SPLIT) for q in qs))

    monkeypatch.setattr("ragproof.compare.evaluate", luck)
    wins = sum(bool(compare(setups, [], questions).better) for _ in range(300))
    assert wins / 300 <= 0.05


# ---------- AC5 and AC6 ----------


def _blocks(size):
    return split(POLICY, Chunking("structure", size))


@pytest.mark.parametrize("size", [1, 5, 12, 20, 40, 1000])
def test_structure_never_mixes_sections_and_loses_nothing(size):  # proves: 0001-AC5
    chunks = _blocks(size)
    borders = [POLICY.text.index(h) for h in ("## Opened", "### Fees", "## Shipping")]
    for c in chunks:
        assert not any(c.start < b < c.end for b in borders)
    kept = "".join(POLICY.text[c.start : c.end] for c in chunks)
    assert "".join(kept.split()) == "".join(POLICY.body.split())


def test_paragraphs_and_rows_stay_whole_when_they_fit():  # proves: 0001-AC5
    whole = ["Opened boxes can be returned within 30 days\nif you have the receipt.", "| Laptop | 25 EUR | Charged once per laptop |"]
    for text in whole:
        size = count_words(text)
        assert any(text in c.text for c in _blocks(size)), text
        assert not any(text in c.text for c in _blocks(size - 1)), text


def test_every_table_chunk_repeats_the_header():  # proves: 0001-AC5
    rows = [c for c in _blocks(20) if "EUR" in c.text or "cable" in c.text]
    assert len(rows) > 1
    for c in rows:
        assert c.text.count("| Item | Fee | Notes |\n|---|---|---|\n") == 1


def test_table_right_under_a_paragraph_is_still_a_table():  # proves: 0001-AC5
    doc = Document("d", "The fees are:\n| Item | Fee |\n|---|---|\n" + "\n".join(f"| thing{i} | {i} |" for i in range(20)))
    chunks = split(doc, Chunking("structure", 12))
    assert all(c.text.startswith("| Item | Fee |") for c in chunks if "thing" in c.text)
    assert all(any(f"| thing{i} | {i} |" in c.text for c in chunks) for i in range(20))


@pytest.mark.parametrize("chunking", ["window 7/3", "window 200", "structure 5", "structure 12", "structure 200 +context"])
def test_positions_and_headings_are_exact(chunking):  # proves: 0001-AC6
    chunks = split(POLICY, parse_setup(chunking).chunking)
    for c in chunks:
        assert c.end > c.start >= POLICY.start
        assert c.text.endswith(POLICY.text[c.start : c.end])
    at = {POLICY.text.index(t): h for t, h in (
        ("Welcome", ()), ("Opened boxes", ("Opened items",)), ("| Laptop", ("Opened items", "Fees")), ("We pay", ("Shipping",)),
    )}  # fmt: skip
    if chunking == "structure 5":
        for position, headings in at.items():
            assert next(c for c in chunks if c.start <= position < c.end).headings == headings


def test_positions_survive_windows_line_endings(tmp_path):  # proves: 0001-AC6
    raw = POLICY.text.replace("\n", "\r\n").encode()
    (tmp_path / "a.md").write_bytes(raw)
    doc = load_documents(tmp_path)[0]
    assert doc.title == "Returns policy" and doc.metadata["region"] == "EU"
    for c in split(doc, Chunking("structure", 12)):
        assert c.text.endswith(raw.decode()[c.start : c.end])


# ---------- AC7 ----------


@pytest.mark.parametrize("embedder", [None, embed])
def test_saved_index_gives_the_same_results(tmp_path, embedder):  # proves: 0001-AC7
    fresh = Index.build([POLICY], Chunking("structure", 12, context=True), embedder)
    fresh.save(tmp_path / "i.db")
    loaded = Index.load(tmp_path / "i.db", embedder, [POLICY])
    assert loaded.chunking == fresh.chunking
    for q in ("opened boxes", "laptop fee", "return label"):
        assert loaded.search(q, None) == fresh.search(q, None) != []


def test_another_embedder_is_refused(tmp_path):  # proves: 0001-AC7
    Index.build([POLICY], embedder=embed).save(tmp_path / "v.db")
    Index.build([POLICY]).save(tmp_path / "b.db")
    for path, embedder in (("v.db", other_embedder), ("v.db", None), ("b.db", embed), ("v.db", lambda ts: [[1.0]] * len(ts))):
        with pytest.raises(ValueError, match="embedder"):
            Index.load(tmp_path / path, embedder)


def test_changed_documents_warn(tmp_path):  # proves: 0001-AC7
    path = tmp_path / "i.db"
    Index.build([POLICY]).save(path)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        Index.load(path, documents=[POLICY])
    for now in ([Document("returns.md", "new")], [POLICY, Document("new.md", "x")], [Document("other.md", POLICY.text)]):
        with pytest.warns(StaleIndexWarning):
            Index.load(path, documents=now)


def test_saving_never_overwrites_another_file(tmp_path):  # proves: 0001-AC7
    (tmp_path / "notes.txt").write_text("mine")
    with sqlite3.connect(tmp_path / "app.db") as db:
        db.execute("CREATE TABLE t (x)")
    index = Index.build([POLICY])
    for name in ("notes.txt", "app.db"):
        before = (tmp_path / name).read_bytes()
        with pytest.raises(ValueError, match="left alone"):
            index.save(tmp_path / name)
        assert (tmp_path / name).read_bytes() == before
    index.save(tmp_path / "i.db")
    index.save(tmp_path / "i.db")  # but an index can be replaced


# ---------- AC8 and AC9 ----------


@pytest.mark.parametrize("mode", ["bm25", "vector", "hybrid"])
def test_a_filter_does_not_cost_results(mode):  # proves: 0001-AC8
    docs = [Document(f"us{i}", "refund refund refund " + filler(5), {"region": "US"}) for i in range(50)]
    docs += [Document(f"eu{i}", "refund " + filler(20), {"region": "EU"}) for i in range(5)]
    hits = Index.build(docs, embedder=embed).search("refund", 5, {"region": "EU"}, mode)
    assert len(hits) == 5 and all(h.chunk.metadata["region"] == "EU" for h in hits)


def test_a_filter_on_unknown_metadata_is_an_error():  # proves: 0001-AC8
    with pytest.raises(ValueError, match="'regoin'"):
        Index.build([POLICY]).search("boxes", where={"regoin": "EU"})


def test_hybrid_keeps_both_scores():  # proves: 0001-AC9
    chunks = split(POLICY, Chunking("structure", 12))
    hybrid = HybridRetriever(chunks, embed)
    lexical = {h.chunk.id: h.score for h in hybrid.bm25.search("opened boxes", None)}
    semantic = {h.chunk.id: h.score for h in hybrid.vectors.search("opened boxes", None)}
    hits = hybrid.search("opened boxes", None)
    assert len(hits) == len(chunks)
    for h in hits:
        assert h.bm25 == lexical.get(h.chunk.id, 0.0) and h.vector == semantic[h.chunk.id]
    assert hybrid.search("opened boxes", 3) == hits[:3]


def test_asking_for_more_results_never_reorders_the_first_ones():
    # b is 3rd in both rankings, so it wins overall, but only if both are read past the 2nd place.
    docs = [Document(name, name) for name in "abcdef"]
    hybrid = HybridRetriever(split_all(docs), embed)
    order = {"bm25": "acbdef", "vectors": "febdca"}
    for side, names in order.items():
        ranked = [Hit(c, 1.0) for n in names for c in hybrid.bm25.chunks if c.doc_id == n]
        getattr(hybrid, side).search = lambda q, k=None, where=None, ranked=ranked: ranked[:k]
    assert [h.chunk.doc_id for h in hybrid.search("q", 1)] == [hybrid.search("q", None)[0].chunk.doc_id] == ["b"]


def test_refusal_floor_names_its_score():  # proves: 0001-AC9
    hits = HybridRetriever(split(POLICY, Chunking("structure", 12)), embed).search("opened boxes", 5)

    def model(prompt):
        return "Yes [1]."

    assert hits[0].score < 0.35  # the v0.1 floor would have refused this good result
    assert answer("q", hits, model, min_vector=0.35).answered
    assert "best vector score" in answer("q", hits, model, min_vector=0.99).refusal_reason
    assert "best bm25 score" in answer("q", hits, model, min_bm25=99, min_vector=0.35).refusal_reason
    with pytest.raises(ValueError, match="vector floor"):
        answer("q", BM25Index([h.chunk for h in hits]).search("opened"), model, min_vector=0.35)


# ---------- AC11 ----------


@pytest.mark.parametrize("kind", ["window", "structure"])
def test_title_and_headings_are_searched(kind):  # proves: 0001-AC11
    plain, context = (split_all([POLICY], Chunking(kind, 12, context=c)) for c in (False, True))
    fee = next(c for c in context if "Laptop" in c.text)
    assert fee.text.startswith("Returns policy > Opened items > Fees\n")
    assert [(c.start, c.end) for c in plain] == [(c.start, c.end) for c in context]
    assert BM25Index(plain).search("policy") == [] and len(BM25Index(context).search("policy", None)) == len(context)


def test_title_is_not_repeated_when_it_is_the_first_heading():  # proves: 0001-AC11
    doc = Document("d.md", "# Returns\n\n## Fees\n\nTen euros.")
    assert split(doc, Chunking("structure", 50, context=True))[-1].text.startswith("Returns > Fees\n")
    assert split(Document("d.md", "Ten euros."), Chunking(context=True))[0].text == "d.md\nTen euros."


def test_context_words_count_toward_the_budget():  # proves: 0001-AC11
    doc = Document("d", "refund rule is here " + filler(16), {"title": filler(10, "title")})
    question = [Question("refund", ("rule is here",))]
    assert evaluate(parse_setup("window 20"), [doc], question, 20).found_rate == 1.0
    assert evaluate(parse_setup("window 20 +context"), [doc], question, 29).found_rate == 0.0
    assert evaluate(parse_setup("window 20 +context"), [doc], question, 30).found_rate == 1.0


def test_compare_can_test_context():  # proves: 0001-AC11
    docs = [Document(f"d{i:02}", f"The limit is {filler(3, f'n{i}x')}.", {"title": f"Product{i}"}) for i in range(20)]
    docs.append(Document("noise", " ".join(f"product{i}" for i in range(20)) + filler(100)))
    questions = [Question(f"limit for product{i}", (f"The limit is n{i}x0",)) for i in range(20)]
    result = compare([parse_setup("structure 150"), parse_setup("structure 150 +context")], docs, questions, 150)
    assert [str(r.setup) for r in result.better] == ["bm25 structure 150 +context"]


# ---------- AC10 ----------


@pytest.mark.parametrize("text", ["window", "structure 200/40", "window 10/10", "window 0", "magic 5", "hybrid", "window 200 +contextual"])
def test_unreadable_setups_are_refused(text):
    with pytest.raises(ValueError):
        parse_setup(text)


def test_setup_names_can_be_read_back():
    for s in (Setup(), Setup(Chunking("structure", 100, context=True), "hybrid"), Setup(Chunking("window", 50))):
        assert parse_setup(str(s)) == s


@pytest.fixture
def folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.delitem(sys.modules, "embedders", raising=False)
    (tmp_path / "docs" / "sub").mkdir(parents=True)
    (tmp_path / "docs" / "sub" / "returns.md").write_text(POLICY.text)
    (tmp_path / "docs" / "us.md").write_text("---\nregion: US\n---\nOpened boxes are final sale.\n")
    (tmp_path / "embedders.py").write_text(
        "def good(ts): return [[float(len(t)), 1.0 + t.count('e')] for t in ts]\ndef down(ts): raise ConnectionError('503')\n"
    )
    rows = [("opened boxes", "within 30 days"), ("laptop fee", "| 25 EUR"), ("opening hours", "We open at nine")]
    (tmp_path / "q.jsonl").write_text("".join(json.dumps({"question": q, "evidence": e}) + "\n" for q, e in rows))
    return tmp_path


def test_commands_work_together(folder, capsys):  # proves: 0001-AC10
    assert cli.main(["index", "docs", "--split", "structure", "--max-words", "40", "--embedder", "embedders:good"]) == 0
    search = ["search", "index.db", "opened boxes", "--embedder", "embedders:good", "--docs", "docs"]
    assert cli.main([*search, "--where", "region=EU"]) == 0
    captured = capsys.readouterr()
    assert "[1] sub/returns.md#" in captured.out and "us.md" not in captured.out and "WARNING" not in captured.err
    (folder / "docs" / "us.md").write_text("changed")
    assert cli.main(search) == 0
    assert "WARNING: documents changed since the index was built: us.md" in capsys.readouterr().err
    assert cli.main(["compare", "docs", "q.jsonl"]) == 0
    out = capsys.readouterr().out
    assert "structure 200 +context" in out and "No clear winner" in out
    assert 'not in the documents: "We open at nine"' in out
    assert cli.main(["compare", "docs", "q.jsonl", "--setup", "window 4", "--explain", "window 4"]) == 0
    assert "split across chunks" in capsys.readouterr().out


@pytest.mark.parametrize(
    "command",
    [
        "index nowhere",
        "index docs --embedder embedders:down",
        "index docs --embedder embedders:missing",
        "index docs --max-words 0",
        "index docs --out docs/us.md",
        "search q.jsonl opened",
        "search nowhere.db opened",
        "compare docs nowhere.jsonl",
        "compare docs q.jsonl --setup hybrid",
        "compare docs q.jsonl --setup vector_window_20",
        "compare docs q.jsonl --budget 100",
        "compare docs q.jsonl --budget 0",
    ],
)
def test_whatever_cannot_be_measured_exits_2(folder, capsys, command):  # proves: 0001-AC10
    assert cli.main([w.replace("_", " ") for w in command.split()]) == 2
    assert "NOT MEASURED" in capsys.readouterr().err


def test_installed_command_runs(folder):  # proves: 0001-AC10
    done = subprocess.run([sys.executable, "-m", "ragproof", "index", "docs"], capture_output=True, text=True, cwd=folder)
    assert done.returncode == 0, done.stderr
    assert "2 documents" in done.stdout


def test_same_input_gives_the_same_result(folder):
    def run():
        return subprocess.run([sys.executable, "-m", "ragproof", "compare", "docs", "q.jsonl"], capture_output=True, cwd=folder).stdout

    assert run() == run() != b""


def test_comparison_needs_two_setups():
    with pytest.raises(ValueError, match="at least two"):
        compare([WHOLE], *_corpus(10, 0))
    with pytest.raises(ValueError, match="twice"):
        compare([WHOLE, WHOLE], *_corpus(10, 0))
    assert isinstance(compare([WHOLE, CUT], *_corpus(10, 0)), Comparison)
