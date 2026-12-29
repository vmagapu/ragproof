"""The command line. Exits 0 when it measured something, and 2 when it could not."""

from __future__ import annotations

import argparse
import importlib
import sys
import warnings

from . import __version__
from .compare import Comparison, Result, Setup, compare, evaluate, parse_setup
from .corpus import Chunking, load_documents
from .diagnose import DEFAULT_BUDGET, load_questions
from .retrieval import Embedder, fill_budget
from .store import Index, StaleIndexWarning

DEFAULT_SETUPS = ("window 200/40", "window 200/40 +context", "structure 200", "structure 200 +context")


def _load_embedder(spec: str | None) -> Embedder | None:
    if spec is None:
        return None
    module, sep, name = spec.partition(":")
    if not (module and sep and name):
        raise ValueError(f"expected module:function, got '{spec}'")
    if "" not in sys.path:
        sys.path.insert(0, "")  # find modules in the folder the command runs from
    return getattr(importlib.import_module(module), name)


def _index(args: argparse.Namespace) -> int:
    chunking = Chunking(args.split, args.max_words, args.overlap, args.context)
    documents = load_documents(args.docs)
    index = Index.build(documents, chunking, _load_embedder(args.embedder))
    index.save(args.out)
    print(f"{len(documents)} documents, {len(index.chunks)} chunks ({chunking}), {index.default_mode} search")
    print(f"Saved to {args.out}")
    return 0


def _search(args: argparse.Namespace) -> int:
    where = {}
    for item in args.where:
        key, sep, value = item.partition("=")
        if not sep:
            raise ValueError(f"expected key=value, got '{item}'")
        where[key] = value
    documents = load_documents(args.docs) if args.docs else None
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", StaleIndexWarning)
        index = Index.load(args.index, _load_embedder(args.embedder), documents)
    for w in caught:
        print(f"WARNING: {w.message}", file=sys.stderr)
    ranked = index.search(args.question, None, where or None, args.mode)
    hits = fill_budget(ranked, args.budget)
    if ranked and not hits:
        raise ValueError(f"the best chunk has {ranked[0].chunk.words} words, more than the budget of {args.budget}")
    for n, h in enumerate(hits, 1):
        scores = "  ".join(f"{k}={v:.3f}" for k, v in (("bm25", h.bm25), ("vector", h.vector)) if v is not None)
        print(f"[{n}] {h.chunk.id}  characters {h.chunk.start}-{h.chunk.end}  {scores}\n{h.chunk.text}\n")
    print(f"{len(hits)} chunks, {sum(h.chunk.words for h in hits)} of {args.budget} words")
    return 0


def _row(name: str, chunks: object, found: str, change: str, causes: str, width: int) -> str:
    return f"{name:{width}}  {chunks:>6}  {found:>5}  {change:22}  {causes}".rstrip()


def _print_results(results: tuple[Result, ...], comparison: Comparison | None) -> None:
    width = max(len(str(r.setup)) for r in results)
    print(_row("setup", "chunks", "found", "change", "misses", width))
    changes = ["baseline", *map(str, comparison.changes)] if comparison else [""]
    for r, change in zip(results, changes):
        causes = ", ".join(f"{n} {cause}" for cause, n in r.causes.items())
        print(_row(str(r.setup), r.chunks, f"{r.found_rate:.0%}", change, causes, width))


def _compare(args: argparse.Namespace) -> int:
    setups = [parse_setup(s) for s in args.setup or DEFAULT_SETUPS]
    documents, questions = load_documents(args.docs), load_questions(args.questions)
    embedder = _load_embedder(args.embedder)
    print(f"{len(questions)} questions, {args.budget:,} words of context each\n")
    if len(setups) == 1:
        results = (evaluate(setups[0], documents, questions, args.budget, embedder),)
        _print_results(results, None)
    else:
        comparison = compare(setups, documents, questions, args.budget, embedder)
        results = comparison.results
        _print_results(results, comparison)
        print(f"\n{comparison.verdict()}")
    wanted = parse_setup(args.explain) if args.explain else setups[0]
    chosen = next((r for r in results if r.setup == wanted), None)
    if chosen is None:
        raise ValueError(f"--explain names '{wanted}', which is not one of the setups")
    if chosen.misses:
        print(f"\nWhat '{chosen.setup}' missed, and why:")
        for miss in chosen.misses:
            print(f"  {miss}")
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ragproof", description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)
    embedder_help = "module:function that turns a list of texts into a list of vectors"

    p = sub.add_parser("index", help="split a folder of documents and save a searchable index")
    p.add_argument("docs")
    p.add_argument("--out", default="index.db")
    p.add_argument("--split", choices=("window", "structure"), default="window")
    p.add_argument("--max-words", type=int, default=200)
    p.add_argument("--overlap", type=int, default=0, help="words shared by neighbors, for window only")
    p.add_argument("--context", action="store_true", help="put the title and headings into each chunk")
    p.add_argument("--embedder", help=embedder_help)
    p.set_defaults(func=_index)

    p = sub.add_parser("search", help="search a saved index")
    p.add_argument("index")
    p.add_argument("question")
    p.add_argument("--budget", type=int, default=DEFAULT_BUDGET, help="how many words of context to fill")
    p.add_argument("--where", action="append", default=[], metavar="KEY=VALUE", help="keep documents with this metadata")
    p.add_argument("--mode", choices=("bm25", "vector", "hybrid"))
    p.add_argument("--docs", help="the documents, to be warned if they changed since")
    p.add_argument("--embedder", help=embedder_help)
    p.set_defaults(func=_search)

    p = sub.add_parser("compare", help="test setups on the same questions, and explain the misses")
    p.add_argument("docs")
    p.add_argument("questions")
    p.add_argument("--setup", action="append", help="such as 'hybrid structure 200 +context'. The first is the baseline")
    p.add_argument("--budget", type=int, default=DEFAULT_BUDGET, help="how many words of context every setup gets")
    p.add_argument("--explain", metavar="SETUP", help="whose misses to list. The baseline's by default")
    p.add_argument("--embedder", help=embedder_help)
    p.set_defaults(func=_compare)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        return args.func(args)
    except Exception as e:  # noqa: BLE001 — whatever went wrong, nothing was measured
        print(f"NOT MEASURED: {type(e).__name__}: {e}", file=sys.stderr)
        return 2
