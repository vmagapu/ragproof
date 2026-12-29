"""Documents and chunking.

Chunking is where most RAG quality is won or lost, and it is pure,
deterministic string processing — so it should be tested like it matters.

Two ways to split: `window` slides over words, and `structure` follows the
document's headings, paragraphs, list items and tables. Either can put the
document title and headings in front of each chunk (`context`).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping

SUFFIXES = (".md", ".txt")

_WORD = re.compile(r"\S+")
_HEADING = re.compile(r" {0,3}(#{1,6})\s+(.*?)\s*#*\s*$")
_FENCE = re.compile(r" {0,3}(```+|~~~+)")
_LIST_ITEM = re.compile(r"([-*+]|\d+[.)])\s+")
_TABLE_RULE = re.compile(r"\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?\s*$")


def count_words(text: str) -> int:
    return len(text.split())


@dataclass(frozen=True)
class Document:
    id: str
    text: str
    metadata: Mapping[str, str] = field(default_factory=dict)
    start: int = 0  # where the body begins, after any front matter

    @property
    def body(self) -> str:
        return self.text[self.start :]

    @property
    def title(self) -> str:
        if self.metadata.get("title"):
            return self.metadata["title"]
        return next((h.title for h in _headings(self) if h.level == 1), self.id)


@dataclass(frozen=True)
class Chunk:
    id: str          # "<doc_id>#<n>" — stable for one set of documents and settings
    doc_id: str
    text: str        # what is searched and shown to the model
    position: int    # 0-based order within the document
    start: int = 0   # the chunk is document.text[start:end], after any repeated
    end: int = 0     # context or table header at the front of `text`
    headings: tuple[str, ...] = ()
    metadata: Mapping[str, str] = field(default_factory=dict)

    @property
    def words(self) -> int:
        return count_words(self.text)


@dataclass(frozen=True)
class Chunking:
    """How to split. `max_words` limits a chunk before any context or
    repeated table header is added in front."""

    kind: str = "window"
    max_words: int = 200
    overlap_words: int = 0
    context: bool = False

    def __post_init__(self) -> None:
        if self.kind not in ("window", "structure"):
            raise ValueError(f"unknown way to split: '{self.kind}'. Use window or structure")
        if self.max_words <= 0 or not 0 <= self.overlap_words < self.max_words:
            raise ValueError("require max_words > 0 and 0 <= overlap_words < max_words")
        if self.kind == "structure" and self.overlap_words:
            raise ValueError("structure splits between blocks, so it has no overlap")

    def __str__(self) -> str:
        overlap = f"/{self.overlap_words}" if self.overlap_words else ""
        return f"{self.kind} {self.max_words}{overlap}{' +context' if self.context else ''}"


# ---------- reading ----------


def parse_document(doc_id: str, text: str) -> Document:
    """Reads `key: value` lines between two `---` lines at the top as metadata."""
    lines = text.splitlines(keepends=True)
    if lines and lines[0].strip() == "---":
        metadata: dict[str, str] = {}
        offset = len(lines[0])
        for line in lines[1:]:
            offset += len(line)
            if line.strip() == "---":
                return Document(doc_id, text, metadata, offset)
            key, sep, value = line.partition(":")
            if line.strip() and not sep and line[0] not in " \t-#":
                break  # a horizontal rule, not front matter
            if sep and line[0] not in " \t-#":
                metadata[key.strip()] = value.strip().strip("\"'")
    return Document(doc_id, text)


def load_documents(folder: str | Path) -> list[Document]:
    root = Path(folder)
    if not root.is_dir():
        raise ValueError(f"{folder} is not a folder")
    docs = []
    for path in sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in SUFFIXES):
        with path.open(encoding="utf-8", newline="") as f:  # keep line endings, so positions are exact
            docs.append(parse_document(path.relative_to(root).as_posix(), f.read()))
    if not any(d.body.strip() for d in docs):
        raise ValueError(f"{folder} has no {' or '.join(SUFFIXES)} files with text in them")
    return docs


# ---------- structure ----------


@dataclass(frozen=True)
class _Heading:
    start: int
    level: int
    title: str


@dataclass(frozen=True)
class _Block:
    """A heading, paragraph, list item, code block or table, as positions in the document."""

    start: int
    end: int
    rows: tuple[tuple[int, int], ...] = ()  # table rows, without the header
    header: str = ""                        # table header and the rule under it


def _lines(doc: Document) -> list[tuple[int, int, str]]:
    out, offset = [], doc.start
    for line in doc.body.splitlines(keepends=True):
        out.append((offset, offset + len(line.rstrip()), line.rstrip()))
        offset += len(line)
    return out


def _outside_code(doc: Document) -> Iterable[tuple[int, int, str, bool]]:
    """Each line, and whether it is outside a code block. `# x` inside one is not a heading."""
    fence = ""
    for start, end, line in _lines(doc):
        mark = _FENCE.match(line)
        if fence:
            yield start, end, line, False
            if mark and mark[1].startswith(fence) and line.strip() == mark[1]:
                fence = ""
        else:
            yield start, end, line, not mark
            if mark:
                fence = mark[1]


def _headings(doc: Document) -> list[_Heading]:
    return [
        _Heading(start, len(m[1]), m[2])
        for start, _, line, prose in _outside_code(doc)
        if prose and (m := _HEADING.match(line))
    ]


def _paths(doc: Document) -> list[tuple[int, tuple[str, ...]]]:
    """Where each section starts, and the headings above it."""
    out: list[tuple[int, tuple[str, ...]]] = [(doc.start, ())]
    stack: list[_Heading] = []
    for h in _headings(doc):
        stack = [s for s in stack if s.level < h.level] + [h]
        out.append((h.start, tuple(s.title for s in stack)))
    return out


def _path_at(paths: list[tuple[int, tuple[str, ...]]], position: int) -> tuple[str, ...]:
    return [path for start, path in paths if start <= position][-1]


def _blocks(lines: list[tuple[int, int, str]]) -> list[_Block]:
    """Lines with no blank line between them: a paragraph, a table, or one right above the other."""
    for i in range(len(lines) - 2):
        if "|" in lines[i][2] and _TABLE_RULE.match(lines[i + 1][2]):
            header = f"{lines[i][2]}\n{lines[i + 1][2]}\n"
            table = _Block(lines[i][0], lines[-1][1], tuple((s, e) for s, e, _ in lines[i + 2 :]), header)
            return ([_Block(lines[0][0], lines[i - 1][1])] if i else []) + [table]
    return [_Block(lines[0][0], lines[-1][1])]


def _sections(doc: Document) -> list[list[_Block]]:
    sections: list[list[_Block]] = [[]]
    group: list[tuple[int, int, str]] = []

    def close(code: bool = False) -> None:
        if group:
            sections[-1] += [_Block(group[0][0], group[-1][1])] if code else _blocks(group)
            group.clear()

    in_code = False
    for start, end, line, prose in _outside_code(doc):
        if not prose:
            if not in_code:
                close()
            in_code = True
            group.append((start, end, line))
            continue
        if in_code:
            close(code=True)
            in_code = False
        if not line.strip():
            close()
        elif _HEADING.match(line):
            close()
            sections.append([_Block(start, end)])
        else:
            if _LIST_ITEM.match(line):
                close()
            group.append((start, end, line))
    close(in_code)
    return [s for s in sections if s]


# ---------- splitting ----------

_Piece = tuple[int, int, str]  # start, end, and a table header to repeat in front


def _cut(doc: Document, start: int, end: int, max_words: int, overlap: int = 0) -> list[tuple[int, int]]:
    words = [(start + m.start(), start + m.end()) for m in _WORD.finditer(doc.text[start:end])]
    out = []
    for i in range(0, len(words), max_words - overlap):
        window = words[i : i + max_words]
        out.append((window[0][0], window[-1][1]))
        if i + max_words >= len(words):
            break
    return out


def _split_table(doc: Document, block: _Block, max_words: int) -> list[_Piece]:
    first = block.rows[0][0]
    room = max_words - count_words(block.header)
    out: list[tuple[int, int]] = []
    open_end = False
    for start, end in block.rows:
        if open_end and count_words(doc.text[out[-1][0] : end]) <= room:
            out[-1] = (out[-1][0], end)
        elif count_words(doc.text[start:end]) <= max_words:
            out.append((start, end))
            open_end = True
        else:
            out += _cut(doc, start, end, max_words)
            open_end = False
    # The first piece holds the real header, so it is not repeated there.
    return [(block.start, e, "") if s == first else (s, e, block.header) for s, e in out]


def _split_structure(doc: Document, max_words: int) -> list[_Piece]:
    out: list[_Piece] = []
    for blocks in _sections(doc):
        current: tuple[int, int] | None = None
        for b in blocks:
            if current and count_words(doc.text[current[0] : b.end]) <= max_words:
                current = (current[0], b.end)
                continue
            if current:
                out.append((*current, ""))
                current = None
            if count_words(doc.text[b.start : b.end]) <= max_words:
                current = (b.start, b.end)
            elif b.rows:
                out += _split_table(doc, b, max_words)
            else:
                out += [(s, e, "") for s, e in _cut(doc, b.start, b.end, max_words)]
        if current:
            out.append((*current, ""))
    return out


def split(doc: Document, chunking: Chunking) -> list[Chunk]:
    if chunking.kind == "structure":
        pieces = _split_structure(doc, chunking.max_words)
    else:
        spans = _cut(doc, doc.start, len(doc.text), chunking.max_words, chunking.overlap_words)
        pieces = [(s, e, "") for s, e in spans]
    paths = _paths(doc)
    title = doc.title
    chunks = []
    for n, (start, end, header) in enumerate(pieces):
        headings = _path_at(paths, start)
        front = header
        if chunking.context:
            path = headings if headings[:1] == (title,) else (title, *headings)
            front = f"{' > '.join(path)}\n{header}"
        chunks.append(
            Chunk(f"{doc.id}#{n}", doc.id, front + doc.text[start:end], n, start, end, headings, doc.metadata)
        )
    return chunks


def split_all(docs: Iterable[Document], chunking: Chunking = Chunking(overlap_words=40)) -> list[Chunk]:
    docs = sorted(docs, key=lambda d: d.id)  # deterministic order
    ids = [d.id for d in docs]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate document ids")
    return [c for d in docs for c in split(d, chunking)]


def chunk_document(doc_id: str, text: str, max_words: int = 200, overlap_words: int = 40) -> list[Chunk]:
    """Sliding window over words. Neighbors overlap, so a fact near a boundary
    appears whole in at least one chunk."""
    return split(Document(doc_id, text), Chunking("window", max_words, overlap_words))


def chunk_corpus(docs: dict[str, str], max_words: int = 200, overlap_words: int = 40) -> list[Chunk]:
    return split_all([Document(k, v) for k, v in docs.items()], Chunking("window", max_words, overlap_words))
