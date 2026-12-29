"""A saved index: one SQLite file with the chunks, their vectors and how they were made."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import struct
import warnings
from contextlib import closing
from dataclasses import asdict
from pathlib import Path
from typing import Sequence

from .compare import build
from .corpus import Chunk, Chunking, Document, split_all
from .retrieval import Embedder, Hit, Where, _cosine

FORMAT = 2
_APPLICATION_ID = 0x52414750  # "RAGP", so that saving never overwrites some other SQLite file
_PROBE = "ragproof checks that this is the embedder the index was built with"


class StaleIndexWarning(UserWarning):
    """The documents changed after the index was built."""


def _hash(doc: Document) -> str:
    return hashlib.sha256(doc.text.encode()).hexdigest()


class Index:
    """Searchable chunks. With an embedder it searches by hybrid, and without one by BM25."""

    def __init__(self, chunks, chunking, hashes, embedder=None, vectors=None, probe=None):
        self.chunks: list[Chunk] = chunks
        self.chunking: Chunking = chunking
        self._hashes: dict[str, str] = hashes
        self._probe: list[float] | None = probe
        self.default_mode = "hybrid" if embedder else "bm25"
        self._retriever = build(chunks, self.default_mode, embedder, vectors)

    @classmethod
    def build(
        cls,
        documents: Sequence[Document],
        chunking: Chunking = Chunking(overlap_words=40),
        embedder: Embedder | None = None,
    ) -> "Index":
        hashes = {d.id: _hash(d) for d in documents}
        probe = [float(x) for x in embedder([_PROBE])[0]] if embedder else None
        return cls(split_all(documents, chunking), chunking, hashes, embedder, None, probe)

    def search(self, query: str, k: int | None = 10, where: Where | None = None, mode: str | None = None) -> list[Hit]:
        mode = mode or self.default_mode
        if mode == self.default_mode:
            return self._retriever.search(query, k, where)
        if self.default_mode == "hybrid" and mode in ("bm25", "vector"):
            part = self._retriever.bm25 if mode == "bm25" else self._retriever.vectors
            return part.search(query, k, where)
        raise ValueError(f"this index has no {mode} search. Build it with an embedder")

    def save(self, path: str | Path) -> None:
        path = Path(path)
        if path.exists() and not _is_index(path):
            raise ValueError(f"{path} exists and is not a ragproof index, so it was left alone")
        temporary = path.with_name(path.name + ".tmp")
        temporary.unlink(missing_ok=True)
        vectors = self._retriever.vectors.vectors if self.default_mode == "hybrid" else [None] * len(self.chunks)
        with closing(sqlite3.connect(temporary)) as db, db:
            db.execute(f"PRAGMA application_id = {_APPLICATION_ID}")
            db.execute(f"PRAGMA user_version = {FORMAT}")
            db.execute("CREATE TABLE settings (chunking TEXT NOT NULL, probe BLOB)")
            db.execute("CREATE TABLE documents (id TEXT PRIMARY KEY, hash TEXT NOT NULL)")
            db.execute(
                "CREATE TABLE chunks (n INTEGER PRIMARY KEY, id TEXT, doc_id TEXT, text TEXT, position INTEGER,"
                " start INTEGER, end INTEGER, headings TEXT, metadata TEXT, vector BLOB)"
            )
            db.execute("INSERT INTO settings VALUES (?, ?)", (json.dumps(asdict(self.chunking)), _pack(self._probe)))
            db.executemany("INSERT INTO documents VALUES (?, ?)", self._hashes.items())
            db.executemany(
                "INSERT INTO chunks VALUES (?,?,?,?,?,?,?,?,?,?)",
                (
                    (n, c.id, c.doc_id, c.text, c.position, c.start, c.end)
                    + (json.dumps(c.headings), json.dumps(dict(c.metadata)), _pack(v))
                    for n, (c, v) in enumerate(zip(self.chunks, vectors))
                ),
            )
        os.replace(temporary, path)  # a crash leaves the old index or the new one, never half

    @classmethod
    def load(
        cls, path: str | Path, embedder: Embedder | None = None, documents: Sequence[Document] | None = None
    ) -> "Index":
        """Pass the current documents to be warned when the index no longer matches them."""
        path = Path(path)
        if not _is_index(path):
            raise ValueError(f"{path} is not a ragproof index")
        with closing(sqlite3.connect(path)) as db:
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version != FORMAT:
                raise ValueError(f"{path} was saved in format {version}, and this version reads {FORMAT}. Build it again")
            settings, probe = db.execute("SELECT chunking, probe FROM settings").fetchone()
            hashes = dict(db.execute("SELECT id, hash FROM documents"))
            rows = db.execute("SELECT * FROM chunks ORDER BY n").fetchall()
        chunks = [
            Chunk(r[1], r[2], r[3], r[4], r[5], r[6], tuple(json.loads(r[7])), json.loads(r[8])) for r in rows
        ]
        probe = _unpack(probe)
        if (probe is None) != (embedder is None):
            raise ValueError(
                f"{path} was built {'without an embedder' if probe is None else 'with an embedder, so it needs that one'}"
            )
        if embedder:
            now = embedder([_PROBE])[0]
            if len(now) != len(probe) or _cosine(now, probe) < 0.999:  # hosted models vary in the last digits
                raise ValueError(f"{path} was built with a different embedder. Build it again")
        if documents is not None:
            current = {d.id: _hash(d) for d in documents}
            changed = sorted(k for k in hashes.keys() | current.keys() if hashes.get(k) != current.get(k))
            if changed:
                warnings.warn(f"documents changed since the index was built: {', '.join(changed)}", StaleIndexWarning, 2)
        vectors = [_unpack(r[9]) for r in rows] if embedder else None
        return cls(chunks, Chunking(**json.loads(settings)), hashes, embedder, vectors, probe)


def _pack(vector: Sequence[float] | None) -> bytes | None:
    return None if vector is None else struct.pack(f"<{len(vector)}d", *vector)


def _unpack(blob: bytes | None) -> list[float] | None:
    return None if blob is None else list(struct.unpack(f"<{len(blob) // 8}d", blob))


def _is_index(path: Path) -> bool:
    with path.open("rb") as f:
        head = f.read(72)
    return head[:16] == b"SQLite format 3\x00" and head[68:72] == _APPLICATION_ID.to_bytes(4, "big")
