"""Persistent embedding cache so re-ingesting an unchanged corpus costs nothing.

Embedding is the slow/expensive step of ingestion. Keying vectors by a hash of
(model, text) means unchanged passages are never re-embedded, and switching model
never returns a vector from the wrong embedding space.
"""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import threading
from pathlib import Path

# API and Streamlit requests are threads of one process: two writes to one temp
# file, or two renames onto one target on Windows, collide, so writes take turns.
_WRITE_LOCK = threading.Lock()
_BATCH = 64  # texts per embedding call


def atomic_write(path: Path, data: bytes) -> None:
    """Write `data` to `path` through a temp file and a rename.

    A kill mid-write leaves the old file whole instead of half a file, which
    every reader (cache, index, manifest) would otherwise load as garbage or
    reject. Parent folders are created.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Random part: the app and the API both run as pid 1 in their containers.
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
    with _WRITE_LOCK:
        try:
            tmp.write_bytes(data)
            os.replace(tmp, path)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise


class EmbeddingCache:
    """JSON-backed map from hash(model, text) to an embedding vector.

    JSON keeps it human-inspectable and dependency-free; fine at this project's
    scale.
    """

    def __init__(self, path: Path):
        self.path = Path(path)
        self._data: dict[str, list[float]] = {}

    @staticmethod
    def _key(model: str, text: str) -> str:
        """Hash (model, text); the NUL separator avoids ambiguous concatenations."""
        return hashlib.sha256(f"{model}\0{text}".encode("utf-8")).hexdigest()

    def get(self, model: str, text: str) -> list[float] | None:
        """Return the cached vector, or None on a miss."""
        return self._data.get(self._key(model, text))

    def put(self, model: str, text: str, vector: list[float]) -> None:
        """Store a vector in memory (call `save` to persist)."""
        self._data[self._key(model, text)] = list(vector)

    def save(self) -> None:
        """Write the cache to disk atomically, creating parent folders if needed."""
        atomic_write(self.path, json.dumps(self._data).encode("utf-8"))

    @classmethod
    def load(cls, path: Path) -> "EmbeddingCache":
        """Load a cache from disk; a missing or unreadable file yields an empty cache.

        A first run has no cache yet, so that must not be an error. A corrupt
        file only costs a re-embed, so it must not block every later ingest.
        """
        cache = cls(path)
        p = Path(path)
        if p.exists():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
            except ValueError:  # JSONDecodeError, or a write cut inside a UTF-8 character
                data = {}
            cache._data = data if isinstance(data, dict) else {}
        return cache

    def embed_with_cache(self, embedder, texts: list[str]) -> list[list[float]]:
        """Return a vector per text, embedding only the cache misses.

        Misses (duplicates once) are sent to `embedder.embed` `_BATCH` at a
        time. The cache is saved once at the end, and also when a batch fails:
        an error halfway through a corpus then keeps every vector already paid
        for, and the next run resumes from there. Saving after every batch
        would rewrite the whole file each time. Output order always matches
        input order.
        """
        model = embedder.model
        missing = list(dict.fromkeys(t for t in texts if self.get(model, t) is None))
        if not missing:
            return [self.get(model, t) for t in texts]
        try:
            for start in range(0, len(missing), _BATCH):
                batch = missing[start:start + _BATCH]
                for t, v in zip(batch, embedder.embed(batch), strict=True):
                    self.put(model, t, v)
        finally:
            self.save()
        return [self.get(model, t) for t in texts]
