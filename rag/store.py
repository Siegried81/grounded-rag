"""A tiny persistent cosine-similarity vector store backed by NumPy.

At this project's scale (thousands of chunks) a brute-force, vectorised cosine
search is fast and far simpler than an external vector DB, and it keeps the index
as two inspectable files (`vectors.npy` + `store.json`) that can be rebuilt or
diffed without special tooling.

`search` is also the seam for an optional approximate index: with
`VECTOR_INDEX=faiss` an HNSW graph (`rag/ann.py`) proposes the candidate rows,
with `VECTOR_INDEX=qdrant` a Qdrant collection (`rag/qdrant_index.py`) does,
and with `VECTOR_INDEX=azure_search` an Azure AI Search index
(`rag/azure_search_index.py`) does; in every case this module still computes
and orders their scores (see `_score_rows`).
"""

from __future__ import annotations

import hashlib
import io
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

import config
from rag.cache import atomic_write
from rag.types import Chunk, Retrieved

_VECTORS_FILE = "vectors.npy"
_META_FILE = "store.json"


class VectorStore:
    """In-memory chunks + vectors with cosine search and save/load to disk.

    The embedding `model` name is persisted next to the data so a caller can
    refuse to query an index built in a different embedding space.
    """

    def __init__(self, index_dir: Path, model: str):
        """Create an empty store that will persist to `index_dir`."""
        self.index_dir = Path(index_dir)
        self.model = model
        self._chunks: list[Chunk] = []
        self._vectors: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self._norms: np.ndarray | None = None  # row norms, computed once per matrix
        self._ann = None  # FAISS graph, built on the first VECTOR_INDEX=faiss search
        self._qdrant = None  # Qdrant index, built on the first VECTOR_INDEX=qdrant search
        self._azure = None  # Azure AI Search index, built on the first VECTOR_INDEX=azure_search search

    def __len__(self) -> int:
        """Return the number of stored chunks."""
        return len(self._chunks)

    def add(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        """Append chunks with their vectors; lengths must match.

        Raising on a mismatch prevents a silent chunk/vector misalignment, which
        would return the wrong passage for a query with no visible error.
        """
        if len(chunks) != len(vectors):
            raise ValueError(
                f"chunks and vectors must have the same length "
                f"({len(chunks)} != {len(vectors)})"
            )
        if not chunks:
            return
        new = np.asarray(vectors, dtype=np.float32)
        if new.ndim != 2:
            raise ValueError("vectors must be a 2-D list of equal-length rows")
        if len(self._chunks) == 0:
            self._vectors = new
        else:
            self._vectors = np.vstack([self._vectors, new])
        self._chunks.extend(chunks)
        self._norms = None  # the matrix changed
        self._ann = None  # the graph no longer covers every row
        self._qdrant = None  # the Qdrant collection no longer covers every row
        self._azure = None  # nor does the Azure index

    def _row_norms(self) -> np.ndarray:
        """L2 norm of every stored row, computed on first use and kept.

        The matrix only changes in `add` and `load`, which reset the cache, so
        a query no longer recomputes n norms it already knows.
        """
        if self._norms is None:
            self._norms = np.linalg.norm(self._vectors, axis=1)
        return self._norms

    def search(self, query_vec: list[float], top_k: int) -> list[Retrieved]:
        """Return the `top_k` most cosine-similar chunks, best first.

        Vectorised as one matrix-vector product on L2-normalised rows. Zero-norm
        vectors get a score of 0 instead of NaN so they simply rank last.
        """
        if not self._chunks or top_k <= 0:
            return []
        if config.VECTOR_INDEX == "faiss":
            return self._search_ann(query_vec, top_k)
        if config.VECTOR_INDEX == "qdrant":
            return self._search_qdrant(query_vec, top_k)
        if config.VECTOR_INDEX == "azure_search":
            return self._search_azure(query_vec, top_k)
        q = np.asarray(query_vec, dtype=np.float32)
        q_norm = np.linalg.norm(q)
        denom = self._row_norms() * q_norm
        dots = self._vectors @ q
        scores = np.divide(dots, denom, out=np.zeros_like(dots), where=denom > 0)
        k = min(top_k, len(self._chunks))
        order = np.argsort(-scores, kind="stable")[:k]
        return [Retrieved(self._chunks[i], float(scores[i])) for i in order]

    def _search_ann(self, query_vec: list[float], top_k: int) -> list[Retrieved]:
        """`search` through the FAISS graph: it proposes rows, `_score_rows` scores them.

        The proposed rows are scored with the same cosine expression as the
        brute-force path, on the same stored vectors, and ordered the same way
        (score, then row), so every passage returned carries the score the
        refusal threshold was set against. Only recall is approximate.
        """
        from rag.ann import FaissIndex

        if self._ann is None:
            self._ann = FaissIndex(self._vectors)
        return self._score_rows(query_vec, self._ann.candidates(query_vec, top_k), top_k)

    def _search_qdrant(self, query_vec: list[float], top_k: int) -> list[Retrieved]:
        """`search` through a Qdrant collection: it proposes rows, `_score_rows` scores them.

        Identical contract to `_search_ann`: Qdrant only proposes candidate
        rows, and the proposed rows are then scored with the same cosine
        expression as the brute-force path, on the same stored vectors, and
        ordered the same way (score, then row). Every passage returned therefore
        carries the score the refusal/relevance threshold was set against, so
        that threshold keeps the same meaning; only recall is approximate.
        """
        from rag.qdrant_index import QdrantIndex

        if self._qdrant is None:
            # One collection per store: point id i is row i of THIS store's
            # matrix, so two stores (one per corpus, as api/main.py and app.py
            # load them) must not share a collection or the second build
            # overwrites the first and its ids point at the wrong rows.
            self._qdrant = QdrantIndex(
                self._vectors,
                collection=f"{config.QDRANT_COLLECTION}_{self.index_dir.name}",
            )
        return self._score_rows(query_vec, self._qdrant.candidates(query_vec, top_k), top_k)

    def _search_azure(self, query_vec: list[float], top_k: int) -> list[Retrieved]:
        """`search` through an Azure AI Search index: it proposes rows, `_score_rows` scores them.

        Same contract as `_search_qdrant`, one index per store for the same
        reason: document key i is row i of THIS store's matrix.
        """
        from rag.azure_search_index import AzureSearchIndex, index_name

        if self._azure is None:
            self._azure = AzureSearchIndex(
                self._vectors,
                name=index_name(config.AZURE_SEARCH_INDEX, self.index_dir.name),
            )
        return self._score_rows(query_vec, self._azure.candidates(query_vec, top_k), top_k)

    def _score_rows(self, query_vec: list[float], rows, top_k: int) -> list[Retrieved]:
        """Score the rows an approximate backend proposed, exactly as the brute-force path would.

        Same cosine expression, on the same stored vectors, ordered the same way
        (score, then row): a backend chooses WHICH rows come back, never their
        score, so the refusal threshold means the same with every backend.
        """
        rows = np.asarray(rows, dtype=np.int64)
        if rows.size == 0:
            return []
        q = np.asarray(query_vec, dtype=np.float32)
        q_norm = np.linalg.norm(q)
        vecs = self._vectors[rows]
        denom = self._row_norms()[rows] * q_norm
        dots = vecs @ q
        scores = np.divide(dots, denom, out=np.zeros_like(dots), where=denom > 0)
        order = np.lexsort((rows, -scores))[: min(top_k, len(rows))]
        return [Retrieved(self._chunks[rows[i]], float(scores[i])) for i in order]

    def vectors_for_ids(self, ids: list[str]) -> dict[str, list[float]]:
        """Return the stored vector for each requested chunk id that exists.

        Exposed so a reranker (e.g. MMR) can measure passage-to-passage
        similarity without re-embedding text it already has vectors for.
        """
        index = {c.id: i for i, c in enumerate(self._chunks)}
        return {
            cid: self._vectors[index[cid]].tolist()
            for cid in ids
            if cid in index
        }

    def rows(self) -> list[tuple[Chunk, np.ndarray]]:
        """Every stored (chunk, vector) pair, in index order.

        Lets an incremental ingest carry an unchanged file's chunks and vectors
        into the next build without re-embedding them.
        """
        return list(zip(self._chunks, self._vectors, strict=True))

    def save(self) -> None:
        """Write vectors and chunk metadata to `index_dir`.

        Vectors go in a binary .npy (compact, exact); chunks in JSON (readable),
        in the same order so row i of the array matches chunk i. Each file is
        written atomically, and the chunks file records a hash of the vectors
        file: a crash between the two writes leaves new vectors beside old
        chunks, which `load` then rejects even when the counts happen to match.
        """
        buf = io.BytesIO()
        np.save(buf, self._vectors)
        vectors = buf.getvalue()
        payload = {"model": self.model, "chunks": [asdict(c) for c in self._chunks],
                   "vectors_sha256": hashlib.sha256(vectors).hexdigest()}
        atomic_write(self.index_dir / _VECTORS_FILE, vectors)
        atomic_write(self.index_dir / _META_FILE,
                     json.dumps(payload, ensure_ascii=False).encode("utf-8"))

    @classmethod
    def discard(cls, index_dir: Path) -> None:
        """Delete the chunks file, so `exists` is False until the next `save`.

        A caller that writes files belonging with this store (the BM25 index,
        the ingest manifest) calls this first and `save` last: a crash in
        between then leaves no store, which is rebuilt, instead of a store
        beside files from another build.
        """
        (Path(index_dir) / _META_FILE).unlink(missing_ok=True)

    @classmethod
    def exists(cls, index_dir: Path) -> bool:
        """Whether `save` has written both files of a store into `index_dir`.

        One file alone is a half-written index that `load` rejects, so a
        caller deciding whether to ingest must test both, through this method,
        rather than the folder's presence.
        """
        index_dir = Path(index_dir)
        return (index_dir / _VECTORS_FILE).is_file() and (index_dir / _META_FILE).is_file()

    @classmethod
    def load(cls, index_dir: Path) -> "VectorStore":
        """Rebuild a store from a directory written by `save`."""
        index_dir = Path(index_dir)
        vec_path = index_dir / _VECTORS_FILE
        meta_path = index_dir / _META_FILE
        if not cls.exists(index_dir):
            raise FileNotFoundError(
                f"No vector index found in {index_dir} "
                f"(expected {_VECTORS_FILE} and {_META_FILE}); run ingestion first."
            )
        payload = json.loads(meta_path.read_text(encoding="utf-8"))
        store = cls(index_dir, payload["model"])
        store._chunks = [Chunk(**c) for c in payload["chunks"]]
        vectors = vec_path.read_bytes()
        store._vectors = np.load(io.BytesIO(vectors)).astype(np.float32, copy=False)
        store._norms = None
        # Search maps row i of the matrix to chunk i; a half-written index (one
        # file from an older ingest) would silently return the wrong passages.
        if len(store._vectors) != len(store._chunks):
            raise ValueError(
                f"Index in {index_dir} is inconsistent ({len(store._chunks)} chunks, "
                f"{len(store._vectors)} vectors); run ingestion again."
            )
        # Same counts can still be two ingests (a crash between the two writes of
        # `save`). An index saved before the hash was recorded has none and is trusted.
        expected = payload.get("vectors_sha256")
        if expected and hashlib.sha256(vectors).hexdigest() != expected:
            raise ValueError(f"Index in {index_dir} is inconsistent (vectors and chunks "
                             "come from different ingests); run ingestion again.")
        return store
