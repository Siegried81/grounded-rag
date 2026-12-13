"""Tests for rag.ingest: document discovery and the build-if-missing entry point.

Document loading uses a temporary corpus folder; `ensure_index` runs the real
chunk/embed/store pipeline on it with the fake embedder, so no backend is needed.
"""

import pytest

import config
from rag.ingest import document_paths, ensure_index, load_documents


def test_load_documents_skips_readme_and_empty(tmp_path, monkeypatch):
    """README.md and blank files are skipped; real text is returned."""
    (tmp_path / "a.txt").write_text("Hello corpus.", encoding="utf-8")
    (tmp_path / "README.md").write_text("About this folder", encoding="utf-8")
    (tmp_path / "empty.txt").write_text("   \n", encoding="utf-8")
    (tmp_path / "ignored.csv").write_text("x,y", encoding="utf-8")
    monkeypatch.setattr(config, "corpus_dir", lambda name: tmp_path)

    assert load_documents("demo") == [("a.txt", "Hello corpus.")]


def test_document_paths_lists_indexed_files_only(tmp_path, monkeypatch):
    """Sorted, supported files directly in the folder; README, other suffixes
    and subfolders are left out. The API resolves a citation through this list,
    so anything it returns is a file a reader is allowed to open."""
    for name in ("b.txt", "a.md", "README.md", "notes.csv"):
        (tmp_path / name).write_text("x", encoding="utf-8")
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / "dump.txt").write_text("not indexed", encoding="utf-8")
    monkeypatch.setattr(config, "corpus_dir", lambda name: tmp_path)

    assert [p.name for p in document_paths("demo")] == ["a.md", "b.txt"]


def test_document_paths_keeps_empty_files(tmp_path, monkeypatch):
    """Emptiness is judged by the caller (`load_documents`), not by the listing,
    so the two stay independent."""
    (tmp_path / "blank.txt").write_text("   \n", encoding="utf-8")
    monkeypatch.setattr(config, "corpus_dir", lambda name: tmp_path)

    assert [p.name for p in document_paths("demo")] == ["blank.txt"]
    assert load_documents("demo") == []


def _corpus_on_disk(tmp_path, monkeypatch, corpus: str = "demo"):
    """A one-file corpus under a temporary data/ and index/ pair, fake embedder."""
    (tmp_path / "data" / corpus).mkdir(parents=True)
    (tmp_path / "data" / corpus / "a.txt").write_text(
        "The provider must respond within 24 hours. Deployers keep the logs.", encoding="utf-8"
    )
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(config, "INDEX_DIR", tmp_path / "index")
    monkeypatch.setattr(config, "EMBED_PROVIDER", "fake")


def test_ensure_index_builds_a_missing_index_once(tmp_path, monkeypatch):
    """First call builds (True) and leaves a loadable store; the second finds it
    and does nothing (False), so a reused disk costs no embedding call."""
    from rag.store import VectorStore

    _corpus_on_disk(tmp_path, monkeypatch)

    assert ensure_index("demo") is True
    assert VectorStore.exists(config.index_path("demo"))
    written = (config.index_path("demo") / "store.json").stat().st_mtime_ns

    assert ensure_index("demo") is False
    assert (config.index_path("demo") / "store.json").stat().st_mtime_ns == written


def test_ensure_index_rebuilds_a_half_written_index(tmp_path, monkeypatch):
    """One index file alone (an interrupted start) is not an index: it is built
    again rather than handed to `VectorStore.load`, which would refuse it."""
    _corpus_on_disk(tmp_path, monkeypatch)
    config.index_path("demo").mkdir(parents=True)
    (config.index_path("demo") / "store.json").write_text("{}", encoding="utf-8")

    assert ensure_index("demo") is True
    assert (config.index_path("demo") / "vectors.npy").is_file()


def _replace_a_with_b(tmp_path, monkeypatch):
    """An indexed one-file corpus whose file is then swapped for another one."""
    from rag.ingest import ingest_corpus

    _corpus_on_disk(tmp_path, monkeypatch)
    ingest_corpus("demo")
    folder = tmp_path / "data" / "demo"
    (folder / "a.txt").unlink()
    (folder / "b.txt").write_text("Importers check the CE marking before sale.",
                                  encoding="utf-8")


def _fail_on(name, write):
    """An `atomic_write` that raises for the file called `name` only."""
    def fake(path, data):
        if path.name == name:
            raise OSError("disk full")
        write(path, data)
    return fake


@pytest.mark.parametrize("crash_at", ["bm25.json", "manifest.json", "store.json"])
def test_a_crash_while_writing_leaves_no_index(tmp_path, monkeypatch, crash_at):
    """The BM25 file keeps its own copy of the chunks. A re-ingest that died
    between the store and BM25 writes used to leave the old keyword index beside
    the new vectors, still citing a removed document. The store must only count
    as present once every file of the build is written, so `ensure_index`
    rebuilds instead."""
    import rag.cache
    import rag.lexical
    import rag.store
    from rag.ingest import ingest_corpus
    from rag.lexical import BM25Index
    from rag.store import VectorStore

    _replace_a_with_b(tmp_path, monkeypatch)
    with monkeypatch.context() as m:
        for module in (rag.cache, rag.lexical, rag.store):
            m.setattr(module, "atomic_write", _fail_on(crash_at, module.atomic_write))
        with pytest.raises(OSError, match="disk full"):
            ingest_corpus("demo")

    assert not VectorStore.exists(config.index_path("demo"))
    assert ensure_index("demo") is True
    sources = {c.source for c in BM25Index.load(config.bm25_path("demo"))._chunks}
    assert sources == {"b.txt"}


def test_a_crash_while_building_keeps_the_old_index(tmp_path, monkeypatch):
    """Nothing on disk changes until every file of the new build is ready, so a
    Job killed while building (out of memory, evicted) leaves the old index
    serving, consistent with its BM25 file."""
    from rag.ingest import ingest_corpus
    from rag.lexical import BM25Index
    from rag.store import VectorStore

    _replace_a_with_b(tmp_path, monkeypatch)

    def crash(cls, chunks):
        raise MemoryError

    with monkeypatch.context() as m:
        m.setattr(BM25Index, "build", classmethod(crash))
        with pytest.raises(MemoryError):
            ingest_corpus("demo")

    store = VectorStore.load(config.index_path("demo"))
    assert {c.source for c in store._chunks} == {"a.txt"}
    assert {c.source for c in BM25Index.load(config.bm25_path("demo"))._chunks} == {"a.txt"}


def test_ensure_index_fails_loudly_on_an_empty_corpus(tmp_path, monkeypatch):
    """An empty folder raises instead of writing an index that refuses everything."""
    _corpus_on_disk(tmp_path, monkeypatch)
    (tmp_path / "data" / "demo" / "a.txt").unlink()

    with pytest.raises(ValueError, match="No documents"):
        ensure_index("demo")
    assert not config.index_path("demo").exists()


def test_a_bom_does_not_hide_the_context_header(tmp_path):
    # Notepad and Word can save UTF-8 with a BOM; the statements file was then
    # packed as prose and its table flattened into one blob.
    from rag.ingest import _chunk_file

    text = "Context: Apple 10-K, fiscal year 2025\nBalance sheet\nCash: 1\nDebt: 2\n"
    plain, bom = tmp_path / "a.txt", tmp_path / "b.txt"
    plain.write_text(text, encoding="utf-8")
    bom.write_text(text, encoding="utf-8-sig")
    assert [c.text for c in _chunk_file(bom, "x", "smart")] == \
        [c.text for c in _chunk_file(plain, "x", "smart")]
