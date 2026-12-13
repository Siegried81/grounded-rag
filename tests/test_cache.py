"""Offline tests for the persistent embedding cache."""

import pytest

from rag.cache import EmbeddingCache


class FakeEmbedder:
    """Deterministic embedder that records how many texts it was asked to embed."""

    model = "fake"

    def __init__(self):
        self.calls: list[list[str]] = []

    def embed(self, texts):
        self.calls.append(list(texts))
        return [[float(len(t)), 1.0] for t in texts]

    @property
    def n_embedded(self):
        return sum(len(c) for c in self.calls)


def test_first_call_embeds_all_second_is_free(tmp_path):
    cache, emb = EmbeddingCache(tmp_path / "c.json"), FakeEmbedder()
    first = cache.embed_with_cache(emb, ["a", "bb"])
    assert emb.n_embedded == 2
    assert cache.embed_with_cache(emb, ["a", "bb"]) == first
    assert emb.n_embedded == 2


def test_mixed_embeds_only_new_in_order(tmp_path):
    cache, emb = EmbeddingCache(tmp_path / "c.json"), FakeEmbedder()
    cache.embed_with_cache(emb, ["bb"])
    out = cache.embed_with_cache(emb, ["a", "bb", "cccc"])
    assert emb.calls[-1] == ["a", "cccc"]
    assert out == [[1.0, 1.0], [2.0, 1.0], [4.0, 1.0]]


def test_model_is_part_of_key(tmp_path):
    cache = EmbeddingCache(tmp_path / "c.json")
    cache.put("m1", "x", [1.0])
    assert cache.get("m2", "x") is None


def test_save_load_roundtrip(tmp_path):
    path = tmp_path / "sub" / "c.json"
    cache = EmbeddingCache(path)
    cache.put("fake", "hi", [0.5, 0.25])
    cache.save()
    assert EmbeddingCache.load(path).get("fake", "hi") == [0.5, 0.25]


def test_load_missing_file_is_empty(tmp_path):
    cache = EmbeddingCache.load(tmp_path / "nope.json")
    assert cache.get("fake", "x") is None


def test_a_truncated_cache_loads_as_empty_and_save_is_atomic(tmp_path):
    # A kill during save left half a JSON file, and every later ingest raised
    # JSONDecodeError until the file was deleted by hand.
    path = tmp_path / "c.json"
    path.write_text('{"fake::hi": [0.5', encoding="utf-8")
    assert EmbeddingCache.load(path).get("fake", "hi") is None
    cache = EmbeddingCache(path)
    cache.put("fake", "hi", [0.5])
    cache.save()
    assert [p.name for p in tmp_path.iterdir()] == ["c.json"]  # no temp file left


@pytest.mark.parametrize("body", ["null", "[]", '"x"'])
def test_a_cache_that_is_not_a_json_object_loads_as_empty(tmp_path, body):
    path = tmp_path / "c.json"
    path.write_text(body, encoding="utf-8")
    cache = EmbeddingCache.load(path)
    cache.put("fake", "hi", [0.5])
    assert cache.get("fake", "hi") == [0.5]


def test_a_cache_cut_inside_a_character_loads_as_empty(tmp_path):
    # A kill mid-write can split a multi-byte character: that is a
    # UnicodeDecodeError, not a JSONDecodeError, and must not block ingest either.
    path = tmp_path / "c.json"
    path.write_bytes(b'{"fake::\xc3')
    assert EmbeddingCache.load(path).get("fake", "x") is None


def test_threads_saving_one_cache_at_once_do_not_collide(tmp_path):
    # Streamlit and the API run requests on threads of one process, so the
    # temp file must be unique per thread, not only per process.
    import threading

    cache = EmbeddingCache(tmp_path / "c.json")
    cache.put("fake", "hi", [0.5])
    errors: list[Exception] = []

    def save_many():
        try:
            for _ in range(50):
                cache.save()
        except Exception as exc:  # noqa: BLE001 - collected for the assert
            errors.append(exc)

    threads = [threading.Thread(target=save_many) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert EmbeddingCache.load(tmp_path / "c.json").get("fake", "hi") == [0.5]


def test_a_failure_halfway_keeps_the_batches_already_embedded(tmp_path, monkeypatch):
    # One request for a whole corpus, saved only at the end, lost every vector
    # on a timeout at 90%: the batches already done are saved when one fails.
    import rag.cache as cache_mod

    monkeypatch.setattr(cache_mod, "_BATCH", 2)

    class Flaky(FakeEmbedder):
        def embed(self, texts):
            if len(self.calls) == 2:
                raise RuntimeError("timeout")
            return super().embed(texts)

    cache, emb = EmbeddingCache(tmp_path / "c.json"), Flaky()
    with pytest.raises(RuntimeError):
        cache.embed_with_cache(emb, ["a", "b", "c", "d", "e"])
    assert emb.calls == [["a", "b"], ["c", "d"]]
    reloaded = EmbeddingCache.load(tmp_path / "c.json")
    assert [reloaded.get("fake", t) for t in "abcd"] == [[1.0, 1.0]] * 4


def test_a_failed_write_leaves_the_old_file_whole(tmp_path, monkeypatch):
    import rag.cache as cache_mod

    path = tmp_path / "c.json"
    cache_mod.atomic_write(path, b'{"old": 1}')

    def boom(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr(cache_mod.os, "replace", boom)
    with pytest.raises(OSError):
        cache_mod.atomic_write(path, b'{"new"')
    assert path.read_bytes() == b'{"old": 1}'
    assert [p.name for p in tmp_path.iterdir()] == ["c.json"]  # no stray temp file


def test_a_corpus_is_saved_once_not_once_per_batch(tmp_path, monkeypatch):
    # Each save rewrites the whole file: one per batch grows with the square of the corpus.
    import rag.cache as cache_mod

    monkeypatch.setattr(cache_mod, "_BATCH", 2)
    cache, emb = EmbeddingCache(tmp_path / "c.json"), FakeEmbedder()
    saves = []
    monkeypatch.setattr(cache, "save", lambda: saves.append(1))
    cache.embed_with_cache(emb, ["a", "b", "c", "d", "e"])
    assert len(emb.calls) == 3 and len(saves) == 1
    cache.embed_with_cache(emb, ["a", "b"])  # all cached: nothing to write
    assert len(saves) == 1


def test_two_writers_with_one_pid_never_share_a_temp_file(tmp_path, monkeypatch):
    # The app and the API run as pid 1 in their own containers and share the
    # index volume, so the pid alone cannot keep their temp files apart.
    import rag.cache as cache_mod

    real_replace, temps = cache_mod.os.replace, []

    def record(src, dst):
        temps.append(src)
        real_replace(src, dst)

    monkeypatch.setattr(cache_mod.os, "replace", record)
    cache_mod.atomic_write(tmp_path / "c.json", b"1")
    cache_mod.atomic_write(tmp_path / "c.json", b"2")
    assert temps[0] != temps[1]
