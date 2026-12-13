"""Offline tests for the Streamlit app's question pipeline (app.py).

`run_question` is plain Python under the Streamlit calls, so it is tested
directly with fakes; importing app no longer starts the page, because `main()`
runs only when Streamlit executes the script.
"""

import json
import logging

import pytest

import app
import config
from rag.types import Chunk, Retrieved

SETTINGS = {"top_k": 2, "mode": "dense", "use_mmr": False, "language": "en"}


class Embedder:
    model = "fake"

    def __init__(self, fail=False):
        self.calls, self.fail = 0, fail

    def embed(self, texts):
        self.calls += 1
        if self.fail:
            raise ConnectionError("http://embedder.internal:11434 refused")
        return [[1.0, 0.0] for _ in texts]


class Store:
    def __init__(self, *scores):
        self.results = [Retrieved(Chunk(f"c{i}", f"text {i}", "d.txt", i, "demo", {}), s)
                        for i, s in enumerate(scores)]

    def search(self, query_vec, top_k):
        return self.results[:top_k]


def _logged():
    return [json.loads(x) for x in config.QUERY_LOG_PATH.read_text(encoding="utf-8").splitlines()]


def test_importing_the_app_does_not_render_the_page():
    assert callable(app.main) and callable(app.run_question)


def test_a_refusal_embeds_once_shows_the_closest_and_is_logged(monkeypatch):
    monkeypatch.setattr(config, "SCORE_THRESHOLD", 0.35)
    monkeypatch.setattr(app, "answer_question", lambda *a, **k: pytest.fail("LLM must not run"))
    emb = Embedder()
    msg = app.run_question("weather?", Store(0.2, 0.1), None, emb, SETTINGS, corpus="demo")
    assert msg["refused"] is True and [r.score for r in msg["closest"]] == [0.2, 0.1]
    assert "0.20" in msg["refusal_reason"]
    assert emb.calls == 1
    (row,) = _logged()
    assert row == {**row, "corpus": "demo", "refused": True, "top_score": 0.2, "n_retrieved": 0}


def test_an_embedding_failure_is_a_hint_and_logs_nothing(monkeypatch):
    monkeypatch.setattr(config, "EMBED_PROVIDER", "ollama")
    msg = app.run_question("q?", Store(0.9), None, Embedder(fail=True), SETTINGS, corpus="demo")
    assert "ollama serve" in msg["embed_error"]
    assert not config.QUERY_LOG_PATH.exists()


def test_an_llm_failure_keeps_the_passages_and_logs_the_answerable_question(monkeypatch):
    def down(*a, **k):
        raise RuntimeError("All LLM providers failed: groq: no API key")

    monkeypatch.setattr(config, "SCORE_THRESHOLD", 0.35)
    monkeypatch.setattr(config, "LLM_PROVIDER", "groq")
    monkeypatch.setattr(app, "answer_question", down)
    msg = app.run_question("logs?", Store(0.9, 0.8), None, Embedder(), SETTINGS, corpus="demo")
    assert "GROQ_API_KEY" in msg["llm_error"] and len(msg["sources"]) == 2
    (row,) = _logged()
    assert row["refused"] is False and row["top_score"] == 0.9


def test_the_streamlit_rate_limit_counts_per_ip_across_sessions(monkeypatch):
    monkeypatch.setattr(config, "ASK_RATE_LIMIT_PER_MINUTE", 2)
    app._rate_store.clear()
    assert [app.ask_allowed("1.2.3.4") for _ in range(3)] == [True, True, False]
    assert app.ask_allowed("5.6.7.8") is True
    app._rate_store.clear()


def test_a_failed_index_build_hides_the_exception_text(monkeypatch, caplog):
    # The exception can carry the embedder's URL; the page must not show it.
    shown = []

    def broken():
        raise ConnectionError("http://embedder.internal:11434 refused")

    monkeypatch.setattr(config, "AUTO_INGEST", ["demo"])
    monkeypatch.setattr(app, "build_missing_indexes", broken)
    monkeypatch.setattr(app.st, "error", shown.append)
    with caplog.at_level(logging.ERROR):
        app.main()
    assert shown and "embedder.internal" not in shown[0]
    assert "embedder.internal" in caplog.text
