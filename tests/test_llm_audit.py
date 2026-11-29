"""Provider fallback, caching and truncation rules in rag/llm.py (all offline)."""

import json

import pytest

import config
from rag import llm


class _Resp:
    """Just enough of `requests.Response` for the OpenAI-style and Ollama callers."""

    def __init__(self, text="ok", status=200, finish="stop", lines=()):
        self.status_code, self.headers = status, {}
        self._text, self._finish, self._lines = text, finish, list(lines)

    def raise_for_status(self):
        if self.status_code >= 400:
            raise llm.requests.HTTPError(str(self.status_code), response=self)

    def json(self):
        return {"choices": [{"message": {"content": self._text}, "finish_reason": self._finish}]}

    def iter_lines(self):
        return iter(line.encode("utf-8") for line in self._lines)


def _cache_on(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "LLM_CACHE", True)
    monkeypatch.setattr(config, "LLM_CACHE_DIR", tmp_path / "cache")


def test_a_fallback_reply_is_not_cached_under_the_primary_key(monkeypatch, tmp_path):
    _cache_on(monkeypatch, tmp_path)
    monkeypatch.setattr(config, "GROQ_API_KEYS", ["k"])
    monkeypatch.setattr(config, "OPENROUTER_API_KEY", "o")
    state = {"groq_up": False}
    seen: list[str] = []

    def post(url, **kw):
        seen.append(url)
        if "groq" in url:
            return _Resp("from groq") if state["groq_up"] else _Resp(status=500)
        return _Resp("from openrouter")

    monkeypatch.setattr(llm.requests, "post", post)
    order = ["groq", "openrouter"]
    assert llm.complete("q", order=order) == "from openrouter"
    assert llm.last_provider() == "openrouter"
    state["groq_up"] = True  # Groq is back: the next identical request must reach it
    assert llm.complete("q", order=order) == "from groq"
    assert llm.last_provider() == "groq"


def test_a_skipped_primary_does_not_disable_the_cache(monkeypatch, tmp_path):
    """A provider with no key was never tried, so the first one that answers is the primary."""
    _cache_on(monkeypatch, tmp_path)
    monkeypatch.setattr(config, "GROQ_API_KEYS", [])
    monkeypatch.setattr(config, "OPENROUTER_API_KEY", "o")
    calls: list[str] = []
    monkeypatch.setattr(llm.requests, "post", lambda url, **kw: calls.append(url) or _Resp("x"))
    assert llm.complete("q", order=["groq", "openrouter"]) == "x"
    assert llm.complete("q", order=["groq", "openrouter"]) == "x"
    assert len(calls) == 1


def test_a_streamed_fallback_reply_is_not_cached_either(monkeypatch, tmp_path):
    _cache_on(monkeypatch, tmp_path)
    monkeypatch.setattr(config, "GROQ_API_KEYS", ["k"])
    monkeypatch.setattr(config, "OPENROUTER_API_KEY", "o")
    chunk = 'data: {"choices": [{"delta": {"content": "hi"}}]}'

    def post(url, **kw):
        if "groq" in url:
            return _Resp(status=500)
        return _Resp(lines=[chunk, "data: [DONE]"])

    monkeypatch.setattr(llm.requests, "post", post)
    assert "".join(llm.stream("q", order=["groq", "openrouter"])) == "hi"
    assert not list((tmp_path / "cache").glob("*.json"))


def test_ollama_requests_pin_temperature_zero_and_turn_thinking_off(monkeypatch):
    sent: list[dict] = []

    def post(url, **kw):
        sent.append(kw["json"])
        if kw["json"]["stream"]:
            return _Resp(lines=[json.dumps({"message": {"content": "a"}, "done": True})])
        resp = _Resp()
        resp.json = lambda: {"message": {"content": "a"}}
        return resp

    monkeypatch.setattr(llm.requests, "post", post)
    llm._ollama("p", None)
    list(llm._ollama_stream("p", None))
    assert [p["options"]["temperature"] for p in sent] == [0, 0]
    assert [p["think"] for p in sent] == [False, False]


@pytest.mark.parametrize("finish", ["length", "content_filter"])
def test_a_truncated_or_filtered_reply_falls_through_and_is_not_cached(monkeypatch, tmp_path, finish):
    _cache_on(monkeypatch, tmp_path)
    monkeypatch.setattr(config, "GROQ_API_KEYS", ["k"])
    monkeypatch.setattr(config, "OPENROUTER_API_KEY", "o")

    def post(url, **kw):
        return _Resp("cut off mid-sen", finish=finish) if "groq" in url else _Resp("whole answer")

    monkeypatch.setattr(llm.requests, "post", post)
    assert llm.complete("q", order=["groq", "openrouter"]) == "whole answer"
    assert llm.last_provider() == "openrouter"


def test_a_normal_stop_is_still_accepted(monkeypatch):
    monkeypatch.setattr(config, "GROQ_API_KEYS", ["k"])
    monkeypatch.setattr(llm.requests, "post", lambda *a, **k: _Resp("fine", finish="stop"))
    assert llm.complete("q", order=["groq"]) == "fine"


def test_a_streamed_reply_cut_by_the_length_limit_is_an_error_not_a_cache_entry(monkeypatch, tmp_path):
    _cache_on(monkeypatch, tmp_path)
    monkeypatch.setattr(config, "GROQ_API_KEYS", ["k"])
    lines = ['data: {"choices": [{"delta": {"content": "half"}}]}',
             'data: {"choices": [{"delta": {}, "finish_reason": "length"}]}', "data: [DONE]"]
    monkeypatch.setattr(llm.requests, "post", lambda *a, **k: _Resp(lines=lines))
    with pytest.raises(llm.LLMError, match="length"):
        list(llm.stream("q", order=["groq"]))
    assert not list((tmp_path / "cache").glob("*.json"))
