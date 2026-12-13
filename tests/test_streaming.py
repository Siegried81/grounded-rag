"""Offline tests for answer streaming: the LLM client, the answer step, the API and the CLI.

Streaming must change when the reader sees the text, never what the text is.
So beyond the wire formats (OpenAI-style server-sent events, Ollama NDJSON),
these tests pin down the equivalences: a streamed reply is cached under the
same key as a whole one, the final answer is normalised on the complete text
(a citation split across two deltas still counts), and POST /api/ask/stream
ends with exactly the body POST /api/ask returns. All HTTP is faked.
"""

import json

import pytest

import cli
import config
import rag.answer as answer
import rag.llm as llm
from tests.test_api import _r, client, setup  # noqa: F401 - shared fixtures


class StreamResp:
    """Stand-in for a streamed requests.Response: a status and an iterable body.

    The body goes over the wire as UTF-8 bytes, and `iter_lines` decodes it the
    way requests does for a `text/event-stream` reply without a charset: as
    ISO-8859-1. A client that asks for `decode_unicode=True` therefore gets
    mojibake for any non-ASCII character, as it does against the real API.
    """

    def __init__(self, lines, status_error=None, fail_after=None):
        self._lines = lines
        self._status_error = status_error
        self._fail_after = fail_after

    def raise_for_status(self):
        if self._status_error:
            raise self._status_error

    def iter_lines(self, decode_unicode=False):
        for i, line in enumerate(self._lines):
            if self._fail_after is not None and i == self._fail_after:
                raise ConnectionError("connection reset mid-stream")
            raw = line.encode("utf-8")
            yield raw.decode("iso-8859-1") if decode_unicode else raw


def _sse_lines(*pieces):
    """OpenAI-style stream body: one data line per delta, blank separators, [DONE]."""
    lines = []
    for p in pieces:
        lines += [f"data: {json.dumps({'choices': [{'delta': {'content': p}}]}, ensure_ascii=False)}", ""]
    return lines + ["data: [DONE]", ""]


@pytest.fixture(autouse=True)
def keys(monkeypatch):
    monkeypatch.setattr(config, "GROQ_API_KEYS", ["g"])
    monkeypatch.setattr(config, "OPENROUTER_API_KEY", "o")


# --- rag.llm.stream -------------------------------------------------------------


def test_openai_style_stream_yields_deltas_with_the_same_payload_plus_stream(monkeypatch):
    seen = {}

    def post(url, **kw):
        seen["url"], seen["kw"] = url, kw
        return StreamResp(_sse_lines("Logs ", "are kept", " [S1]."))

    monkeypatch.setattr(llm.requests, "post", post)
    assert list(llm.stream("hi", system="sys", order=["groq"])) == ["Logs ", "are kept", " [S1]."]
    payload = seen["kw"]["json"]
    assert "groq.com" in seen["url"] and seen["kw"]["stream"] is True
    assert payload["stream"] is True and payload["temperature"] == 0
    assert payload["messages"][0] == {"role": "system", "content": "sys"}
    assert llm.last_provider() == "groq"


def test_stream_decodes_non_ascii_deltas_as_utf8(monkeypatch):
    # gpt-oss writes 【S1】 and narrow no-break spaces; read as Latin-1 they became
    # "ãS1ã" and "â¯", and the citation was no longer recognised.
    pieces = ["Up to EUR 35 000 000 ", "【S1】."]
    monkeypatch.setattr(llm.requests, "post", lambda url, **kw: StreamResp(_sse_lines(*pieces)))
    assert list(llm.stream("hi", order=["groq"])) == pieces
    lines = [json.dumps({"message": {"content": "€ 【S1】"}, "done": True}, ensure_ascii=False)]
    monkeypatch.setattr(llm.requests, "post", lambda url, **kw: StreamResp(lines))
    assert list(llm.stream("hi", order=["ollama"])) == ["€ 【S1】"]


def test_ollama_stream_reads_ndjson_until_done(monkeypatch):
    lines = [json.dumps({"message": {"content": "a"}, "done": False}), "",
             json.dumps({"message": {"content": "b"}, "done": True}),
             json.dumps({"message": {"content": "never read"}})]
    monkeypatch.setattr(llm.requests, "post", lambda url, **kw: StreamResp(lines))
    assert list(llm.stream("hi", order=["ollama"])) == ["a", "b"]


def test_stream_falls_back_while_nothing_was_yielded(monkeypatch):
    calls = []

    def post(url, **kw):
        calls.append(url)
        if "groq" in url:
            return StreamResp([], status_error=RuntimeError("429"))
        return StreamResp(_sse_lines("from openrouter"))

    monkeypatch.setattr(llm.requests, "post", post)
    assert "".join(llm.stream("hi", order=["groq", "openrouter"])) == "from openrouter"
    assert len(calls) == 2 and llm.last_provider() == "openrouter"


def test_stream_does_not_switch_model_after_text_was_shown(monkeypatch):
    calls = []

    def post(url, **kw):
        calls.append(url)
        return StreamResp(_sse_lines("half an ", "answer"), fail_after=2)

    monkeypatch.setattr(llm.requests, "post", post)
    got = []
    with pytest.raises(llm.LLMError, match="interrupted"):
        for d in llm.stream("hi", order=["groq", "openrouter"]):
            got.append(d)
    assert got == ["half an "] and len(calls) == 1


_SSE_ERROR = 'data: {"error": {"message": "upstream failed"}}'
_NDJSON_ERROR = json.dumps({"error": "llama runner process has terminated"})


@pytest.mark.parametrize("order,lines", [
    (["groq"], _sse_lines("The fine is 35 mil")[:2] + [_SSE_ERROR]),
    (["groq"], _sse_lines("The fine is 35 mil")[:2]),  # cut before [DONE]
    (["ollama"], [json.dumps({"message": {"content": "The fine is 35 mil"}, "done": False}),
                  _NDJSON_ERROR]),
    (["ollama"], [json.dumps({"message": {"content": "The fine is 35 mil"}, "done": False})]),
    (["ollama"], [json.dumps({"message": {"content": "The fine is 35 mil"}, "done": True,
                              "done_reason": "length"})]),
], ids=["sse-error-event", "sse-no-done", "ndjson-error-event", "ndjson-no-done", "ndjson-length"])
def test_a_stream_cut_short_raises_and_is_not_cached(monkeypatch, tmp_path, order, lines):
    # A partial figure ("35 mil") must never pass as a whole answer, nor be served
    # again from the cache.
    monkeypatch.setattr(config, "LLM_CACHE", True)
    monkeypatch.setattr(config, "LLM_CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(llm.requests, "post", lambda url, **kw: StreamResp(lines))
    with pytest.raises(llm.LLMError, match="interrupted"):
        list(llm.stream("hi", order=order))
    assert not list((tmp_path / "cache").glob("*.json"))


def test_a_stream_closed_after_a_stop_finish_is_whole(monkeypatch):
    # Some OpenAI-compatible servers close the body after the final chunk without
    # sending [DONE]; finish_reason "stop" already says the reply is complete.
    final = 'data: ' + json.dumps({"choices": [{"delta": {}, "finish_reason": "stop"}]})
    lines = _sse_lines("The fine is 35 million.")[:2] + [final, ""]
    monkeypatch.setattr(llm.requests, "post", lambda url, **kw: StreamResp(lines))
    assert "".join(llm.stream("hi", order=["groq"])) == "The fine is 35 million."


def test_a_stream_error_before_any_text_falls_back(monkeypatch):
    def post(url, **kw):
        if "groq" in url:
            return StreamResp([_SSE_ERROR])
        return StreamResp(_sse_lines("from openrouter"))

    monkeypatch.setattr(llm.requests, "post", post)
    assert "".join(llm.stream("hi", order=["groq", "openrouter"])) == "from openrouter"


def test_ollama_whole_reply_cut_at_the_context_limit_falls_back(monkeypatch):
    class Whole:
        def __init__(self, body):
            self._body = body

        def raise_for_status(self):
            pass

        def json(self):
            return self._body

    def post(url, **kw):
        if "api/chat" in url:
            return Whole({"message": {"content": "The fine is 35 mil"}, "done": True,
                          "done_reason": "length"})
        return Whole({"choices": [{"message": {"content": "whole"}, "finish_reason": "stop"}]})

    monkeypatch.setattr(llm.requests, "post", post)
    assert llm.complete("hi", order=["ollama", "openrouter"]) == "whole"


def test_stream_empty_reply_falls_through_and_all_failing_raises(monkeypatch):
    monkeypatch.setattr(llm.requests, "post", lambda url, **kw: StreamResp(_sse_lines()))
    with pytest.raises(llm.LLMError, match="empty reply"):
        list(llm.stream("hi", order=["groq", "openrouter"]))
    monkeypatch.setattr(config, "GROQ_API_KEYS", [])
    monkeypatch.setattr(config, "OPENROUTER_API_KEY", "")
    with pytest.raises(llm.LLMError, match="no API key"):
        list(llm.stream("hi", order=["groq", "openrouter"]))


def test_a_streamed_reply_is_the_cached_reply_of_complete(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "LLM_CACHE", True)
    monkeypatch.setattr(config, "LLM_CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(llm.requests, "post", lambda url, **kw: StreamResp(_sse_lines("A ", "B")))
    assert "".join(llm.stream("q", system="s", order=["groq"])) == "A B"

    monkeypatch.setattr(llm.requests, "post", lambda *a, **k: pytest.fail("must be a cache hit"))
    assert llm.complete("q", system="s", order=["groq"]) == "A B"
    assert list(llm.stream("q", system="s", order=["groq"])) == ["A B"]


def test_a_cached_stream_names_its_provider_on_the_thread_that_ends_it(monkeypatch):
    # Starlette runs each next() of a sync generator on a pool thread, and
    # stream_answer reads last_provider() after the last one, as the live path
    # sets it. A cached reply must set it there too, not on the delta's thread.
    import threading

    monkeypatch.setattr(llm, "_cache_get", lambda path: ("A B", "groq"))
    gen = llm.stream("q", order=["groq"])
    got = {}
    first = threading.Thread(target=lambda: got.setdefault("delta", next(gen)))
    first.start(); first.join()

    def finish():
        got["rest"] = list(gen)
        got["provider"] = llm.last_provider()

    last = threading.Thread(target=finish)
    last.start(); last.join()
    assert got == {"delta": "A B", "rest": [], "provider": "groq"}


# --- rag.answer.stream_answer ---------------------------------------------------


def test_stream_answer_normalises_a_citation_split_across_deltas(monkeypatch):
    monkeypatch.setattr(llm, "stream", lambda prompt, system=None: iter(["Logs are kept 【S", "1】."]))
    events = list(answer.stream_answer("q", [_r(1, 0.9)]))
    assert events[:2] == [("delta", "Logs are kept 【S"), ("delta", "1】.")]
    kind, final = events[-1]
    assert kind == "answer" and final.text == "Logs are kept [S1]." and not final.refused


def test_stream_answer_equals_answer_question(monkeypatch):
    text = "Logs are kept [**S1**, **S2**]."
    monkeypatch.setattr(llm, "complete", lambda prompt, system=None: text)
    monkeypatch.setattr(llm, "stream", lambda prompt, system=None: iter([text[:9], text[9:]]))
    retrieved = [_r(1, 0.9), _r(2, 0.8)]
    whole = answer.answer_question("q", retrieved, language="fr")
    streamed = list(answer.stream_answer("q", retrieved, language="fr"))[-1][1]
    assert streamed == whole


def test_stream_answer_refuses_without_calling_the_llm(monkeypatch):
    monkeypatch.setattr(llm, "stream", lambda *a, **k: pytest.fail("LLM must not run"))
    events = list(answer.stream_answer("q", [], language="fr"))
    assert len(events) == 1 and events[0][0] == "answer"
    assert events[0][1].refused and events[0][1].text == answer.REFUSAL_MESSAGES["fr"]


# --- POST /api/ask/stream -------------------------------------------------------


def _events(resp):
    """Parse a text/event-stream body into [(event, data)]."""
    out = []
    for block in resp.text.split("\n\n"):
        if not block.strip():
            continue
        lines = dict(line.split(": ", 1) for line in block.split("\n"))
        out.append((lines["event"], json.loads(lines["data"])))
    return out


def _without_latency(body):
    return {k: v for k, v in body.items() if k != "latency"}


def test_stream_endpoint_ends_with_the_ask_body(setup, client, monkeypatch):
    text = "High-risk systems must keep logs and documentation 【S1】."
    monkeypatch.setattr(llm, "complete", lambda prompt, system=None: text)
    monkeypatch.setattr(llm, "stream", lambda prompt, system=None: iter([text[:20], text[20:]]))
    req = {"corpus": "demo", "question": "What must high-risk systems keep?", "top_k": 2}

    resp = client.post("/api/ask/stream", json=req)
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    events = _events(resp)
    assert [e for e, _ in events] == ["sources", "delta", "delta", "done"]
    assert [s["sid"] for s in events[0][1]] == [1, 2] and not any(s["cited"] for s in events[0][1])
    assert "".join(d["text"] for e, d in events if e == "delta") == text

    done = events[-1][1]
    whole = client.post("/api/ask", json=req).json()
    assert _without_latency(done) == _without_latency(whole)
    assert done["answer"].endswith("[S1].") and done["verification"]["ok"] is True
    assert done["sources"][0]["cited"] is True


def test_stream_endpoint_refusal_is_a_single_done_event(setup, client, monkeypatch):
    setup["store"].results = [_r(1, 0.1)]
    monkeypatch.setattr(llm, "stream", lambda *a, **k: pytest.fail("LLM must not run"))
    events = _events(client.post("/api/ask/stream", json={"corpus": "demo", "question": "weather?"}))
    assert [e for e, _ in events] == ["done"]
    assert events[0][1]["refused"] is True and events[0][1]["refusal"]["best_score"] == 0.1


def test_stream_endpoint_llm_failure_mid_stream_keeps_the_passages(setup, client, monkeypatch):
    def broken(prompt, system=None):
        yield "partial "
        raise llm.LLMError("groq: stream interrupted: reset")

    monkeypatch.setattr(llm, "stream", broken)
    monkeypatch.setattr(config, "LLM_PROVIDER", "groq")
    events = _events(client.post("/api/ask/stream", json={"corpus": "demo", "question": "logs?"}))
    assert [e for e, _ in events] == ["sources", "delta", "done"]
    done = events[-1][1]
    assert done["error"]["kind"] == "llm" and done["answer"] is None
    assert len(done["sources"]) == 2


@pytest.mark.parametrize("payload, status", [
    ({"corpus": "demo", "question": "   "}, 422),
    ({"corpus": "nope", "question": "logs?"}, 404),
])
def test_stream_endpoint_rejects_bad_requests_before_streaming(setup, client, payload, status):
    assert client.post("/api/ask/stream", json=payload).status_code == status


def test_config_reports_whether_uis_stream(setup, client, monkeypatch):
    monkeypatch.setattr(config, "STREAM_ANSWERS", False)
    assert client.get("/api/config").json()["stream_answers"] is False
    monkeypatch.setattr(config, "STREAM_ANSWERS", True)
    assert client.get("/api/config").json()["stream_answers"] is True


# --- cli.py ask --stream --------------------------------------------------------


def test_cli_prints_deltas_then_the_normalised_answer(monkeypatch, capsys):
    monkeypatch.setattr(llm, "stream", lambda prompt, system=None: iter(["Kept ", "【S1】."]))
    final = cli._print_streamed("q", [_r(1, 0.9)])
    out = capsys.readouterr().out
    assert out.startswith("Kept 【S1】.\n")
    assert "With citations normalised:\nKept [S1]." in out
    assert final.text == "Kept [S1]."


def test_cli_stream_refusal_prints_the_refusal(monkeypatch, capsys):
    monkeypatch.setattr(llm, "stream", lambda *a, **k: pytest.fail("LLM must not run"))
    final = cli._print_streamed("q", [])
    assert capsys.readouterr().out.strip() == answer.REFUSAL_MESSAGE and final.refused


def test_cli_ask_logs_the_best_dense_cosine_even_on_a_refusal(monkeypatch, tmp_path, capsys):
    """The query log's top_score is the gate's number, so a refusal shows how far below it was."""
    import argparse
    import json as _json

    import rag.embed
    import rag.lexical
    import rag.store

    class Store:
        model = None

        def search(self, vec, k):
            return [_r(1, 0.2)][:k]  # below the 0.35 gate

    class Emb:
        model = None

        def embed(self, texts):
            return [[1.0, 0.0] for _ in texts]

    def no_bm25(path):
        raise FileNotFoundError(path)

    monkeypatch.setattr(rag.store.VectorStore, "load", staticmethod(lambda path: Store()))
    monkeypatch.setattr(rag.lexical.BM25Index, "load", staticmethod(no_bm25))
    monkeypatch.setattr(rag.embed, "get_embedder", lambda *a, **k: Emb())
    monkeypatch.setattr(config, "SCORE_THRESHOLD", 0.35)
    monkeypatch.setattr(config, "QUERY_LOG_PATH", tmp_path / "q.jsonl")
    monkeypatch.setattr(rag.llm, "complete", lambda *a, **k: pytest.fail("LLM must not run"))
    args = argparse.Namespace(corpus="demo", question=["weather?"], stream=False)
    assert cli.cmd_ask(args) == 0
    row = _json.loads((tmp_path / "q.jsonl").read_text(encoding="utf-8"))
    assert row["refused"] is True and row["top_score"] == 0.2
