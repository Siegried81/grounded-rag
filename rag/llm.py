"""Provider-agnostic single-shot chat client with ordered fallback.

Each provider attempt is exactly one HTTP call with a fixed payload and no tool
use or looping: the answer step needs text, not an agent. Falling back across
providers (hosted free tiers first, local Ollama last) keeps the app answering
when one backend is rate-limited or down.

Two protections for free tiers: when every Groq key is rate-limited, the client
waits for the window Groq announces, when it reopens within
``config.GROQ_MAX_WAIT_S``, and retries once before falling back; and successful completions are cached on disk by an
exact hash of the request (``config.LLM_CACHE``), so a repeated question or a
re-run evaluation costs no quota.

`stream` is the same request delivered token by token, for the UIs: same
payload apart from the provider's stream flag, same fallback order, same cache
entry. It only changes when the reader sees the text, never what the text is.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from collections.abc import Iterator

import requests

import config
from rag.cache import atomic_write

TIMEOUT_S = 60


class LLMError(Exception):
    """Raised when every provider in the fallback order failed or was skipped."""


# Which provider produced the last completion on this thread. The fallback chain
# can silently move from Groq to OpenRouter or Ollama, so evaluation rows record
# it: a result is only "from gpt-oss-120b" if it says so.
_last = threading.local()


def last_provider() -> str | None:
    """Provider name of this thread's last successful `complete` call, or None."""
    return getattr(_last, "provider", None)


def _messages(prompt: str, system: str | None) -> list[dict]:
    """Build the chat message list; the system turn is optional."""
    msgs = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": prompt})
    return msgs


# finish_reason values that mean the text is not the model's complete answer:
# cut at the token limit, or withheld by a provider's content filter.
_INCOMPLETE_FINISH = ("length", "content_filter")


def _check_finish(reason: str | None) -> None:
    """Raise when a provider says its reply was cut short or filtered.

    A truncated answer would otherwise be accepted, verified as if whole and
    cached; raising makes `complete` try the next provider, like any failure.
    """
    if reason in _INCOMPLETE_FINISH:
        raise ValueError(f"incomplete reply (finish_reason={reason})")


def _openai_style(url: str, key: str, model: str, prompt: str, system: str | None) -> str:
    """Call an OpenAI-compatible chat endpoint (Groq, OpenRouter, Hugging Face, Azure) and return the text.

    The hosted providers share one wire format, so one helper avoids duplication.
    """
    resp = requests.post(
        url,
        headers={"Authorization": f"Bearer {key}"},
        json={"model": model, "messages": _messages(prompt, system), "temperature": 0},
        timeout=TIMEOUT_S,
    )
    resp.raise_for_status()
    choice = resp.json()["choices"][0]
    _check_finish(choice.get("finish_reason"))
    return choice["message"]["content"]


def _utf8_lines(resp) -> Iterator[str]:
    """Yield the lines of a streamed response, decoded as UTF-8.

    Not `iter_lines(decode_unicode=True)`: Groq sends `text/event-stream`
    without a charset, so requests falls back to ISO-8859-1 and turns
    "【S1】" into "ãS1ã", which no longer counts as a citation. Splitting
    the raw bytes on newlines is safe, since no UTF-8 multi-byte sequence
    contains one.
    """
    for line in resp.iter_lines():
        yield line.decode("utf-8")


def _openai_style_stream(url: str, key: str, model: str, prompt: str,
                         system: str | None) -> Iterator[str]:
    """Open a streamed OpenAI-compatible completion and return an iterator of text deltas.

    The request is sent and its status checked HERE, before the iterator is
    returned, so a 429 or a bad key raises at the same point as in
    `_openai_style` and key rotation and provider fallback still apply. The
    body is server-sent events: one `data: {json}` line per delta, ending with
    `data: [DONE]`. An `error` event, or a body that ends before `[DONE]` or a
    final `finish_reason`, raises (see `_stream_error`), so a cut reply is never
    taken as whole.
    """
    resp = requests.post(
        url,
        headers={"Authorization": f"Bearer {key}"},
        json={"model": model, "messages": _messages(prompt, system), "temperature": 0,
              "stream": True},
        timeout=TIMEOUT_S,
        stream=True,
    )
    resp.raise_for_status()

    def deltas() -> Iterator[str]:
        for line in _utf8_lines(resp):
            if not line or not line.startswith("data:"):
                continue
            data = line[len("data:"):].strip()
            if data == "[DONE]":
                return
            event = json.loads(data)
            _stream_error(event)
            choices = event.get("choices") or [{}]
            text = (choices[0].get("delta") or {}).get("content")
            if text:
                yield text
            finish = choices[0].get("finish_reason")
            _check_finish(finish)
            if finish:  # some compatible servers close here without [DONE]
                return
        raise ValueError("stream ended before [DONE]")

    return deltas()


def _stream_error(event: dict) -> None:
    """Raise when a streamed event is an error rather than a delta.

    Groq and OpenRouter send `{"error": ...}` mid-stream and Ollama sends
    `{"error": "..."}`; neither carries text, so skipping them would accept the
    reply cut at that point as complete and cache it. The provider's message is
    left out of ours: it can name the account (an org id).
    """
    if event.get("error"):
        raise ValueError("error event in the stream")


_DURATION_PART = re.compile(r"(\d+(?:\.\d+)?)(ms|h|m|s)")


def _seconds(value: str | None) -> float | None:
    """Parse a Groq reset header ("7.66s", "1m2.5s", "250ms") or plain seconds."""
    if not value:
        return None
    try:
        return float(value)
    except ValueError:
        pass
    parts = _DURATION_PART.findall(value)
    if not parts:
        return None
    scale = {"ms": 0.001, "s": 1.0, "m": 60.0, "h": 3600.0}
    return sum(float(n) * scale[unit] for n, unit in parts)


def _rate_limit_wait(exc: Exception) -> float | None:
    """Seconds a 429 error says to wait: retry-after, else the longest reset header.

    Groq sends one reset per limit (tokens, requests) without saying which one was
    hit, so the shortest can reopen while the other still refuses.
    """
    resp = getattr(exc, "response", None)
    if resp is None or getattr(resp, "status_code", None) != 429:
        return None
    headers = getattr(resp, "headers", None) or {}
    wait = _seconds(headers.get("retry-after"))
    if wait is None:
        wait = max(
            _seconds(headers.get("x-ratelimit-reset-tokens")) or 0,
            _seconds(headers.get("x-ratelimit-reset-requests")) or 0,
        )
    return wait if wait > 0 else None


def _groq(prompt: str, system: str | None, call=_openai_style):
    """Call Groq, rotating through the configured keys until one succeeds.

    `call` is `_openai_style` for a whole reply or `_openai_style_stream` for a
    streamed one; both raise on a bad status before returning, so rotation and
    the rate-limit wait below are shared by the two.

    The free tier is rate-limited per key, so when a key fails (typically a 429)
    we try the next one. When every key was rate-limited and Groq announced when
    its window resets within ``config.GROQ_MAX_WAIT_S``, we wait that long and go
    round the keys once more; only then do we raise, letting `complete` fall
    back to the next provider. A longer window is not waited for at all. The empty-keys case is handled by
    `complete`, which skips Groq when no key is set.
    """
    last_exc: Exception | None = None
    for round_ in range(2):
        waits: list[float] = []
        for key in config.GROQ_API_KEYS:
            try:
                return call(
                    "https://api.groq.com/openai/v1/chat/completions",
                    key, config.GROQ_MODEL, prompt, system,
                )
            except Exception as exc:  # rate-limited/failed key -> try the next one
                last_exc = exc
                wait = _rate_limit_wait(exc)
                if wait is not None:
                    waits.append(wait)
        all_limited = bool(waits) and len(waits) == len(config.GROQ_API_KEYS)
        # A window that reopens after the cap would only fail again: fall back now.
        if round_ or not all_limited or min(waits) > config.GROQ_MAX_WAIT_S:
            break
        time.sleep(min(waits) + 0.5)
    raise last_exc if last_exc else RuntimeError("no Groq API keys configured")


def _openrouter(prompt: str, system: str | None, call=_openai_style):
    """Call OpenRouter and return the reply text (or, with `call` streaming, its deltas)."""
    return call(
        "https://openrouter.ai/api/v1/chat/completions",
        config.OPENROUTER_API_KEY, config.OPENROUTER_MODEL, prompt, system,
    )


def _huggingface(prompt: str, system: str | None, call=_openai_style):
    """Call Hugging Face's Inference Providers router (OpenAI wire format)."""
    return call(
        "https://router.huggingface.co/v1/chat/completions",
        config.HF_TOKEN, config.HF_MODEL, prompt, system,
    )


def _azure_openai(prompt: str, system: str | None, call=_openai_style):
    """Call an Azure OpenAI deployment through the resource's OpenAI-compatible v1 API.

    The v1 API takes the key as a bearer token and the deployment name as the
    model, so the shared helpers serve it unchanged. Azure's content filter
    either rejects a prompt (an HTTP 400, a failure like any other) or returns
    a null content, which `complete` already treats as an empty reply: both fall
    through to the next provider and neither is cached.
    """
    return call(
        f"{config.azure_openai_v1_url()}/chat/completions",
        config.AZURE_OPENAI_API_KEY, config.AZURE_OPENAI_DEPLOYMENT, prompt, system,
    )


def _ollama(prompt: str, system: str | None) -> str:
    """Call the local Ollama chat endpoint (non-streaming) and return the reply text.

    `think` is off: a thinking model (gemma4) otherwise reasons out of sight
    before it answers, which took 155 s on one eval question and ran past
    `TIMEOUT_S` on others. Models without thinking ignore the flag.
    """
    resp = requests.post(
        f"{config.OLLAMA_URL}/api/chat",
        json={
            "model": config.OLLAMA_LLM_MODEL,
            "messages": _messages(prompt, system),
            "stream": False,
            "think": False,
            "options": {"temperature": 0},
        },
        timeout=TIMEOUT_S,
    )
    resp.raise_for_status()
    body = resp.json()
    # "length": the reply hit num_predict or the context window, so it is cut.
    _check_finish(body.get("done_reason"))
    return body["message"]["content"]


def _ollama_stream(prompt: str, system: str | None) -> Iterator[str]:
    """Open a streamed Ollama chat and return an iterator of text deltas.

    Ollama streams newline-delimited JSON objects, each carrying a piece of
    `message.content`, the last one with `done: true`. As in
    `_openai_style_stream`, the status is checked before the iterator is
    returned, so a daemon that is down fails over like the non-streamed call.
    """
    resp = requests.post(
        f"{config.OLLAMA_URL}/api/chat",
        json={
            "model": config.OLLAMA_LLM_MODEL,
            "messages": _messages(prompt, system),
            "stream": True,
            "think": False,
            "options": {"temperature": 0},
        },
        timeout=TIMEOUT_S,
        stream=True,
    )
    resp.raise_for_status()

    def deltas() -> Iterator[str]:
        for line in _utf8_lines(resp):
            if not line:
                continue
            event = json.loads(line)
            _stream_error(event)
            text = (event.get("message") or {}).get("content")
            if text:
                yield text
            if event.get("done"):
                _check_finish(event.get("done_reason"))
                return
        raise ValueError("stream ended before done")

    return deltas()


def _provider_table() -> dict:
    """Map provider name -> (callable, key); read at call time so config changes apply.

    A falsy key means the provider is skipped; Ollama needs none, hence True.
    Azure needs three settings, not one, so its "key" is falsy until the
    endpoint and the deployment are set too.
    """
    azure_ready = bool(config.AZURE_OPENAI_API_KEY and config.AZURE_OPENAI_ENDPOINT
                       and config.AZURE_OPENAI_DEPLOYMENT)
    return {
        "groq": (_groq, config.GROQ_API_KEYS),
        "openrouter": (_openrouter, config.OPENROUTER_API_KEY),
        "huggingface": (_huggingface, config.HF_TOKEN),
        "azure_openai": (_azure_openai, azure_ready),
        "ollama": (_ollama, True),
    }


def complete(prompt: str, *, system: str | None = None, order: list[str] | None = None) -> str:
    """Return the first successful completion across providers, else raise LLMError.

    Providers are tried in priority order (de-duplicated); those missing an API key
    are skipped rather than treated as errors, and the final error lists why each
    one did not produce text.

    A reply is cached only when no earlier provider in the order was tried and
    failed: the cache key names the whole order, so a fallback's answer stored
    under it would be served again after the primary provider recovers. A
    provider skipped for lacking a key was never tried and does not count.
    """
    names = list(dict.fromkeys(order if order is not None else config.LLM_FALLBACK_ORDER))
    cache_path = _cache_path(names, prompt, system)
    cached = _cache_get(cache_path)
    if cached is not None:
        _last.provider = cached[1]
        return cached[0]
    table = _provider_table()
    reasons: list[str] = []
    degraded = False  # an earlier provider was tried and failed
    for name in names:
        if name not in table:
            reasons.append(f"{name}: unknown provider")
            continue
        fn, key = table[name]
        if not key:
            reasons.append(f"{name}: no API key")
            continue
        try:
            text = fn(prompt, system)
        except Exception as exc:  # any failure -> try the next provider
            reasons.append(f"{name}: {exc}")
            degraded = True
            continue
        if not isinstance(text, str) or not text.strip():
            # gpt-oss sometimes returns null or "" content. That is a failed
            # attempt, not an answer: try the next provider and never cache it.
            reasons.append(f"{name}: empty reply")
            degraded = True
            continue
        if not degraded:
            _cache_put(cache_path, text, name)
        _last.provider = name
        return text
    raise LLMError("All LLM providers failed: " + "; ".join(reasons or ["none configured"]))


def _stream_table() -> dict:
    """Map provider name -> function opening a streamed reply; same keys as `_provider_table`."""
    return {
        "groq": lambda p, s: _groq(p, s, call=_openai_style_stream),
        "openrouter": lambda p, s: _openrouter(p, s, call=_openai_style_stream),
        "huggingface": lambda p, s: _huggingface(p, s, call=_openai_style_stream),
        "azure_openai": lambda p, s: _azure_openai(p, s, call=_openai_style_stream),
        "ollama": _ollama_stream,
    }


def stream(prompt: str, *, system: str | None = None,
           order: list[str] | None = None) -> Iterator[str]:
    """Yield the completion of `complete(prompt, ...)` as text deltas, as they arrive.

    Same request, provider order, key skipping and cache as `complete`: a cached
    reply is yielded whole, and a streamed reply is cached under the same key,
    so streaming and non-streaming answers to one question are interchangeable.

    Fallback only happens while nothing has been yielded: once a provider has
    sent text, the reader has seen it, so a failure after that point raises
    LLMError instead of silently continuing with another model's answer. An
    empty reply falls through to the next provider, as in `complete`, and a reply
    that follows a failed provider is not cached, for the same reason.
    """
    names = list(dict.fromkeys(order if order is not None else config.LLM_FALLBACK_ORDER))
    cache_path = _cache_path(names, prompt, system)
    cached = _cache_get(cache_path)
    if cached is not None:
        yield cached[0]
        # Set on the thread whose next() ends the generator, as the live path does.
        _last.provider = cached[1]
        return
    keys = {name: key for name, (_, key) in _provider_table().items()}
    openers = _stream_table()
    reasons: list[str] = []
    degraded = False  # an earlier provider was tried and failed
    for name in names:
        if name not in openers:
            reasons.append(f"{name}: unknown provider")
            continue
        if not keys[name]:
            reasons.append(f"{name}: no API key")
            continue
        parts: list[str] = []
        try:
            for delta in openers[name](prompt, system):
                parts.append(delta)
                yield delta
        except Exception as exc:  # before any text: next provider; after: give up
            if any(p.strip() for p in parts):
                raise LLMError(f"{name}: stream interrupted: {exc}") from exc
            reasons.append(f"{name}: {exc}")
            degraded = True
            continue
        text = "".join(parts)
        if not text.strip():
            reasons.append(f"{name}: empty reply")
            degraded = True
            continue
        if not degraded:
            _cache_put(cache_path, text, name)
        _last.provider = name
        return
    raise LLMError("All LLM providers failed: " + "; ".join(reasons or ["none configured"]))


def _cache_path(names: list[str], prompt: str, system: str | None):
    """Cache file for this exact request, or None when caching is off.

    The key covers the provider order and every model in it, so changing the
    configured model or provider never serves an answer from another one. The
    Hugging Face model and the Azure deployment are added only when their
    provider is in the order, so keys built before they existed still match.
    """
    if not config.LLM_CACHE:
        return None
    models = [config.GROQ_MODEL, config.OPENROUTER_MODEL, config.OLLAMA_LLM_MODEL]
    if "huggingface" in names:
        models.append(config.HF_MODEL)
    if "azure_openai" in names:
        models.append(config.AZURE_OPENAI_DEPLOYMENT)
    request = {
        "order": names,
        "models": models,
        "system": system,
        "prompt": prompt,
    }
    digest = hashlib.sha256(json.dumps(request, sort_keys=True, ensure_ascii=False).encode())
    return config.LLM_CACHE_DIR / f"{digest.hexdigest()}.json"


def _cache_get(path) -> tuple[str, str | None] | None:
    """A stored (completion, provider) for this request; a missing, broken or empty entry is a miss.

    Entries written before the provider was recorded have none.
    """
    if path is None or not path.exists():
        return None
    try:
        entry = json.loads(path.read_text(encoding="utf-8"))
        text = entry["text"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if not isinstance(text, str) or not text.strip():
        return None
    return text, entry.get("provider")


def _cache_put(path, text: str, provider: str) -> None:
    """Store a completion and the provider that produced it; a write failure never fails the answer."""
    if path is None:
        return
    try:
        atomic_write(path, json.dumps({"text": text, "provider": provider},
                                      ensure_ascii=False).encode("utf-8"))
    except OSError:
        pass
