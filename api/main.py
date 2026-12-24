"""JSON API over the grounded RAG pipeline, consumed by the React UI in web/.

It mirrors app.py (the Streamlit UI) call for call: the same `retrieve` ->
`answer_question` -> `verify_answer` sequence, the same per-corpus caching of the
store, BM25 index and embedder, and the same refusal and error explanations from
`rag/ui_helpers.py`. Nothing here decides what an answer, a refusal or a grounding
score means; it only serialises what the pipeline already produces, so both UIs
show identical behaviour.

Failures of the embedding backend or of every LLM provider are returned as a
normal 200 response with an `error` object and an actionable hint, not as a 500:
the retrieved passages are still useful to the reader, exactly as in app.py.

Run with `uvicorn api.main:app --port 8002`. When `web/dist` exists (after
`npm run build` in web/), the built UI is served from `/` by the same process.
"""

from __future__ import annotations

import hmac
import json
import logging
import threading
import time
from collections import deque
from functools import lru_cache
from typing import Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

import config
from rag import ui_helpers as ui
from rag.answer import answer_question, stream_answer
from rag.embed import get_embedder
from rag.ingest import document_paths, read_document
from rag.lexical import BM25Index
from rag.logging_utils import log_query
from rag.nli import nli_summary
from rag.rate_limit import allow
from rag.retrieve import IndexMismatchError, retrieve
from rag.store import VectorStore
from rag.verify import extract_citations, verify_answer

log = logging.getLogger("api")

EVAL_DIR = config.ROOT / "eval"
WEB_DIST = config.ROOT / "web" / "dist"
# Interface languages for server-generated texts (examples, explanations,
# limitations, pipeline steps); see config.SUPPORTED_UI_LANGUAGES.
UiLang = Literal["en", "fr"]
AnswerLang = Literal["auto", "en", "fr", "nl"]
# Cap on what /api/document sends back. The shipped corpora top out around 70 kB,
# so this only bites if someone drops a very large file into a corpus folder.
MAX_DOCUMENT_CHARS = 400_000
# The Vite dev server; in production the UI is served by this same app, so no
# other origin needs to be allowed.
DEV_ORIGINS = ["http://localhost:5180", "http://127.0.0.1:5180"]

app = FastAPI(title="Grounded RAG API", version="1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=DEV_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "X-API-Key"],
)


# --- Resources ------------------------------------------------------------------


def indexed_corpora() -> list[str]:
    """Corpus folders under DATA_DIR that already have a built index (as app.py).

    Judged on the store's two files, not on the folder: an interrupted ingest
    leaves a folder with only the embedding cache, and loading that would crash
    the page for every corpus.
    """
    if not config.DATA_DIR.exists():
        return []
    return sorted(
        p.name for p in config.DATA_DIR.iterdir()
        if p.is_dir() and VectorStore.exists(config.index_path(p.name))
    )


@lru_cache(maxsize=None)
def load_resources(corpus: str):
    """Load the store, BM25 index and embedder once per corpus (expensive, reusable).

    Same contract as app.py's `load_resources`: a corpus indexed before the
    keyword channel existed has no BM25 file and runs dense-only.
    """
    try:
        bm25 = BM25Index.load(config.bm25_path(corpus))
    except FileNotFoundError:
        bm25 = None
    return VectorStore.load(config.index_path(corpus)), bm25, get_embedder()


@lru_cache(maxsize=None)
def load_stats(corpus: str) -> dict:
    """Document/chunk/language counts for a corpus, computed once.

    VectorStore exposes no public chunk accessor, so this reads its chunk list
    directly, as app.py does; it is read-only and display-only.
    """
    store, _, _ = load_resources(corpus)
    return ui.corpus_stats(store._chunks)


def llm_model_name() -> str:
    """Model name for the configured generation provider (never a key)."""
    return ui.llm_model_name()


def llm_key_configured() -> bool:
    """False when the primary provider lacks its key or settings (Ollama needs none).

    Only this boolean leaves the server; key values are never serialised.
    """
    return not ui.llm_key_missing()


def _require_corpus(corpus: str) -> None:
    """Raise 404 unless `corpus` is an indexed corpus (also blocks path tricks)."""
    if corpus not in indexed_corpora():
        raise HTTPException(status_code=404, detail=f"Unknown or unindexed corpus: {corpus!r}")


# --- Serialisation ----------------------------------------------------------------


def _source_dict(index: int, r, terms: list[str], cited: list[int]) -> dict:
    """One passage as JSON: label, score, plain + highlighted excerpt, cited flag.

    `score` is the dense cosine; `score_source` says which channel found the
    passage ("dense", "bm25" or "both"), see `rag.types.Retrieved`.

    `excerpt_html` comes from `ui.highlight_and_linkify`, which escapes the passage
    before adding <mark> tags and http(s) links, so it is safe to inject as HTML in
    the browser.
    """
    excerpt = ui.snippet(r.chunk.text, terms)
    return {
        "sid": index,
        "source": r.chunk.source,
        "page": (r.chunk.meta or {}).get("page"),
        "location": ui.format_location(r.chunk.source, r.chunk.meta),
        "score": round(float(r.score), 4),
        "score_source": getattr(r, "score_source", "dense"),
        "excerpt": excerpt,
        "excerpt_html": ui.highlight_and_linkify(excerpt, terms),
        "cited": index in cited,
    }


def _sources(results, question: str, cited: list[int]) -> list[dict]:
    """Serialise a ranked list of passages, numbered S1..Sn like the prompt."""
    terms = ui.query_terms(question)
    return [_source_dict(i, r, terms, cited) for i, r in enumerate(results, 1)]


def _resolve_document(corpus: str, source: str):
    """Map a citation's filename back to the document on disk, or raise 404.

    The name is compared against the corpus listing instead of being joined onto
    a path, so a crafted `source` ("../.env", an absolute path, a file in a
    sibling corpus) resolves to nothing rather than to a file outside the corpus.
    Matching `ingest.document_paths` also means only indexed files can be opened.
    """
    _require_corpus(corpus)
    for path in document_paths(corpus):
        if path.name == source:
            return path
    raise HTTPException(status_code=404, detail=f"Unknown source: {source!r}")


def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
    """401 unless X-API-Key matches config.RAG_API_KEY; no check when it is unset.

    Compared as utf-8 bytes: hmac.compare_digest raises TypeError on a non-ASCII
    str, and Starlette decodes headers as latin-1, so "X-API-Key: \u00e9" would
    otherwise be a 500 instead of a 401.
    """
    if config.RAG_API_KEY and not hmac.compare_digest(
            (x_api_key or "").encode("utf-8"), config.RAG_API_KEY.encode("utf-8")):
        raise HTTPException(401, "missing or invalid X-API-Key header")


# --- Routes -----------------------------------------------------------------------


@app.get("/api/health")
async def health() -> dict:
    """Liveness check; touches no index or provider so it never fails on config.

    `async` keeps it out of the thread pool the asks wait in: with every thread
    held by a slow LLM, a sync route would time out and get the pod restarted.
    """
    return {"status": "ok"}


@app.get("/api/config", dependencies=[Depends(require_api_key)])
def get_config(
    corpus: str | None = Query(default=None),
    ui_lang: UiLang = Query(default="en"),
) -> dict:
    """Badges, pipeline steps, limitations and language options, from the live settings.

    Limitations mention BM25 only when the corpus has a keyword index, so the
    optional `corpus` parameter makes that list match the selected corpus;
    without it, BM25 is assumed available when any corpus has it. `ui_lang`
    picks the language of the pipeline steps and limitations (English default).
    """
    corpora = indexed_corpora()
    if corpus is not None:
        _require_corpus(corpus)
        has_bm25 = load_resources(corpus)[1] is not None
    else:
        has_bm25 = any(load_resources(c)[1] is not None for c in corpora)
    return {
        "llm_provider": config.LLM_PROVIDER,
        "llm_model": llm_model_name(),
        "embed_provider": config.EMBED_PROVIDER,
        "retrieval_mode": config.RETRIEVAL_MODE,
        "top_k": min(config.TOP_K, 10),
        "use_mmr": config.USE_MMR,
        "reranker": None if config.RERANKER == "none" else config.RERANK_MODEL,
        "refusal_threshold": config.SCORE_THRESHOLD,
        "min_grounding": config.VERIFY_MIN_GROUNDING,
        "llm_key_configured": llm_key_configured(),
        "stream_answers": config.STREAM_ANSWERS,
        "pipeline_steps": ui.pipeline_steps(ui_lang),
        "limitations": ui.build_limitations(
            config.SCORE_THRESHOLD, config.VERIFY_MIN_GROUNDING, has_bm25, lang=ui_lang
        ),
        "languages": list(config.SUPPORTED_ANSWER_LANGUAGES),
        "default_language": config.DEFAULT_ANSWER_LANGUAGE,
        "ui_languages": list(config.SUPPORTED_UI_LANGUAGES),
    }


@app.get("/api/corpora", dependencies=[Depends(require_api_key)])
def get_corpora(ui_lang: UiLang = Query(default="en")) -> dict:
    """Every indexed corpus with its stats, available modes and example questions.

    Loading the index needs no network (the embedder is only built, not called),
    so this works without any LLM key or running Ollama. `examples_by_language`
    carries the examples in every UI language; `examples` is the `ui_lang` entry
    (English by default), so a client that ignores languages keeps working.
    """
    items = []
    for name in indexed_corpora():
        _, bm25, _ = load_resources(name)
        stats = load_stats(name)
        eval_path = EVAL_DIR / f"{name}_eval.jsonl"
        by_lang = {
            lang: ui.localized_examples(eval_path, lang) for lang in config.SUPPORTED_UI_LANGUAGES
        }
        items.append({
            "name": name,
            "label": ui.corpus_label(name),
            "documents": stats["documents"],
            "chunks": stats["chunks"],
            "pages": stats["pages"],
            "languages": stats["languages"],
            "sources": stats["sources"],
            "has_bm25": bm25 is not None,
            "modes": ["hybrid", "dense"] if bm25 is not None else ["dense"],
            "examples": by_lang[ui_lang],
            "examples_by_language": by_lang,
        })
    return {"corpora": items}


@app.get("/api/document", dependencies=[Depends(require_api_key)])
def get_document(
    corpus: str = Query(min_length=1),
    source: str = Query(min_length=1),
    q: str = Query(default="", max_length=2000),
) -> dict:
    """Return one cited document in full, with the question's terms highlighted.

    A source card only shows a window around the match (`ui.snippet`), which is
    not enough to check a citation: this is what lets the reader open the file the
    passage came from and read around it. `q` is the question, so the same words
    are marked here as on the card and the UI can scroll to the first match; it
    is optional because a document can be opened without one.

    `text_html` is escaped by `ui.highlight_and_linkify` before any <mark> or link
    is added, so
    a document can never inject markup into the page. Long documents are cut at
    `MAX_DOCUMENT_CHARS` and say so, rather than sending megabytes to the browser.
    """
    path = _resolve_document(corpus, source)
    text = read_document(path)
    shown = text[:MAX_DOCUMENT_CHARS]
    return {
        "corpus": corpus,
        "source": source,
        "chars": len(text),
        "shown_chars": len(shown),
        "truncated": len(shown) < len(text),
        "text_html": ui.highlight_and_linkify(shown, ui.query_terms(q)),
    }


class AskRequest(BaseModel):
    """Body of POST /api/ask. Only the knobs `retrieve()` takes are exposed.

    The refusal threshold is deliberately not a parameter: changing it changes
    what a refusal means, so it stays a reviewed config value (as in app.py).
    `language` only sets the language the answer is written in (None means
    config.DEFAULT_ANSWER_LANGUAGE); `ui_lang` sets the language of the refusal
    and grounding explanations generated here.
    """

    corpus: str = Field(min_length=1)
    question: str = Field(min_length=1, max_length=config.MAX_QUESTION_CHARS)
    mode: Literal["hybrid", "dense"] | None = None
    top_k: int | None = Field(default=None, ge=1, le=10)
    use_mmr: bool | None = None
    language: AnswerLang | None = None
    ui_lang: UiLang = "en"

    @field_validator("question")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        """Reject whitespace-only questions; there is nothing to retrieve on."""
        v = v.strip()
        if not v:
            raise ValueError("question must not be blank")
        return v


def _retrieve_step(req: AskRequest):
    """Retrieve for one request; return (out, retrieved, language).

    `out` is the response body every /api/ask variant returns. When retrieval
    failed or the gate refused, `out` is already complete and `retrieved` is
    None: there is nothing for the model to answer from. Shared by `ask` and
    `ask_stream` so the two cannot drift apart on what a refusal or an error is.
    """
    _require_corpus(req.corpus)
    store, bm25, embedder = load_resources(req.corpus)
    mode = req.mode or config.RETRIEVAL_MODE
    if bm25 is None:
        mode = "dense"
    top_k = req.top_k or min(config.TOP_K, 10)
    use_mmr = config.USE_MMR if req.use_mmr is None else req.use_mmr
    question = req.question
    language = req.language or config.DEFAULT_ANSWER_LANGUAGE

    out = {
        "question": question,
        "language": language,
        "settings": {"mode": mode, "top_k": top_k, "use_mmr": use_mmr},
        "answer": None,
        "provider": None,
        "leak_blocked": False,
        "refused": False,
        "refusal": None,
        "sources": [],
        "verification": None,
        "latency": {"retrieval_s": None, "answer_s": None},
        "error": None,
    }

    t0 = time.perf_counter()
    try:
        query_vec = embedder.embed([question])[0]
        retrieved = retrieve(
            question, store, embedder, top_k=top_k, bm25=bm25, mode=mode, use_mmr=use_mmr,
            query_vec=query_vec,
        )
    except IndexMismatchError as exc:  # the index needs re-ingesting, not a running backend
        out["latency"]["retrieval_s"] = round(time.perf_counter() - t0, 3)
        out["error"] = {"kind": "index", "message": "This corpus must be re-indexed.", "hint": str(exc)}
        return out, None, language
    except Exception:  # embedding backend down or misconfigured
        log.exception("retrieval failed")
        out["latency"]["retrieval_s"] = round(time.perf_counter() - t0, 3)
        out["error"] = {
            "kind": "embedding",
            "message": "Retrieval failed, so no passages were found.",
            "hint": ui.retrieval_error_hint(config.EMBED_PROVIDER, config.VECTOR_INDEX),
        }
        return out, None, language
    out["latency"]["retrieval_s"] = round(time.perf_counter() - t0, 3)

    # The gate's number (best dense cosine), logged for refusals too, as cli.py does.
    try:
        closest = store.search(query_vec, top_k if not retrieved else 1)
    except Exception:  # noqa: BLE001 - a remote index may fail here; the answer still stands
        closest = []
    best = closest[0].score if closest else None
    log_query(config.QUERY_LOG_PATH, question=question, corpus=req.corpus,
              n_retrieved=len(retrieved), top_score=best, refused=not retrieved)

    if not retrieved:
        out["refused"] = True
        out["refusal"] = {
            "best_score": None if best is None else round(float(best), 4),
            "threshold": config.SCORE_THRESHOLD,
            "explanation": ui.explain_refusal(best, config.SCORE_THRESHOLD, lang=req.ui_lang),
            "closest": _sources(closest, question, []),
        }
        return out, None, language
    return out, retrieved, language


def _llm_failed(out: dict, req: AskRequest, retrieved, exc: Exception, elapsed: float) -> dict:
    """Fill `out` for a generation failure: the passages, and a hint naming the setting to fix."""
    log.warning("answer step failed: %s", exc)
    out["latency"]["answer_s"] = round(elapsed, 3)
    out["sources"] = _sources(retrieved, req.question, [])
    out["error"] = {
        "kind": "llm",
        "message": "No language model could be reached.",
        "hint": ui.llm_error_hint(str(exc), config.LLM_PROVIDER),
    }
    return out


def _answered(out: dict, req: AskRequest, retrieved, answer, elapsed: float) -> dict:
    """Fill `out` with a finished answer, its sources and its verification report.

    Verification is offline code, so the callers run this outside their
    provider-failure handling: a failure here is a bug to surface, not a
    provider outage to explain with an API-key hint.

    `provider` names the model that wrote the text, which fallback can make
    differ from the configured one. When the output check replaced the model's
    text with the refusal (`leak_blocked`), there is nothing to verify and no
    passage was used, so the response carries the flag and no verification:
    a "verified" badge on a withheld answer would be false.
    """
    text = answer.text
    out["latency"]["answer_s"] = round(elapsed, 3)
    out["provider"] = answer.provider
    if answer.leak_blocked:
        out["leak_blocked"] = True
        out["answer"] = text
        out["sources"] = _sources(retrieved, req.question, [])
        return out
    report = verify_answer(text, retrieved, min_grounding=config.VERIFY_MIN_GROUNDING)
    declined = ui.answer_declined(text, report)
    out["answer"] = text
    out["sources"] = _sources(retrieved, req.question, extract_citations(text))
    out["verification"] = {
        "ok": report.ok,
        "strict_ok": report.strict_ok,
        # The badge both UIs show, decided once here: verified, partial, issues or declined.
        "status": ui.verification_status(report.ok, report.strict_ok, declined),
        "grounding_score": round(report.grounding_score, 4),
        "min_grounding": config.VERIFY_MIN_GROUNDING,
        "valid_citations": report.valid_citations,
        "invalid_citations": report.invalid_citations,
        "uncited_sentences": report.uncited_sentences,
        # A figure absent from the cited passages makes `ok` False on its own,
        # so the reader must see it; negations gate strict_ok only.
        "unsupported_numbers": report.unsupported_numbers,
        "negation_mismatches": report.negation_mismatches,
        "explanation": ui.explain_grounding(
            report.grounding_score, config.VERIFY_MIN_GROUNDING, report.ok, lang=req.ui_lang,
            unsupported_numbers=report.unsupported_numbers,
            uncited=len(report.uncited_sentences), negated=len(report.negation_mismatches),
            declined=declined,
        ),
        # null unless NLI_CHECK is on; reported beside `ok`, never changing it.
        "nli": nli_summary(text, retrieved),
    }
    return out


_clock = time.monotonic  # its own name, so a test can move it without touching asyncio's clock
_rate_hits: dict[str, deque] = {}
_rate_lock = threading.Lock()  # sync dependencies run in a thread pool


def rate_limit(request: Request) -> None:
    """429 once a client IP made ASK_RATE_LIMIT_PER_MINUTE asks in the last 60 s; off at 0.

    A sliding window per IP; a rejected ask is not counted. Idle IPs are dropped
    whenever a new one arrives, so the store holds only the last minute's
    callers. Behind a proxy that hides client IPs every caller shares one
    bucket, which still caps the spend on the LLM keys.
    """
    ip = request.client.host if request.client else "unknown"
    with _rate_lock:
        ok = allow(_rate_hits, ip, config.ASK_RATE_LIMIT_PER_MINUTE, _clock())
    if not ok:
        raise HTTPException(429, "rate limit exceeded; try again in a minute")


_ASK_GUARDS = [Depends(rate_limit), Depends(require_api_key)]  # wrong-key guesses count too


@app.post("/api/ask", dependencies=_ASK_GUARDS)
def ask(req: AskRequest) -> dict:
    """Retrieve, answer and verify one question, mirroring app.py's `run_question`.

    Retrieval and generation are timed separately because they fail and slow
    down for different reasons. On refusal the closest passages come from a plain
    dense search so the user sees what was found and how far below the threshold
    it was. Hybrid falls back to dense when the corpus has no BM25 index, which is
    the only mode app.py would offer for it.
    """
    out, retrieved, language = _retrieve_step(req)
    if retrieved is None:
        return out
    t1 = time.perf_counter()
    try:
        answer = answer_question(req.question, retrieved, language=language)
    except Exception as exc:  # LLMError or any provider failure: still show the passages
        return _llm_failed(out, req, retrieved, exc, time.perf_counter() - t1)
    return _answered(out, req, retrieved, answer, time.perf_counter() - t1)


def _sse(event: str, data) -> str:
    """One server-sent event: a named event with a single-line JSON payload."""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.post("/api/ask/stream", dependencies=_ASK_GUARDS)
def ask_stream(req: AskRequest) -> StreamingResponse:
    """Same as /api/ask, delivered as server-sent events while the model writes.

    Events, in order:
    - `sources`: the retrieved passages (none cited yet), so the reader can
      start reading them before the answer exists; skipped on refusal or error;
    - `delta` (zero or more): `{"text": ...}`, raw model text as it arrives;
    - `done`: exactly the body /api/ask would have returned for this request.

    The deltas are for display only. Citations are normalised and the answer is
    verified once, on the complete text, so `done` carries the same answer, the
    same verification and the same sources as the non-streamed endpoint; a
    client should replace what it streamed with `done.answer`. Validation (422)
    and an unknown corpus (404) fail before the stream starts, as for /api/ask.
    """
    _require_corpus(req.corpus)

    def events():
        out, retrieved, language = _retrieve_step(req)
        if retrieved is None:
            yield _sse("done", out)
            return
        yield _sse("sources", _sources(retrieved, req.question, []))
        t1 = time.perf_counter()
        answer = None
        try:
            for kind, value in stream_answer(req.question, retrieved, language=language):
                if kind == "delta":
                    yield _sse("delta", {"text": value})
                else:
                    answer = value
        except Exception as exc:  # LLMError or any provider failure: still show the passages
            yield _sse("done", _llm_failed(out, req, retrieved, exc, time.perf_counter() - t1))
            return
        yield _sse("done", _answered(out, req, retrieved, answer, time.perf_counter() - t1))

    # no-cache and X-Accel-Buffering stop a reverse proxy from holding the
    # events back until the response is complete, which would undo the stream.
    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# Single-process production mode: serve the built React app from "/". Mounted
# last so every /api route above takes precedence over the static files.
if WEB_DIST.is_dir():
    app.mount("/", StaticFiles(directory=WEB_DIST, html=True), name="web")
