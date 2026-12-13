# React UI and API

A second front end next to the Streamlit app (`app.py`), in two parts:

- `api/main.py`: a FastAPI server that runs the same pipeline as `app.py`
  (`retrieve` -> `answer_question` -> `verify_answer`, the same per-corpus caching
  and the same explanations from `rag/ui_helpers.py`) and returns JSON.
- `web/`: a Vite + React 19 single page (plain CSS, no UI kit) that calls that API.

Both UIs read the same `.env` and indexes, so a question gets the same passages,
answer and verification in either. The React app has an interface-language toggle
(EN / FR) separate from the answer language; Streamlit has none, so its examples and
explanations follow the answer language and its headings stay in English. Both show
the AI disclosure, the provider that wrote each answer, and a notice when the output
check withheld an answer.

## Prerequisites

- The Python venv with `requirements.txt` installed (it includes `fastapi` and
  `uvicorn`; `httpx`, which the API tests need, is in `requirements-dev.txt`).
- Node.js 20.19+ or 22.12+ (Vite 8) and npm, for the React app only.
- At least one built index (`python cli.py ingest --corpus ai_act_sections`).

## Development (two processes, hot reload)

From the repository root:

```bash
# 1. API on port 8002
.venv/bin/python -m uvicorn api.main:app --port 8002 --reload      # Linux / WSL / macOS
# .venv/Scripts/python -m uvicorn api.main:app --port 8002 --reload  # Windows

# 2. In another terminal: the React dev server on port 5180
cd web
npm install        # first time only
npm run dev
```

Open http://localhost:5180. Vite proxies every `/api` request to
`http://127.0.0.1:8002`, and the API also allows CORS from `localhost:5180`.

## Production (one process)

```bash
cd web && npm install && npm run build && cd ..   # writes web/dist
.venv/bin/python -m uvicorn api.main:app --host 0.0.0.0 --port 8002
```

When `web/dist` exists at startup, the API serves the built UI from `/`, so
http://localhost:8002 is the whole app. `/api/*` routes take precedence. Rebuild and
restart after changing anything in `web/src`.

With Docker: build the UI on the host first (the image has no Node toolchain), then
`docker compose --profile api up --build` and open http://localhost:8002.

Every ask spends LLM quota, so two guards sit on `/api/ask` and `/api/ask/stream`,
both off by default. `ASK_RATE_LIMIT_PER_MINUTE` caps asks per client IP over a
sliding minute (429 past it). `RAG_API_KEY` makes callers send `X-API-Key` (401
without it). The bundled UI sends no key, because a key in a browser bundle is
public: set it for an API-only deploy, and put a login at the reverse proxy when
the UI itself goes public. Behind a proxy that hides client IPs (uvicorn without
`--proxy-headers`), every caller shares one bucket.

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | Liveness check (`{"status": "ok"}`). |
| GET | `/api/config[?corpus=NAME][&ui_lang=en\|fr]` | Badges (LLM provider and model, embedding provider, default retrieval mode, `reranker` model or `null`, refusal threshold, grounding bar), `llm_key_configured` (a boolean only, never a key), `stream_answers`, pipeline steps, limitations and the selectable answer `languages`. |
| GET | `/api/corpora[?ui_lang=en\|fr]` | Indexed corpora with a display `label` (the folder `name` stays the value to send back), documents, chunks, PDF pages, detected languages, file list, available modes and 6 example questions (`examples_by_language`). |
| GET | `/api/document?corpus=NAME&source=FILE[&q=QUESTION]` | One cited document in full, so a citation can be read in context: `{corpus, source, chars, shown_chars, truncated, text_html}`. `q` only decides which words are marked. |
| POST | `/api/ask` | `{corpus, question, mode?, top_k?, use_mmr?, language?, ui_lang?}` -> answer, refusal, sources, verification, latency and error. |
| POST | `/api/ask/stream` | Same body; `text/event-stream` of `sources` (passages, none cited yet), `delta` (`{text}`, raw model text) and a final `done` whose data is exactly the `/api/ask` response. |

`/api/config`, `/api/corpora` and `/api/document` need no LLM key and no running
Ollama: they load the indexes but never embed or call a model.

`ui_lang` (`en` / `fr`, default `en`) selects the language of the text the API
generates itself: refusal and grounding explanations, pipeline steps, limitations.
`language` on `/api/ask` is separate: the language the model writes the answer in
(`auto` / `en` / `fr` / `nl`, default `config.DEFAULT_ANSWER_LANGUAGE`). Reading the
interface in French does not mean wanting French answers about English documents
(see the phrasing results in the deep dive, §8.4).

`source` is matched against the corpus's indexed file list
(`rag.ingest.document_paths`) instead of being joined onto a path, so a crafted
name (`../.env`, an absolute path, a file of another corpus, a README or a
subfolder the indexer skips) returns 404 rather than a file. Documents longer than
`MAX_DOCUMENT_CHARS` (400,000) come back cut, with `truncated: true`.

`POST /api/ask` response fields:

- `question`, `language` and `settings` (`{mode, top_k, use_mmr}`): the request as
  the server resolved it, so a stored response says which settings produced it.
- `answer`: the LLM text with inline `[S#]` markers, or `null`.
- `provider`: the provider that wrote `answer` (`groq`, `openrouter`, `ollama`, ...),
  or `null`. With `LLM_FALLBACK` on it can differ from the configured
  `llm_provider`.
- `leak_blocked`: `true` when the output check found the model repeating the
  assistant's own instructions and replaced the answer with the refusal text.
  `verification` is then `null`, the sources are listed uncited, and the UIs show a
  notice instead of a "verified" badge.
- `refused` and `refusal`: `{best_score, threshold, explanation, closest[]}`. The
  gate is the dense cosine threshold from `SCORE_THRESHOLD`; it is not a request
  parameter because changing it changes what a refusal means.
- `sources[]`: `{sid, source, page, location, score, score_source, excerpt,
  excerpt_html, cited}`. `score` is the dense cosine; `score_source` is `dense`,
  `bm25` or `both`, the channel that found the passage. A `bm25` passage can have a
  low cosine. `excerpt_html` is HTML-escaped server-side and only adds `<mark>` tags
  and `<a>` links on bare `http(s)` URLs (`target="_blank" rel="noopener
  noreferrer"`).
- `verification`: `{ok, strict_ok, status, grounding_score, min_grounding,
  valid_citations, invalid_citations, uncited_sentences, unsupported_numbers,
  negation_mismatches, explanation, nli}`. `status` is the badge both UIs show:
  `verified` (`strict_ok`), `partial` (`ok`, but an uncited claim or a negation the
  passages do not carry was left unchecked) or `issues` (not `ok`).
  `unsupported_numbers` alone can make `ok` false with the grounding bar cleared; the
  explanation then names them. Verification runs outside the LLM error handling: a
  failure there is a bug to surface, not a provider outage. `nli` is `null` unless
  `NLI_CHECK=true`; then it is `{model, error, entailed_fraction, checked,
  contradicted[], sentences[]}` with, per cited sentence, `{sentence, cited, label,
  entailment, contradiction, best_source}`. It never changes `ok`.
- `latency`: `{retrieval_s, answer_s}`.
- `error`: `null`, or `{kind: "embedding" | "llm" | "index", message, hint}`.
  `embedding` covers any failure of retrieval itself; with `VECTOR_INDEX=qdrant` or
  `azure_search` its hint also names the vector index as a possible cause. `index`
  means the corpus was indexed with another embedding model than the configured one
  (`IndexMismatchError`): re-run `ingest`. These failures return HTTP 200, as in
  the Streamlit app. Only an `llm` error keeps the retrieved passages; `embedding`
  and `index` come with an empty `sources` list, since retrieval itself failed.
  Invalid input returns 422, and an unknown corpus returns 404.

`POST /api/ask/stream` returns the same thing as server-sent events. Retrieval, the
refusal gate and every error path are shared with `/api/ask`, so a refusal or a
retrieval error is a single `done` event; 422 and 404 are plain JSON errors sent
before any event. The `delta` events are the model's raw text, for display only:
citations are normalised and the answer verified once it is complete, so the `done`
payload is what `/api/ask` returns for the same request, and the client replaces
what it streamed with it. One exception: a provider failing after some text was
streamed ends with `done` carrying an `llm` error and the passages, with no switch
to the next provider (the reader has already seen the first one's words), where
`/api/ask`, with `LLM_FALLBACK` on, would return the next provider's answer. The UI
uses the streamed endpoint only when `stream_answers` (`STREAM_ANSWERS`, default
`true`) is set.

## What the page shows

- A header with configuration badges (amber when no LLM key is set), an interface
  toggle (EN / FR) and an "Answer in" select (auto / English / French / Dutch). Every
  interface string lives in `web/src/i18n.js`; the chosen language is kept in
  `localStorage` and sent as `ui_lang`. `web/src/markdown.jsx` renders the inline
  Markdown subset (`**bold**`, `` `code` ``) those strings and the answers may use.
- A sidebar with the corpus selector and stats, the retrieval settings (mode, top_k,
  MMR) and the read-only refusal threshold. Clickable example questions come from the
  corpus eval set; the French ones carry a note that English questions work best on
  the English corpora.
- The chat thread. `[S#]` chips scroll to and highlight their source card. A citation
  to a source that does not exist is struck through in red.
- Source cards, always visible, with file, page, score and a highlighted excerpt. The
  filename opens the whole document in a dialog, scrolled to the first match, because
  an excerpt is only a window around it. Streamlit offers the same behind an "Open
  ... in full" panel under each source. Only bare `http(s)` URLs are made clickable,
  so a passage cannot hand the reader a `javascript:` target.
- A verification badge (verified, partly verified, issues found, or declined for a
  refusal the model wrote) with its
  explanation, invalid citations and uncited claims and, when the NLI check is on,
  the share of cited sentences entailed by their passage (the badge stays the lexical
  verdict). A refusal panel shows the best score against the threshold and the
  closest passages.
- While the answer is written: the passages, then the text so far as plain text.
  Chips, "cited" accents and the badge appear once it is complete, because a marker
  can be split across two pieces of the stream.
- An error banner with the hint, latency chips and a loading state. A request that
  exceeds the client-side timeout is aborted and reported there, so a stalled
  provider never leaves the page spinning.
- An AI disclosure footer, light and dark themes, visible focus rings and reduced
  motion when the OS asks for it.

## Tests

`tests/test_api.py` drives the API with FastAPI's `TestClient`, and
`tests/test_streaming.py` covers `/api/ask/stream` the same way. The index,
embedder and LLM are replaced by fakes: no network, no key. Both are part of the
offline suite (`python -m pytest -q`).

The React side has no test runner: `web/src` is covered by the API contract above and
by hand. `markdown.jsx` is the one place where that matters most, so it is safe by
construction: every part is emitted as a React text node, never as raw HTML.
