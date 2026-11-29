# React UI

A second front end, next to the Streamlit app (`app.py`). It has two parts:

- `api/main.py`: a FastAPI server that runs the same pipeline as `app.py`
  (`retrieve` -> `answer_question` -> `verify_answer`, the same per-corpus caching
  and the same explanations from `rag/ui_helpers.py`) and returns JSON.
- `web/`: a Vite + React 19 single page (plain CSS, no UI kit) that calls that API.

Both UIs read the same `.env` and indexes and run the same pipeline, so a
question gets the same passages, answer and verification in either. They differ
in what surrounds that: the React app has an interface-language toggle (EN / FR)
separate from the answer language; the Streamlit app has no such setting, so its example
questions and the refusal and grounding explanations follow the answer language
(French when "Français" is picked, English otherwise), and its headings and
buttons stay in English. Both show the AI disclosure, the provider that wrote
each answer, and a notice when the output check withheld an answer.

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
`npm` comes from nvm, which only loads in an interactive shell: `which npm`
should point under `~/.nvm`.

## Production (one process)

```bash
cd web && npm install && npm run build && cd ..   # writes web/dist
.venv/bin/python -m uvicorn api.main:app --host 0.0.0.0 --port 8002
```

When `web/dist` exists at startup, the API serves the built UI from `/`, so
http://localhost:8002 is the whole app. `/api/*` routes always take precedence.
Rebuild and restart after changing anything in `web/src`.

With Docker: build the UI on the host first (the image has no Node toolchain),
then `docker compose --profile api up --build` and open http://localhost:8002.

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | Liveness check (`{"status": "ok"}`). |
| GET | `/api/config[?corpus=NAME][&ui_lang=en\|fr]` | Badges (LLM provider and model, embedding provider, default retrieval mode, `reranker` model or `null`, refusal threshold, grounding bar), `llm_key_configured` (a boolean only, never a key), pipeline steps, limitations and the selectable answer `languages`. |
| GET | `/api/corpora[?ui_lang=en\|fr]` | Indexed corpora with a display `label` (the folder `name` stays the value to send back), documents, chunks, PDF pages, detected languages, file list, available modes and 4 example questions (`examples_by_language`). |
| GET | `/api/document?corpus=NAME&source=FILE[&q=QUESTION]` | One cited document in full, so a citation can be read in context: `{corpus, source, chars, shown_chars, truncated, text_html}`. `q` only decides which words are marked. |
| POST | `/api/ask` | `{corpus, question, mode?, top_k?, use_mmr?, language?, ui_lang?}` -> answer, refusal, sources, verification, latency and error. |
| POST | `/api/ask/stream` | Same body; `text/event-stream` of `sources` (passages, none cited yet), `delta` (`{text}`, raw model text) and a final `done` whose data is exactly the `/api/ask` response. |

`ui_lang` (`en` / `fr`, default `en`) selects the language of the text the API
*generates itself*: the refusal and grounding explanations, the pipeline steps and
the limitations. `language` on `/api/ask` is a different setting: it is the
language the **model** writes the answer in (`auto` / `en` / `fr` / `nl`, default
`config.DEFAULT_ANSWER_LANGUAGE`). They are deliberately separate, because reading
the interface in French does not mean wanting French answers about English
documents (see the phrasing results in the deep dive, §8.4).

`/api/config` and `/api/corpora` work without any LLM key or a running Ollama:
they load the indexes but never embed or call a model. `/api/document` needs no
model either.

`source` is matched against the corpus's indexed file list
(`rag.ingest.document_paths`) instead of being joined onto a path, so a crafted
name (`../.env`, an absolute path, a file of another corpus, a README or a
subfolder the indexer skips) returns 404 rather than a file. Documents longer
than `MAX_DOCUMENT_CHARS` (400,000) come back cut, with `truncated: true`.

`POST /api/ask` response fields:

- `question`, `language` and `settings` (`{mode, top_k, use_mmr}`): the request as
  the server resolved it, so a stored response says which settings produced it
  rather than which ones the client meant to send.
- `answer`: the LLM text with inline `[S#]` markers, or `null`.
- `provider`: the provider that wrote `answer` (`groq`, `openrouter`, `ollama`, ...),
  or `null`. With `LLM_FALLBACK` on it can differ from the configured
  `llm_provider`, so the UIs show it next to the answer.
- `leak_blocked`: `true` when the output check found the model repeating the
  assistant's own instructions and replaced the answer with the refusal text.
  `verification` is then `null`, the sources are listed uncited, and the UIs
  show a notice instead of a "verified" badge.
- `refused` and `refusal`: `{best_score, threshold, explanation, closest[]}`. The
  gate is the dense cosine threshold from `SCORE_THRESHOLD`; it is not a request
  parameter because changing it changes what a refusal means.
- `sources[]`: `{sid, source, page, location, score, score_source, excerpt, excerpt_html, cited}`.
  `score` is the dense cosine; `score_source` is `dense`, `bm25` or `both`, the
  channel that found the passage. A `bm25` passage can have a low cosine.
  `excerpt_html` is HTML-escaped server-side and only adds `<mark>` tags and
  `<a>` links on bare `http(s)` URLs (`target="_blank" rel="noopener noreferrer"`).
- `verification`: `{ok, strict_ok, status, grounding_score, min_grounding,
  valid_citations, invalid_citations, uncited_sentences, unsupported_numbers,
  negation_mismatches, explanation, nli}`. `status` is the badge both UIs show:
  `verified` (`strict_ok`), `partial` (`ok`, but an uncited claim or a negation
  the passages do not carry was left unchecked) or `issues` (not `ok`). `unsupported_numbers` alone can make `ok` false with the
  grounding bar cleared; the explanation then names them. Verification runs
  outside the LLM error handling: a failure there is a bug to surface, not a
  provider outage. `nli` is `null` unless `NLI_CHECK=true`; then it is `{model,
  error, entailed_fraction, checked, contradicted[], sentences[]}` with, per cited
  sentence, `{sentence, cited, label, entailment, contradiction, best_source}`. It
  is reported beside `ok` and never changes it.
- `latency`: `{retrieval_s, answer_s}`.
- `error`: `null`, or `{kind: "embedding" | "llm" | "index", message, hint}`.
  `embedding` covers any failure of retrieval itself; with `VECTOR_INDEX=qdrant`
  or `azure_search` its hint also names the vector index as a possible cause.
  `index` means the corpus was indexed with another embedding model than the
  configured one (`IndexMismatchError`): re-run `ingest`. These failures return
  HTTP 200 with the passages still included (none for `index`), as in the
  Streamlit app. Invalid input returns 422, and an unknown corpus returns 404.

`POST /api/ask/stream` returns the same thing as server-sent events. Retrieval,
the refusal gate and every error path are shared with `/api/ask`, so a refusal or
a retrieval error is a single `done` event; 422 and 404 are plain JSON errors sent
before any event. The `delta` events are the model's raw text, for display only:
citations are normalised and the answer verified once it is complete, so the
`done` payload (answer, sources, verification) is what `/api/ask` returns for
the same request, and the client replaces what it streamed with it. A failure
after some text was streamed ends with `done` carrying an `llm` error and the
passages. `GET /api/config` reports `stream_answers` (`STREAM_ANSWERS`, default
`true`); the UI uses the streamed endpoint only when it is set.

## What the page shows

- A header with the cite-or-refuse rule and badges for the configuration (an
  amber badge when no LLM key is set), plus two language controls: an interface
  toggle (EN / FR) and an "Answer in" select (auto / English / French / Dutch).
  Every interface string lives in `web/src/i18n.js`, keyed by the same id in both
  languages, so components hold no display text; the chosen interface language is
  remembered in `localStorage` and sent as `ui_lang` so the explanations the API
  generates match. `web/src/markdown.jsx` renders the inline Markdown subset
  (`**bold**`, `` `code` ``) those strings and the model's answers may use.
- A sidebar with the corpus selector and stats, the retrieval settings (mode,
  top_k, MMR), the read-only refusal threshold, About / How it works,
  Limitations, and Clear conversation. On narrow screens it becomes a drawer.
- An empty state with clickable example questions taken from the corpus eval set.
  The shipped corpora are English, so the French examples carry a note saying
  that questions asked in English work best (retrieval is weaker across
  languages, deep dive 8.5).
- The chat thread. Answers show `[S#]` chips: click one to scroll to its source
  card and highlight it. A citation to a source that does not exist is struck
  through in red.
- Source cards that are always visible, with file, page, score, a highlighted
  excerpt, and an accent on the cited ones. The filename is a link: it opens the
  whole document in a dialog, scrolled to the first highlighted match, because an
  excerpt is a window around the match and is not enough to check what a citation
  actually says. Escape closes it. The Streamlit app offers the same document
  behind an "Open ... in full" panel under each source.
- Bare `http(s)` URLs in a passage or a document are clickable. Only those two
  schemes are linked, so a passage cannot hand the reader a `javascript:` target.
- A verification badge (verified, partly verified or issues found) with its
  explanation, invalid citations and uncited claims,
  and, when the NLI check is on, the share of cited sentences entailed by their
  passage with the ones that are not (the badge stays the lexical verdict).
- A refusal panel with the best score against the threshold and the closest passages.
- While the answer is being written: the passages, then the text so far with a
  caret, as plain text (citation chips, sources' "cited" accents and the
  verification badge appear once it is complete, because a marker can be split
  across two pieces of the stream).
- An error banner with the actionable hint, latency chips and a loading state.
  A request that exceeds the client-side timeout is aborted and reported in the
  same banner, so a stalled provider never leaves the page spinning.
- An AI disclosure footer, always visible: answers are generated by a model from
  the indexed documents and can be wrong; check the cited sources.
- Light and dark themes (`prefers-color-scheme`), visible focus rings, labelled
  controls, and reduced motion when the OS asks for it.

## Tests

`tests/test_api.py` drives the API with FastAPI's `TestClient`.
The index, embedder and LLM are replaced by fakes, so it makes no network calls
and needs no key. `tests/test_streaming.py` covers `/api/ask/stream` the same
way. Both are part of the offline suite (`python -m pytest -q`).

The React side has no test runner: `web/src` is covered only by the API contract
above and by hand. `markdown.jsx` is the one place that would matter most, and it
is written to be safe by construction (every part is emitted as a React text
node, never as raw HTML) rather than proven so by a test.
