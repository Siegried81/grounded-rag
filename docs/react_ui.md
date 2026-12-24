# React UI and API

`api/main.py` runs the same pipeline as the Streamlit app and returns JSON. `web/` is a
Vite + React 19 page that calls it. Both UIs read the same `.env` and indexes.

## Run it

You need the Python venv, Node 20.19+ or 22.12+, and one built index
(`python cli.py ingest --corpus ai_act_sections`).

**Development**, two terminals, then http://localhost:5180:

```bash
.venv/bin/python -m uvicorn api.main:app --port 8002 --reload   # Windows: .venv/Scripts/python
cd web && npm install && npm run dev
```

**One process**, on http://localhost:8002:

```bash
cd web && npm install && npm run build && cd ..
.venv/bin/python -m uvicorn api.main:app --port 8002
```

The API serves `web/dist` when it exists at start-up. For Docker, see
[`docker.md`](docker.md).

## Before opening it to a network

Every question spends LLM quota. Two guards, both off by default:

- `ASK_RATE_LIMIT_PER_MINUTE`: questions per IP per minute, then 429. Behind a proxy, start
  uvicorn with `--proxy-headers`, or every caller shares one count.
- `RAG_API_KEY`: every route except `/api/health` then needs an `X-API-Key` header, or
  answers 401. The React UI sends no key, since a key in a web page is public, so it stops
  working. Use this for scripts only, and put a login in front of a public UI.

## Routes

| Method | Path | Returns |
|---|---|---|
| GET | `/api/health` | `{"status": "ok"}` |
| GET | `/api/config[?corpus=NAME][&ui_lang=en\|fr]` | providers, models, thresholds, languages, pipeline steps and limitations. Never a key, only `llm_key_configured` |
| GET | `/api/corpora[?ui_lang=en\|fr]` | indexed corpora with their label, counts, files, modes and example questions |
| GET | `/api/document?corpus=NAME&source=FILE[&q=QUESTION]` | one document in full, with the words of `q` marked |
| POST | `/api/ask` | the answer, below |
| POST | `/api/ask/stream` | the same, as server-sent events |

`source` is looked up in the list of indexed files, never joined to a path, so `../.env`
is a 404. Documents over 400,000 characters are cut, with `truncated: true`.

### `POST /api/ask`

Body: `{corpus, question, mode?, top_k?, use_mmr?, language?, ui_lang?}`. `language` is the
language of the answer (`auto`, `en`, `fr`, `nl`), `ui_lang` that of the explanations.

| Field | Content |
|---|---|
| `question`, `language`, `settings` | the request as the server understood it |
| `answer` | text with `[S#]` markers, or `null` |
| `provider` | who wrote the answer; can differ from the configured one after a fallback |
| `leak_blocked` | `true` when the answer repeated the system prompt and was replaced by the refusal |
| `refused`, `refusal` | the gate refused: `{best_score, threshold, explanation, closest[]}` |
| `sources[]` | `{sid, source, page, location, score, score_source, excerpt, excerpt_html, cited}` |
| `verification` | see below, `null` when nothing was verified |
| `latency` | `{retrieval_s, answer_s}` |
| `error` | `null`, or `{kind, message, hint}` |

`score` is always the dense cosine. `score_source` is `dense`, `bm25` or `both`.
`excerpt_html` is escaped by the server; only `<mark>` and http(s) links are added.

**`verification`**: `{ok, strict_ok, status, grounding_score, min_grounding,
valid_citations, invalid_citations, uncited_sentences, unsupported_numbers,
negation_mismatches, explanation, nli}`. `status` is the badge: `verified`, `partial`,
`issues` or `declined` ([what each means](decisions.md#2026-11-29-the-verification-badges-updated-2026-12-24)).
`nli` is `null` unless `NLI_CHECK=true`, and never changes `ok`.

**`error.kind`**, returned with HTTP 200:

- `embedding`: retrieval failed. The hint names the embedder, and the vector index when it
  is a remote one.
- `index`: the corpus was indexed with another embedding model. Run `ingest` again.
- `llm`: no model answered. The passages are still in `sources`.

Invalid input is a 422, an unknown corpus a 404.

### `POST /api/ask/stream`

Events: `sources`, then `delta` (raw text, for display only), then `done`, whose data is
the full `/api/ask` response. A refusal or a retrieval error is a single `done`. If the
provider fails after some text was shown, `done` carries an `llm` error: another provider
does not take over mid-answer.

## The page

- **Header:** active settings, interface language, answer language.
- **Sidebar:** corpus, retrieval settings, the refusal threshold (read-only, since changing
  it changes what a refusal means), example questions.
- **Answer:** badge, explanation, uncited claims. `[S#]` chips scroll to their source, and a
  citation to no source is struck through in red.
- **Source cards:** file, page, score, excerpt. The filename opens the whole document at the
  first match.
- **While streaming:** the passages, then plain text. Chips and the badge come once the
  answer is complete.

Interface texts are in `web/src/i18n.js`. `web/src/markdown.jsx` renders bold and code only,
as text and never as HTML.

## Tests

`tests/test_api.py` and `tests/test_streaming.py` cover the API with a fake index and LLM.
The React side has no test runner and is checked by hand.
