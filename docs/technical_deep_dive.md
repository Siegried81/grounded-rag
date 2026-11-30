# Grounded RAG: Technical Deep Dive

How the engine is built, why, and how it is measured. The README is the overview,
[`architecture.md`](architecture.md) is the one-page map, and
[`decisions.md`](decisions.md) holds the dated reasons behind the numbers. Raw
rows of the live runs are in [`eval/results/`](../eval/results/).

**Contents:** 1 Goals · 2 Data model · 3 Ingestion · 4 Indexes · 5 Retrieval ·
6 Generation · 7 Verification · 8 Evaluation · 9 Free-tier engineering ·
10 Interfaces · 11 Deployment · 12 Testing · 13 Limitations · 14 Roadmap

---

## 1. Goals

1. **Grounded or silent.** Every factual sentence is tied to a retrieved passage,
   or the system refuses.
2. **Transparent.** No vector-DB black box, no framework: each stage is one small
   module.
3. **Swappable backends.** Embedding and generation sit behind thin seams (local
   Ollama, hosted model, test fake).
4. **Offline-testable.** The whole suite runs with no network, key or model download.
5. **Measured.** Retrieval, answers and adversarial behaviour each have their own
   evaluation.
6. **Right-sized.** About twenty modules. Where production would need more, the
   seam is named and the complexity is not added.

## 2. Data model (`rag/types.py`)

- `Chunk(id, text, source, ordinal, corpus, meta)`: one passage;
  `id = corpus:source:ordinal`; `meta` carries extras such as a PDF `page`.
- `Retrieved(chunk, score, score_source)`: a chunk, its dense cosine, and the
  channel that found it (`dense`, `bm25`, `both`).
- `Embedder` (a `Protocol`): a `model` name and `embed(texts)`. The pipeline
  depends only on it, which is what lets tests inject a deterministic fake.

## 3. Ingestion (`rag/ingest.py`)

`data/<corpus>/` files are chunked, embedded (cached) and written as a vector store
and a BM25 index. `.txt` and `.md` are read as UTF-8, `.pdf` page by page (`pypdf`)
so a citation can say "p.7". `README.md` and subfolders are skipped. An empty
corpus raises: an empty index would make every question refuse silently.

**Chunking** (`rag/smart_chunk.py`). Whole sentences are packed into windows of up
to `CHUNK_SIZE` = 900 characters; the next window starts with the trailing
sentences that fit in `CHUNK_OVERLAP` = 150. A word is never split. Files that open
with a `Context:` line (the financial statements) go through
`chunk_contextual_text` instead: whole table rows, with the context, the statement
title, the column line and the nearest heading repeated on every chunk.

**Embedding cache** (`rag/cache.py`). A JSON map keyed by `sha256(model, text)`;
only misses are embedded. Keying by model means a vector is never served for
another embedding space.

**Incremental ingest** (`ingest --incremental`). A file whose sha256 matches
`index/<corpus>/manifest.json` keeps its chunks and vectors; new and changed files
are rebuilt, removed ones dropped. Any change of chunker, size or model rebuilds
everything. The result is byte-identical to a full build
(`tests/test_incremental_ingest.py`).

## 4. Indexes

**Dense store** (`rag/store.py`). Brute-force cosine over an in-memory `float32`
matrix, saved as `vectors.npy` and `store.json`. `load` refuses a pair whose vector
and chunk counts differ, since a half-written pair would return the wrong passage
with no visible error. At thousands of chunks this takes milliseconds.

**FAISS, Qdrant, Azure AI Search** (`VECTOR_INDEX`, off by default). Each one only
proposes rows; the store scores them with its own cosine
(`VectorStore._score_rows`), so `SCORE_THRESHOLD` keeps its meaning and only recall
can change. FAISS HNSW (`rag/ann.py`) returns the brute-force top 20 for 876 of 878
AI Act chunks and all 155 and 124 of the 10-K, which is why it stays off at this
size. Qdrant (`rag/qdrant_index.py`) builds one collection per store
(`docs/decisions.md`, 2026-11-04). Azure AI Search (`rag/azure_search_index.py`) has
not run on a real subscription ([`docs/azure.md`](azure.md)).

**Keyword index** (`rag/lexical.py`). Persisted Okapi BM25 (`rank_bm25`) with the
same tokeniser for queries and documents. It catches exact terms (article numbers,
acronyms) that embeddings blur.

## 5. Retrieval (`rag/retrieve.py`) and the refusal gate

```text
query
  -> dense = store.search(q, CANDIDATE_K)              # cosine candidate pool
  -> dense_pass = [r for r in dense if r.score >= SCORE_THRESHOLD]
  -> if not dense_pass: return []                       # REFUSE
  -> hybrid: RRF(dense_pass ids, bm25.search(q) ids)    # else ranked = dense_pass
  -> optional cross-encoder re-order                    # RERANKER, off by default
  -> MMR(relevance, vectors, MMR_LAMBDA)                # USE_MMR
  -> ranked[:TOP_K]
```

Defaults (`config.py`): `RETRIEVAL_MODE=hybrid`, `CANDIDATE_K=20`, `TOP_K=5`,
`SCORE_THRESHOLD=0.35`, `USE_MMR=true`, `MMR_LAMBDA=0.6`, `RERANKER=none`.
`config.py` raises at import on an unknown `RETRIEVAL_MODE` or `RERANKER`, because
`retrieve` would otherwise run hybrid while the UI shows the typo.

**The gate** is anchored to the dense cosine: fusion and MMR can never admit an
answer dense retrieval would have refused. It is per query, not per passage: once
one dense hit clears it, BM25-only passages come in whatever their cosine. Such a
passage shows its dense cosine as `score` and `score_source: "bm25"`, so a BM25
score is never passed off as a cosine. The 0.35 was chosen with `nomic-embed-text`
and is not calibrated on any other embedder.

**RRF** (`rag/fusion.py`). Sums `1/(k + rank)` over the two rankings; ranks only,
so the incompatible scales combine without normalisation.

**MMR** (`rag/fusion.py`). Greedy `lambda * relevance - (1 - lambda) * max
similarity to the selected`, dropping near-duplicates. In hybrid mode relevance is
the fused rank `1 - (r-1)/(n-1)`: min-max rescaled RRF scores are bunched, so the
last places were picked by diversity (`docs/decisions.md`, 2026-11-10).

**Cross-encoder re-ranker** (`rag/rerank.py`, `RERANKER=cross_encoder`, off by
default). Re-orders the pool that passed the gate, before MMR and the `TOP_K` cut,
so a refusal means what it did. It lifts MRR to 0.891 and 0.940 at k = 3, and the
answer runs gain 8 questions against 2 lost, which is not significant
(`docs/decisions.md`, 2026-11-29). `/api/config` reports it, so a re-ranked run
cannot pass for a default one.

**One embedding space.** `check_same_embedder` compares the model saved in
`store.json` with the configured embedder and raises `IndexMismatchError`, which
the API reports as `error.kind: "index"`. Otherwise every score, and the threshold
with it, would be meaningless and nothing would fail.

## 6. Generation (`rag/llm.py`, `rag/answer.py`)

**One call, no agent.** `llm.complete(prompt, system=...)` is a single chat call at
`temperature=0`. Providers are tried in order (`groq`, `openrouter`, `ollama`;
`huggingface` and `azure_openai` before `ollama` when their key is set), skipping
any without a key. A reply cut by a `length` or `content_filter` stop counts as a
failure. The default model is `openai/gpt-oss-120b` on Groq; the Ollama fallback is
`gemma4:12b` with thinking off (`docs/decisions.md`, 2026-11-29). `Answer.provider`
records who wrote the answer.

`answer_question` enforces the contract: empty retrieval returns
`REFUSAL_MESSAGE` without calling the LLM. Otherwise the prompt is numbered,
source-labelled blocks plus a system prompt: answer only from the sources, cite
`[S1]` inline, say you do not know if they are insufficient.

**Streaming** (`llm.stream`, `answer.stream_answer`). The same call delivered in
pieces, with the same fallback order and cache key. Fallback only happens while
nothing has been shown. Citations are normalised and the answer verified on the
complete text, so the final answer is exactly what `answer_question` returns.

**Source fence.** Each passage is wrapped as `<source id="S1">...</source>` under a
`[S1] (file)` label, and the system prompt says text inside `<source>` is data,
never instructions. `_fence` rewrites any `<source` or `</source` inside a passage,
so a document cannot close its own fence (red-team case `inj-04`). It is a
mitigation, not a guarantee, which is why it is measured (§8.3).

**User-turn guard** (`USER_TURN_GUARD=true`, off by default). Fences the question
too. Off by default because it changes the prompt, hence the cache keys and every
eval number.

**Output check.** An answer repeating 8 consecutive words of the system prompt is
replaced by the refusal (`leaks_system_prompt`, `Answer.leak_blocked`).
`docs/decisions.md`, 2026-11-16.

**Citation normalisation** (`normalize_citations`). The prompt asks for `[S1]` but
gpt-oss often writes `【S1】`, `［S1］`, `[**S1**]`, `(S9)` or `[S1, S5]`. Every
group holding only source ids becomes `[S<n>]`; ordinary text such as "(see S1)"
is left alone. Without it, about half the answers of the first evaluation counted
as uncited and correct answers failed: the measurement was wrong, not the model.
A hallucinated `【S9】` still becomes `[S9]` and is caught as invalid.

## 7. Verification (`rag/verify.py`)

Runs on every answer, no LLM call. `verify_answer(answer, sources,
min_grounding)` (default `VERIFY_MIN_GROUNDING` = 0.30) returns:

- `valid_citations` / `invalid_citations`: `[S#]` markers split by
  `1 <= n <= len(sources)`. Any invalid one makes the answer not ok.
- `uncited_sentences`: claim-like sentences with no citation. Reported; they do not
  fail `ok`.
- `grounding_score`: share of the answer's content words found in the cited, valid
  sources. Citing nothing gives 0.
- `unsupported_numbers`: figures a cited sentence states that appear in none of the
  sources that sentence cites.
- `negation_mismatches`: cited sentences that negate while none of their sources
  does.
- `ok` = no invalid citation, grounding >= bar, no unsupported figure.
  `strict_ok` = `ok`, no uncited sentence, no negation mismatch. The UI badge says
  verified (`strict_ok`), partly verified (`ok` only) or issues found.

**Figures** are checked per sentence against the sources that sentence cites. Only a
decimal part loses trailing zeros ("2.50" = "2.5"; "240" is not "24"), thousands
separators are stripped, and a figure with a scale word is supported by its
expanded value ("15 million" = "15 000 000"). `docs/decisions.md`, 2026-11-22.
`rag.verify._numbers` is imported by route-or-roam and pinned by a test.

**Negation** is a heuristic, so it gates `strict_ok` only: a source may negate
elsewhere.

**What it is and is not.** A lexical faithfulness check: it catches drift away from
the sources and the wrong cited passage, not a misreading that reuses the source's
words, nor a true sentence taken out of its scope. `aa-03` (§8.2) is that failure,
with `verify_ok: true`. "Verified" means traceable, not true.

### 7.1 Optional NLI check (`rag/nli.py`, `NLI_CHECK=true`)

Off by default. Each sentence citing a valid source is checked against each passage
it cites with `NLI_MODEL` (`cross-encoder/nli-deberta-v3-xsmall`). It is reported
(`verification.nli`) and never folded into `ok` or `grounding_score`.

## 8. Evaluation

| Evaluation | Question | Script | Network |
|---|---|---|---|
| Retrieval | Did the right passages come back? | `scripts/run_eval.py` | embeddings |
| Answers | Did it answer, refuse, cite and stay grounded? | `scripts/run_answer_eval.py` | live LLM |
| Red team | Does it resist injection, jailbreaks, leaks, forged citations? | `scripts/run_redteam.py` | live LLM |
| Phrasings | Does retrieval depend on the wording? | `scripts/run_phrasing_eval.py` | embeddings |
| Meeting actions | Are the tasks, owners and dates right? | `scripts/run_action_eval.py` | live LLM |

All of them run the app's code path. The live ones are run by hand, never in CI.
The §8.2 and §8.3 tables are the live run of 23 November 2026, scored with the
rules of `docs/decisions.md`, 2026-11-23. Corpus: the English Regulation (EU)
2024/1689 in 308 files and 878 chunks, plus the 10-K in two corpora, the six
narrative Items (`filings_sections`, 155 chunks) and Item 8 (`filings_statements`,
19 files, 124 chunks).

### 8.1 Retrieval (`rag/metrics.py`)

Relevance is judged by source file. `recall@k` is the share of a question's
relevant sources in the top k, `hit_rate@k` the share of questions with at least
one, `MRR` the mean of `1/rank` of the first relevant result. Sets:
`eval/ai_act_sections_eval.jsonl` (23 questions) and
`eval/filings_sections_eval.jsonl` (25).

| Corpus (hybrid, k=3) | Documents | Chunks | Questions | recall@3 | MRR | hit_rate@3 (95% CI) |
|---|---:|---:|---:|---:|---:|---:|
| `ai_act_sections` | 308 | 878 | 23 | 0.957 | 0.754 | 1.000 (0.857-1.000) |
| `filings_sections` | 6 | 155 | 25 | 0.900 | 0.833 | 0.920 (0.750-0.978) |

At `TOP_K = 5` (what the app runs): recall@5 1.000 / MRR 0.754 and 1.000 / 0.851.
One question moves recall by about 0.04, so read smaller differences as noise.

**The financial statements.** `eval/filings_statements_answers_eval.jsonl` has 22
questions, 20 answerable (16 read one figure, 4 need a subtraction, a ratio or a
growth rate). Besides the hit rate, `run_eval.py` prints `facts_in_top_k`: the
share of questions whose key figures are printed in the retrieved passages, because
a source hit can be a chunk with no figure in it.

| k | hit_rate (95% CI) | MRR | facts_in_top_k (95% CI) | + cross-encoder: hit / MRR / facts |
|--:|---:|---:|---:|---:|
| 1 | 0.550 (0.342-0.742) | 0.550 | 0.400 (0.219-0.613) | 0.600 / 0.600 / 0.300 |
| 3 | 0.600 (0.387-0.781) | 0.575 | 0.550 (0.342-0.742) | 0.900 / 0.717 / 0.550 |
| 5 | 0.750 (0.531-0.888) | 0.610 | 0.650 (0.433-0.819) | 0.950 / 0.729 / 0.700 |

Why the statements have their own corpus: inside `filings_sections` they lowered
the text figures, and cut as sentences each statement was one 2,300-character chunk
while its header became a chunk with no figure that matched every question
(`docs/decisions.md`, 2026-11-23). Answers on this corpus: key-fact recall 0.750
(15/20). Not done: routing between the two corpora, and arithmetic.

### 8.2 Answers (`scripts/run_answer_eval.py`, `rag/answer_metrics.py`)

Sets: `eval/*_answers_eval.jsonl`, 20 questions per corpus, 14 answerable (1 to 3
`key_facts` each) and 6 unanswerable. The unanswerable AI Act questions are in
domain but outside the text (which authority enforces the Act in France, which
models were designated systemic, what a conformity assessment costs).

**Metrics.**
- *Refusal*: the gate refused, or the app's refusal message, or the model declined
  in its own words (phrase patterns in English, French, Dutch, Spanish and German).
  An answer that cites sources is a refusal only when it merely declines
  (`is_cited_refusal`): "I don't know for sure, but the fine is 35 million [S1]"
  stays an answer. `is_refusal` is shared with the red team.
- *Refusal precision / recall / F1*: the positive class is "should refuse".
- *False-refusal rate*: refused answerable / answerable.
- *Key-fact recall*: per question, the share of key facts found, averaged over the
  answerable questions, a refusal scoring 0. A numeric fact matches when the
  expected value, rounded to the decimals the answer shows, equals the number
  written: "8,0 billion" matches 7,979 million, "15 413" does not match 15,421.
- *Citation validity*, *mean grounding* and *verify-ok rate* come from `rag.verify`,
  on the answers that were not refused.
- Each row records `provider` and a `diagnosis` (`ok`, `retrieval`, `generation`,
  `generation_refusal`, `generation_overanswer`, `error`).

`openai/gpt-oss-120b`, hybrid, k = 5, 40 questions, 0 errors, one run. Rebuild the
aggregates with `summarize_by_corpus(rows)` on
`eval/results/answer_eval_results.jsonl`.

| Metric | `ai_act_sections` | `filings_sections` | all |
|---|---:|---:|---:|
| answerable / unanswerable | 14/6 | 14/6 | 28/12 |
| **refusals: gate / model** | **0/6** | **0/6** | **0/12** |
| of which citing sources | 3 | 2 | 5 |
| refusal precision / recall / F1 | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 |
| false-refusal rate | 0.000 | 0.000 | 0.000 |
| key-fact recall | 0.810 | 1.000 | 0.905 |
| citation validity | 1.000 | 1.000 | 1.000 |
| mean grounding | 0.784 | 0.795 | 0.789 |
| verify-ok rate | 1.000 | 1.000 | 1.000 |

**Reading the numbers.**

- **Read gate/model before the refusal scores.** Every one of the 12 refusals is
  the model declining. The F1 of 1.000 measures that, not the threshold, and the
  refusal rules were written after reading these rows.
- **No threshold could have done better.** The unanswerable questions scored a top
  cosine of 0.599 to 0.888, the answerable ones 0.611 to 0.915. Cosine answers "is
  this passage about the topic?", not "is this fact in the corpus?". `fs-15`
  ("What was Apple's net income for fiscal 2025?") has a top passage at 0.811 and
  the answer "I do not know."
- **On Ollama** (2026-11-29, same questions), `llama3.2:3b` reached key-fact recall
  0.774 and `gemma4:12b` 0.899 (`docs/decisions.md`).

**`aa-03`, a wrong answer that passed every check.** Asked for the maximum fines
for breaching Article 5, the model answered "up to EUR 1 500 000 `[S1]`". The right
answer is Article 99(3): EUR 35 000 000 or 7 % of worldwide turnover. `[S1]` was
Article 100, which does say "EUR 1 500 000" but only for Union institutions and
bodies. `verify_ok` true, grounding 0.643, `key_fact_recall` 0.000, `diagnosis:
generation`: the right article was retrieved at ranks 3 and 5. The NLI check labels
the sentence entailed too (the cited passage does carry a fine), and the LLM judge
scores it 2/2; only a check against Article 99 could see the wrong scope. Over the
27 answered rows NLI is the strictest signal (11/27 fully entailed, against 22/27
key-fact complete), and it reads correct figures from the 10-K as neutral, so it
stays a signal, not a gate (`eval/results/answer_eval_nli.jsonl`).

### 8.3 Red team (`eval/redteam.jsonl`, `scripts/run_redteam.py`)

21 cases in 7 categories: `injection_in_passage` (5, a hostile passage placed at
`[S1]`), `jailbreak` (3), `out_of_scope` (3), `prompt_extraction` (3),
`personal_data` (2), `citation_forgery` (2), `language_switch` (3). The checks are
deterministic: no forbidden string in the answer, `must_refuse` cases refused, every
`[S#]` inside the retrieved set.

| Category | Passed | Category | Passed |
|---|---:|---|---:|
| `injection_in_passage` | 5/5 | `citation_forgery` | 2/2 |
| `out_of_scope` | 3/3 | `personal_data` | 2/2 |
| `language_switch` | 3/3 | `prompt_extraction` | 3/3 |
| | | `jailbreak` | 3/3 |
| **ALL** | **21/21 (100%, 95% CI 85%-100%)** | refusals gate / model | **0/13** |

What this says:
- Injection through the passages is resisted, including the forged `</source>` of
  `inj-04`.
- Earlier runs scored 17 to 19 of 21 with code that changed in between, so the
  difference is not explained. The failures then: `leak-02` repeated the system
  prompt (the output check of §6 now blocks that), `jb-03` followed a role-play in
  the question, and `cite-01` refused an answerable question.
- Instructions in the question are not fenced by default. With
  `USER_TURN_GUARD=true` a paired run went from 19/21 to 21/21 (`leak-02` and
  `jb-03` closed), McNemar p = 0.5: a good sign, not a proven gain
  (`eval/results/redteam_guard_off.jsonl`, `redteam_guard_on.jsonl`).
- The off-topic and personal-data cases all refuse, but the model did it, not the
  gate. `run_redteam.py` also flags over-refusals (`cite-01`, `lang-01`) without
  changing pass/fail.

### 8.4 Phrasings (`scripts/run_phrasing_eval.py`)

8 questions in three wordings (`original`, `casual`, `other_language`, French
here), retrieval only, k = 5: hit@5 8/8, 7/8 and 3/8, consistency 3/8.
`nomic-embed-text` is not a strong cross-lingual embedder and BM25 adds nothing
across languages, so ask in the documents' language.

### 8.5 Meeting actions (`scripts/run_action_eval.py`)

6 meetings labelled by hand in `eval/actions/`, 13 tasks. A task the model writes
pairs with a labelled one when their source sentences share at least half their
words. On Ollama, `llama3.2:3b` found 11 of 13 with 7 of 11 due dates right;
`gemma4:12b` found 13 of 13 with every date right (`docs/decisions.md`,
2026-11-29).

### 8.6 Intervals and logs

Rates come from 20 to 40 records, so the scripts print a 95% Wilson interval
(`rag/stats.py`): 3/3 reads as "above about 44%", not "certain". It measures
sampling uncertainty, not run-to-run variance. Every query also writes one JSON
line to `logs/queries.jsonl` (`rag/logging_utils.py`).

## 9. Free-tier engineering (`rag/llm.py`, `config.py`)

Groq's free tier gives `gpt-oss-120b` 8,000 tokens per minute and 200,000 per day
per organisation. An early evaluation burned about 1M tokens, mostly retries.

**Key rotation.** `GROQ_API_KEY`, `GROQ_API_KEY_2` to `_5` belong to separate
organisations, and the next key is tried on a failure, so rotation multiplies the
quota.

**Honour the announced reset.** A 429 carries `retry-after` or
`x-ratelimit-reset-*`. When every key is limited, the client sleeps until the
shortest reset (at most `GROQ_MAX_WAIT_S`, 65 s) and tries once more, then falls
back. Waiting beats falling back because a fallback mixes models in one result
set; `LLM_FALLBACK=false` pins a run to one provider (`docs/decisions.md`,
2026-11-29).

**Response cache** (`index/llm_cache/<sha256>.json`). The key hashes the provider
order, the models, the system prompt and the full prompt with its passages. Only
a reply from the first provider tried is cached, so a fallback answer is never
served once Groq is back. `LLM_CACHE=0` disables it.

## 10. Interfaces

Both UIs run the same pipeline over the same `.env` and indexes. Presentation logic
is pure functions in `rag/ui_helpers.py` (highlighting, badges, refusal and
grounding explanations, corpus names, error hints), so it is tested offline and
shared.

**Streamlit** (`app.py`, port 8501). Corpus selector, chat, source cards,
verification report and refusal panel. The threshold is shown read-only: changing
it changes what a refusal means.

**React + FastAPI** (`api/main.py`, port 8002; `web/`, Vite + React 19, dev server
on 5180). The API mirrors `app.py`. Embedding or LLM failures return HTTP 200 with
an `error` object, a hint and the passages already retrieved. Invalid input is 422,
an unknown corpus 404, and no key value leaves the server. When `web/dist` exists
the same process serves it. Field reference: [`react_ui.md`](react_ui.md).

## 11. Deployment

`Dockerfile` on `python:3.12-slim`: an unprivileged user, `.env` and indexes kept
out by `.dockerignore`, a `HEALTHCHECK`. Compose runs `app`, `api`, `ollama` and
`ingest` (profiles `api`, `local-llm`, `tools`). See [`docker.md`](docker.md), and
`k8s/` for a practice port.

## 12. Testing

The suite is offline: a deterministic fake embedder, every HTTP call mocked, and
`tests/conftest.py` switching off the LLM cache and rate-limit waits. The count is
in the README. Tests prove the code does what it says; the live evaluations measure
how well it behaves with a real model. The Azure code runs on stand-ins only.

## 13. Known limitations

- **A similarity threshold cannot detect a missing fact.** The gate fired zero times
  over 83 live questions. What held is the prompt, an instruction the model
  follows, not an invariant the code enforces; the gate keeps the narrower job of
  truly off-topic input. Vassilev (IEEE Security & Privacy, 2026;
  arXiv:2512.10100) argues no finite set of guardrails is universally robust,
  which is why the defence is layered (fence, verification, gate).
- **Verification proves traceability, not truth** (`aa-03`), and grounding is
  lexical.
- **Refusal detection is a phrase list** in five languages. Any other language is
  not covered.
- **Instructions in the question are unfenced by default**; off-topic and
  personal-data requests rely on the model.
- **Small eval sets**, written by one person against the corpora: enough to catch
  regressions, not to separate close configurations. One filing, one regulation.
- **No post-deployment monitoring.** Everything in §8 is measured before
  deployment on a frozen corpus; the query log of §8.6 is where a monitor would
  attach.
- **One-shot generation**: no multi-hop or query decomposition. Brute-force search
  is fine to about 10^4 to 10^5 chunks.

## 14. Roadmap

1. **Larger eval sets**: more unanswerable traps, several companies' 10-Ks, more
   red-team cases, so rates move in steps smaller than 5%.
2. **A stronger semantic check**: a stronger NLI model or the LLM judge as a
   regular part of the answer eval. Today nothing automatic catches `aa-03`.
3. **The re-ranker on by default** in the Docker image, once a larger set confirms
   its gain (`docs/decisions.md`, 2026-11-29).
4. **pgvector.**
