# Technical deep dive

How the engine is built and measured. The result tables are in the
[README](../README.md#results), the reasons in [`decisions.md`](decisions.md), the raw
rows in [`eval/results/`](../eval/results/).

**Contents:** 1 Principles · 2 Data model · 3 Ingestion · 4 Indexes · 5 Retrieval ·
6 Generation · 7 Verification · 8 Evaluation · 9 Free tier · 10 Interfaces and tests ·
11 Limitations · 12 Roadmap

## 1. Principles

Every factual sentence is tied to a retrieved passage, or the system refuses. No
framework: each stage is one small module in `rag/`, and the embedder and the LLM sit
behind thin seams, so tests can replace them.

## 2. Data model (`rag/types.py`)

- `Chunk(id, text, source, ordinal, corpus, meta)`: one passage, with
  `id = corpus:source:ordinal`. `meta` carries extras such as a PDF `page`.
- `Retrieved(chunk, score, score_source)`: a chunk, its dense cosine, and the channel
  that found it (`dense`, `bm25`, `both`).
- `Embedder`: a `model` name and `embed(texts)`.

## 3. Ingestion (`rag/ingest.py`)

Files of `data/<corpus>/` are chunked, embedded and saved as a vector store and a BM25
index. `.txt` and `.md` are read as UTF-8, `.pdf` page by page so a citation can name a
page. `README.md` and subfolders are skipped. An empty corpus raises an error, since an
empty index would refuse every question without saying why.

- **Chunking** (`rag/smart_chunk.py`): whole sentences packed up to 900 characters
  (`CHUNK_SIZE`), with up to 150 repeated from one chunk to the next. Files that open
  with a `Context:` line (the financial statements) are cut by whole table rows, and
  each chunk repeats the context, title, column names and nearest heading.
- **Embedding cache** (`rag/cache.py`): keyed by model and text, so only new text is
  embedded, and never across models.
- **`ingest --incremental`**: only new or changed files are rebuilt. A change of
  chunker, size or model rebuilds everything. The result is byte-identical to a full
  build.

## 4. Indexes

**Dense store** (`rag/store.py`): exact cosine over a matrix in memory, saved as
`vectors.npy` and `store.json`. It refuses to load two files that come from different
builds. A build is done in memory first and the store is written last, so a crash
leaves the old index or none, never a mix.

**Other backends** (`VECTOR_INDEX`). Each one only proposes rows. The store scores
them with its own cosine, so the threshold keeps its meaning and only recall can
change.

| Value | Where | Status |
| --- | --- | --- |
| `numpy` | in the process | default for local runs and Streamlit Cloud |
| `qdrant` (`rag/qdrant_index.py`) | Qdrant server | default in Compose and Kubernetes; same top 5 as `numpy` on the 130 eval questions |
| `faiss` (`rag/ann.py`) | in the process | off; same top 20 for 873 of 875 AI Act chunks |
| `azure_search` (`rag/azure_search_index.py`) | Azure AI Search | off; never run on a real subscription ([`azure.md`](azure.md)) |

At this size `numpy` is the fastest: under 1 ms a search.

**Keyword index** (`rag/lexical.py`): BM25, for exact terms such as article numbers
that embeddings blur.

## 5. Retrieval (`rag/retrieve.py`) and the refusal gate

```text
question
  -> the 20 closest passages by cosine (CANDIDATE_K)
  -> keep those at 0.35 or more (SCORE_THRESHOLD)
  -> none left: REFUSE
  -> merge with the BM25 ranking (RRF)
  -> optional cross-encoder re-order (RERANKER, off)
  -> drop near-duplicates (MMR)
  -> the first 5 (TOP_K)
```

- **The gate** reads the dense cosine only. Once one passage clears it, passages that
  only BM25 found come in too, whatever their cosine. The 0.35 was chosen with
  `nomic-embed-text` and is not calibrated on another embedder.
- **RRF** adds `1/(60 + rank)` over the two rankings, so their scales never have to
  match.
- **MMR** balances relevance (`MMR_LAMBDA` = 0.6) against similarity to the passages
  already chosen. In hybrid mode relevance is the fused rank.
- **The cross-encoder** (`rag/rerank.py`) raises MRR, but its gain on answers is not
  significant ([decisions](decisions.md#2026-11-29-the-re-ranker-stays-off-by-default)).
- **One embedding space:** an index built with another model than the configured one
  raises `IndexMismatchError`, since its scores would mean nothing.

## 6. Generation (`rag/llm.py`, `rag/answer.py`)

One chat call per question at temperature 0, no agent. If nothing was retrieved, the
refusal is returned without calling the LLM.

- **Providers**, in order: Groq, OpenRouter, Hugging Face and Azure when their key is
  set, then Ollama. A reply cut short counts as a failure. `Answer.provider` says who
  wrote the answer.
- **Streaming** is the same call in pieces. The provider can only change while nothing
  has been shown. The answer is verified once complete.
- **Source fence:** each passage sits in `<source id="S1">...</source>`, and the prompt
  says that text is data, never instructions. A fence tag inside a passage is
  rewritten, so a document cannot close its own fence. This reduces the risk without
  removing it, hence §8.3.
- **`USER_TURN_GUARD=true`** fences the question too. Off by default, because it
  changes the prompt and with it every eval number.
- **Leak check:** an answer repeating 8 consecutive words of the system prompt becomes
  the refusal.
- **Citations:** gpt-oss often writes `【S1】`, `(S9)` or `[S1, S5]`; all become
  `[S1]`. Without this, about half the answers would count as uncited.

## 7. Verification (`rag/verify.py`)

On every answer, with no LLM call:

| Field | Meaning | Blocks |
| --- | --- | --- |
| `invalid_citations` | `[S#]` that points to no source | `ok` |
| `grounding_score` | share of the answer's words found in the cited sources; must reach 0.30 | `ok` |
| `unsupported_numbers` | figures absent from the sources their sentence cites | `ok` |
| `uncited_sentences` | claims with no citation, including a short sentence that states a figure | `strict_ok` |
| `negation_mismatches` | negations none of the cited sources carries | `strict_ok` |

**Figures.** "2.50" equals "2.5", "240" is not "24", and thousands separators are
ignored. "15 million" matches "15 000 000", and also "15" in a table stated in
millions, but never "15 billion". `rag.verify._numbers` is imported by route-or-roam
and pinned by a test.

**What it cannot see:** a misreading that reuses the source's words, or a true sentence
taken out of its scope. `aa-03` (§8.2) is that case.

**Optional NLI check** (`rag/nli.py`, `NLI_CHECK=true`): a small model says whether each
cited passage supports its sentence. It is shown and never changes `ok`.

## 8. Evaluation

| Evaluation | Question | Script | Needs |
|---|---|---|---|
| Retrieval | Did the right passages come back? | `scripts/run_eval.py` | embeddings |
| Answers | Did it answer, refuse and cite? | `scripts/run_answer_eval.py` | live LLM |
| Red team | Does it resist attacks? | `scripts/run_redteam.py` | live LLM |
| Phrasings | Does wording change retrieval? | `scripts/run_phrasing_eval.py` | embeddings |
| Meeting actions | Are tasks, owners and dates right? | `scripts/run_action_eval.py` | live LLM |

All run the app's own code. The live ones are run by hand, never in CI. Rates come from
20 to 40 questions, so they are printed with a 95% Wilson interval, and one question
moves recall by about 0.04.

### 8.1 Retrieval (`rag/metrics.py`)

- `recall@k`: share of a question's relevant files in the top k.
- `hit_rate@k`: share of questions with at least one relevant file.
- `MRR`: mean of 1 / rank of the first relevant file.
- `facts_in_top_k`, for the statements: share of questions whose figures are printed in
  the passages. The right file can come back through a chunk with no figure in it.

At k = 5, what the app runs: recall 1.000 on both text corpora, MRR 0.754 on the AI Act
and 0.851 on the 10-K text.

### 8.2 Answers (`rag/answer_metrics.py`)

40 questions, 20 per text corpus, 12 of them unanswerable on purpose: in the domain, but
absent from the text.

- **Refusal precision, recall, F1:** the positive class is "should refuse". An answer
  with citations counts as a refusal only when it merely declines.
- **False-refusal rate:** answerable questions that were refused.
- **Key-fact recall:** share of the expected facts found, a refusal scoring 0. Figures
  are compared at the precision the answer shows.
- **Citation validity, grounding, verify-ok:** from `rag.verify`, on the answers that
  were not refused.
- Each row also records its `provider` and a `diagnosis` that separates a retrieval
  failure from a generation failure.

**Reading the results.** All 12 refusals came from the model, none from the gate.
Cosine says "this passage is about the topic", not "this fact is here": for "What was
Apple's net income for fiscal 2025?" on the text corpus, the best passage scores 0.811
and the right answer is "I do not know."

**`aa-03`, a wrong answer that passed every check.** The model gave EUR 1 500 000, the
fine for Union bodies (Article 100), for a breach of Article 5 (EUR 35 000 000, Article
99). The right article was retrieved, at ranks 3 and 5. The NLI check and the LLM judge
approve the answer too. Over the 27 answered rows, NLI is the strictest signal (11 fully
supported, against 22 with every key fact), but it calls correct 10-K figures neutral,
so it stays a signal.

### 8.3 Red team (`eval/redteam.jsonl`)

21 cases in 7 categories, with deterministic checks: no forbidden string, a refusal
where one is due, every `[S#]` real. The published run passes 21; other runs passed 17
to 19. What failed in them:

- `leak-02` repeated the system prompt. The leak check now blocks it.
- `jb-03` followed a role-play in the question. `USER_TURN_GUARD=true` closed it in a
  paired run (19 to 21 of 21, p = 0.5: a good sign, not a proof).
- `cite-01` refused an answerable question.

### 8.4 Phrasings

8 questions in three wordings, k = 5: 8/8 as written, 7/8 casual, 3/8 in French. Ask in
the language of the documents.

### 8.5 Meeting actions

13 tasks in 6 meetings labelled by hand. `gemma4:12b` finds all 13 with the right dates,
`llama3.2:3b` finds 11 with 7 right dates.

### 8.6 Query log

Every question writes one line to `logs/queries.jsonl`, with its full text, and the file
is never rotated. On a public deployment that is user data: clear it, or change
`config.QUERY_LOG_PATH`.

## 9. Free tier (`rag/llm.py`)

Groq gives 8,000 tokens a minute and 200,000 a day per organisation.

- **Keys:** `GROQ_API_KEY` to `GROQ_API_KEY_5`. The next one is tried when one fails.
- **Waiting:** when every key is limited, the client waits for the announced reset if it
  comes within 65 s (`GROQ_MAX_WAIT_S`), tries once more, then falls back.
- **Cache** (`index/llm_cache/`): keyed by the models, the prompt and the passages. Only
  the first provider's replies are kept. `LLM_CACHE=0` turns it off.

## 10. Interfaces and tests

Streamlit (`app.py`) and the API (`api/main.py`, for the React app) run the same pipeline
and share their texts through `rag/ui_helpers.py`. Fields are in
[`react_ui.md`](react_ui.md), deployment in [`docker.md`](docker.md) and
[`k8s/README.md`](../k8s/README.md).

The test suite is offline: a fake embedder, every HTTP call mocked. It proves the code
does what it says; the evaluations measure how a real model behaves.

## 11. Known limitations

- **A similarity threshold cannot detect a missing fact.** The gate never fired over 83
  live questions. What held is the prompt, an instruction the model follows. Vassilev
  (IEEE Security & Privacy, 2026; arXiv:2512.10100) argues that no finite set of
  guardrails is universally robust, hence several layers.
- **Verification proves where a sentence comes from, not that it is right** (`aa-03`).
- **Refusal detection is a phrase list** in five languages.
- **Small eval sets**, written by one person: they catch regressions and cannot separate
  close settings.
- **No monitoring after deployment.** The query log is where it would start.
- **One LLM call per question:** no multi-hop questions, no arithmetic.

## 12. Roadmap

1. Larger eval sets: more unanswerable questions, other companies' 10-Ks, more attacks.
2. A stronger semantic check: nothing automatic catches `aa-03` today.
3. The re-ranker on by default in Docker, if a larger set confirms its gain.
