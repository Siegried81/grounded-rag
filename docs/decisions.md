# Decisions

One entry per decision that still holds: what, why, and what it does to the
numbers. A later change goes into the same entry with its date. Entries that no
longer explain a number or a default are removed; git keeps them.

| Topic | Entries |
| --- | --- |
| Verification and badges | [checks](#2026-11-22-what-the-verifier-checks-updated-2026-12-24), [badges](#2026-11-29-the-verification-badges-updated-2026-12-24) |
| Scoring | [key facts](#2026-11-23-how-an-answer-is-scored), [refusals](#2026-11-29-what-counts-as-a-refusal-updated-2026-12-13), [logs](#2026-11-08-measurement-fixes-in-the-answer-logs), [eval outputs](#2026-11-22-eval-outputs-are-committed-in-evalresults), [red team](#2026-11-16-red-team-leaks-and-over-refusals) |
| Retrieval | [Qdrant](#2026-12-24-compose-and-kubernetes-search-through-qdrant), [re-ranker](#2026-11-29-the-re-ranker-stays-off-by-default), [MMR](#2026-11-10-mmrs-relevance-in-hybrid-mode-is-the-fused-rank), [scores shown](#2026-11-10-a-bm25-only-passage-shows-its-cosine) |
| Models | [LLM path](#2026-11-29-who-answers-and-what-is-cached-updated-2026-12-24), [Ollama model](#2026-11-29-the-ollama-model-is-gemma412b-with-thinking-off), [hosted embedder](#2026-11-15-the-hosted-app-uses-an-uncalibrated-threshold) |
| Data | [Item 8 corpus](#2026-11-23-item-8-of-the-10-k-has-its-own-corpus-updated-2026-12-13), [index files](#2026-12-13-index-files-are-written-whole-or-not-at-all) |
| Running it | [access and limits](#2026-12-13-who-can-spend-the-llm-quota-updated-2026-12-24), [image and CI](#2026-11-23-what-the-image-and-ci-install-updated-2026-12-24), [Azure and RAGAS](#2026-11-17-azure-and-ragas-are-opt-in-and-unproven), [meeting actions](#2026-11-29-the-meeting-action-eval) |

## 2026-12-24: Compose and Kubernetes search through Qdrant

- **What:** both deployments run a Qdrant 1.21 server and set
  `VECTOR_INDEX=qdrant`. `qdrant-client` moved from the optional extras to
  `requirements.txt`. A plain local run and Streamlit Cloud, which have no server,
  keep NumPy.
- **Why:** the backend existed but no deployment used it. Siegried wants it to
  serve for real.
- **Numbers:** none move. Qdrant only proposes passages and the store scores them
  with its own cosine. On the 130 questions of the three corpora's eval files, the
  top 5 (hybrid, MMR) is the same as with NumPy, scores included.
- **Cost:** under 900 passages Qdrant is not faster: 2.3 ms a search against 0.8 ms.
  Each process uploads a corpus on its first question (1.3 s for the AI Act). If the
  server is down, questions fail with an error that names it.
- **One collection per corpus build**, named
  `<QDRANT_COLLECTION>_<index dir>_<hash of the vectors>` (since 2026-11-04 and
  2026-12-13). With a shared name, a second corpus replaced the first one's points
  and searches returned the wrong passages with plausible scores. Collections are
  never deleted, since another process may be reading them, so old ones pile up
  until the volume is dropped.

## 2026-12-13: Who can spend the LLM quota (updated 2026-12-24)

- Compose publishes the API **and the Streamlit app** on 127.0.0.1 only. The app
  was still open to the whole network until 2026-12-24.
- `ASK_RATE_LIMIT_PER_MINUTE` caps questions per IP in the API and in Streamlit.
  Off by default; the Azure script sets 20, since that app is public and paid.
  Behind a proxy, Streamlit sees the proxy's address, so all visitors share the limit.
- `RAG_API_KEY` guards every `/api` route except `/api/health`. Until 2026-12-24 it
  guarded only the ask routes, so anyone could read a private corpus through
  `/api/document`. The React UI sends no key, so the key is for script-only use.
- Both front ends refuse a question over 2,000 characters.
- Every question is logged in `logs/queries.jsonl`, from the CLI, the API and
  Streamlit, with the same `top_score`: the cosine the gate compares.

## 2026-12-13: Index files are written whole or not at all

- Every index and cache file goes through a temporary file and `os.replace`.
  `store.json` records a sha256 of `vectors.npy`, and a store whose vectors come from
  another ingest does not load. An index saved before this has no hash and still
  loads.
- Hosted embeddings go 64 texts per request, and the cache is saved even when a
  batch fails, so nothing already paid for is lost.
- On Kubernetes, the pods that share a volume are kept on one node: the volumes can
  be mounted on a single node only.

## 2026-11-29: What counts as a refusal (updated 2026-12-13)

The rules are in `rag/answer_metrics.py`, for English, French, Dutch, Spanish and
German. The question they answer: did the model decline, or did it claim something?

| Case | Read as |
| --- | --- |
| No citation, and a strong phrase anywhere ("I do not know") | refusal |
| Citations, and every sentence only declines | refusal |
| Citations, a strong refusal first, then only what the sources are about, no figure | refusal |
| A claim before or after the refusal: "The fine is 35 million [S1]; I don't know" | answer |
| "I don't know, but providers must register [S1]" | answer |
| A negation inside a reported claim: "The sources mention that providers do not give refunds [S1]" | answer |
| "I cannot say", "I can't comply", "No sé" | refusal only when nothing else is said |
| "insufficient" and similar words | refusal only when the sources are the subject |

When the rule hesitates, the sentence is read as an answer: a claim taken for a
refusal hides a hallucination, the opposite only loses a refusal.

**Numbers:** on 2026-11-30 these rules changed 7 of the 311 stored answers, all
refusals that had been scored as answers. The red team's model refusals went from 11
to 13. The phrases added on 2026-12-13 change none.

**Known limits.** Each one is a strict expected failure in
`tests/test_strict_scoring.py`, so a fix shows up there. Read as answers although
they decline:

- "it", "these" or "those" standing for the sources;
- "I cannot say" followed by another sentence, an offer of help or a polite request;
- "Sí, no", read as the condition "si no";
- a list whose last part looks like a clause: "do not mention it and the question is
  vague", "und die Fristen", "which rules apply to providers and deployers".

Read as refusals although they claim something:

- a claim after a bare comma, or after "as" or "since" without an amount;
- a date or a claim without a figure before "I don't know";
- "Laut den Quellen gibt es keine Obergrenze [S1]" ("there is no cap");
- "they" after "but", when it means the providers;
- Dutch "en" followed by a verb missing from the list;
- "The fine is 35 million. I don't know." without a citation;
- "The sources describe the procedure and the fine applies [S1]" after a refusal.

Telling these apart needs a parser, or a verb list for five languages. Every wider
rule tried so far let a claim through as a refusal.

## 2026-11-29: The verification badges (updated 2026-12-24)

| Badge | When |
| --- | --- |
| verified | every check passes (`strict_ok`) |
| partly verified | citations and figures pass, but a claim has no citation or a negation is not in the passages |
| issues found | an invented citation, a figure the passages do not hold, or low grounding |
| declined | the model refused in its own words, so there is nothing to verify |

- **Why four:** a missing citation and a fabricated figure are not the same risk.
  Before, an answer with uncited claims showed "verified".
- **2026-12-24:** "declined" no longer hides a claim. "Apple builds every iPhone in
  its own factories in California. The sources do not mention the margin." showed
  "nothing to verify"; it now shows "issues found". Only figures were caught before.
- **Numbers:** none. No eval reads the badge.

## 2026-11-29: The Ollama model is `gemma4:12b`, with thinking off

It answers when Groq is down. Measured the same day on a 16 GB GPU, cache and
fallback off:

| | `llama3.2:3b` | `gemma4:12b` |
| --- | --- | --- |
| Text, 40 questions: key-fact recall | 0.774 | 0.899 |
| Unanswerable refused | 12/12 | 10/12 |
| Answerable refused | 2/28 | 0/28 |
| Verify-ok | 0.923 | 1.000 |
| Statements, 22 questions: key-fact recall | 0.600 | 0.700 |
| Unanswerable refused | 1/2 | 2/2 |
| Answerable refused | 3/20 | 3/20 |
| Verify-ok | 0.778 | 1.000 |

- The two unanswerable questions Gemma answered (`aa-17`, `aa-19`) quote what the
  sources do say and invent no figure.
- With thinking on, two questions ran past the 60 s timeout, so every request sends
  `think: false`.
- **Cost:** 8 GB instead of 2, and it wants a GPU. Without one, set
  `OLLAMA_LLM_MODEL=llama3.2:3b`. No published run used Ollama.

## 2026-11-29: The meeting action eval

- `rag/actions.py` lists the tasks of a meeting transcript: what, who, by when.
  `eval/actions/` holds 6 meetings labelled by hand, 13 tasks.
- A task the model writes matches a labelled one when their source sentences share
  at least half their words. A task given to the wrong person is reported apart: it
  is the costly error. When nobody can be assigned, the right output is no owner.
- Two runs per model, on Ollama:

  | Model | Precision and recall | Due date right | Wrong owner | Flagged for review |
  | --- | --- | --- | --- | --- |
  | `llama3.2:3b` | 11/13 | 7/11 | 0 | 10/13 and 11/13 |
  | `gemma4:12b` | 13/13 | 13/13 | 0 | 4/13 |

- The review flagged every llama error. Six meetings is a small set: 13/13 has a
  95% CI of 77% to 100%.

## 2026-11-29: Who answers, and what is cached (updated 2026-12-24)

- `Answer.provider` records who wrote the answer, and both UIs show it. Only a reply
  from the first provider tried is cached. Before, a fallback reply was served as
  Groq's once Groq recovered.
- `LLM_FALLBACK=false` pins a run to one provider, for the evals.
- A reply cut short (`length`, `content_filter`, a stream that never finishes) is a
  failure, and the next provider is tried (streams since 2026-12-13).
- **Waiting for Groq:** when every key is limited, the client waits for the announced
  reset if it comes within `GROQ_MAX_WAIT_S` (65 s), otherwise it falls back at once.
  Since 2026-12-24 the wait is `retry-after`, or the longest reset header without it.
  It used to be the shortest of the three: 0.12 s when Groq said 40 s, so the retry
  failed and the run changed model.
- Hugging Face and Azure join the chain only when their key is set. The provider
  order is part of the cache key, so listing them always would have emptied the
  cache behind the published runs.
- **Numbers:** the 291 stored rows that name a provider all say Groq. The 20 rows of
  `answer_eval_nli.jsonl` name none.

## 2026-11-29: The re-ranker stays off by default

`RERANKER=cross_encoder` turns it on (`rag/rerank.py`).

| k = 3, no LLM | Off | On |
| --- | --- | --- |
| AI Act MRR / recall | 0.754 / 0.957 | 0.891 / 0.935 |
| 10-K text MRR / recall | 0.833 / 0.900 | 0.940 / 1.000 |
| Statements, right file found | 12 of 20 | 18 of 20 (p = 0.031) |
| Statements, figure in the passages | 11 of 20 | 11 of 20 |

- **Answers**, Groq, same day, off then on: statements 17 to 21 of 22, text 36 to 37
  of 40. Pooled, 7 questions gained and 2 lost, p = 0.18: not significant.
- **Why off:** that gain is unproven, it needs torch, and it re-scores the
  candidates on every query. Worth another look with a larger question set.
- Counts use the current refusal rule. It reads `aa-17` (off) as a refusal, while the
  stored row still says `generation_overanswer`.

## 2026-11-23: How an answer is scored

- **Key facts, at the precision shown.** The expected value is rounded to the
  decimals the answer displays and must then be equal. "8,0 billion" for 7,979
  million is right; "15 413" for 15,421 and "46.93" for 46.9 are wrong. The former 1%
  tolerance accepted dividends declared for dividends paid (`f8-15`).
- **Effect on the 23 November run**, same answers, old rules then new: refusal F1
  0.737 to 1.000, red team 20/21 to 21/21, statements key-fact recall 0.800 to 0.750.
  The rules were written after reading these rows, so 1.000 and 21/21 are development
  figures, not held-out ones.
- **2026-11-29:** a fact with a minus sign needs a minus or a word such as "down" in
  the answer.
- **2026-12-13:** `facts_in_top_k` accepts a figure followed by a comma or a full
  stop. No filings question changes.
- **Known limit:** a bare integer anywhere in the answer that rounds to the expected
  value matches ("2 items" for 2.4).

## 2026-11-23: Item 8 of the 10-K has its own corpus (updated 2026-12-13)

- **What:** the 19 files of financial statements live in `data/filings_statements/`
  (124 chunks). `chunk_contextual_text` cuts them by whole rows and repeats the
  context, title, column names and nearest heading on every chunk.
- **Why:** inside `filings_sections` they pulled the text questions down (recall at
  k = 5 from 1.000 to 0.980), and a whole statement was one 2,300-character chunk.
- **Numbers:** share of questions whose figures are in the top 5 passages: 0.300 with
  the text files only, 0.500 with Item 8 mixed in, 0.650 in its own corpus. The
  ceiling is 0.800, since four questions ask for a figure no statement prints.
  Chunks of 500 to 1,200 characters give 0.55 to 0.65, so 900 stays.
- **2026-12-13, the year above the column names.** A chunk that started mid-table
  lost its year, and 2024 rows passed for 2025. The whole run of column lines is now
  repeated. At k = 5: hit rate 0.750 to 0.700, MRR 0.610 to 0.600, figures 0.650 to
  0.600 (one question, `f8-16`). A live run still gets 15 of 20 right; the published
  rows are the 23 November run.
- The same day, a heading with no sentence after it joins the next one: the AI Act
  has 875 chunks, was 878. `--incremental` rebuilds an index cut by older code.
- **Scope:** this corpus is for looking figures up, not for financial analysis, and
  the app does not route between corpora.

## 2026-11-23: What the image and CI install (updated 2026-12-24)

- Both install `requirements.lock`, so they cannot drift apart. `requirements.txt` is
  the readable list. Test tools stay in `requirements-dev.txt`, out of the image.
- `config.py` loads only this repo's own `.env`, never a parent folder's.
- **2026-12-24:** `publish.yml` runs the test suite first. Before, a push to `main`
  with failing tests still became `latest`.

## 2026-11-22: What the verifier checks (updated 2026-12-24)

`rag/verify.py`, on every answer, without an LLM:

- **Figures:** every figure in a cited sentence must be in the sources that sentence
  cites, or the answer is not `ok`. The grounding score alone let "999 hours [S1]"
  pass against a source saying 24.
- **Negations:** a negation none of the cited sources carries blocks `strict_ok` only,
  since the check is a heuristic.
- **Uncited claims:** listed, and they block `strict_ok` only.

**2026-12-24, two holes closed:**

- "EUR 35 billion" passed against "EUR 35 million", because the bare 35 was compared
  too. When both figures carry a scale word, only the full values count now. A scaled
  figure still matches the same digits written without one, as in a table stated in
  millions.
- "Revenue was $999 billion." passed as verified: a sentence needed more than four
  content words to count as a claim. A short one that states a figure now counts too.
  List numbers, headings, article numbers and lines ending with a colon do not.
- There is one list of scale words, in `rag/verify.py`, and `rag/answer_metrics.py`
  imports it. The verifier did not know "m", "bn", "mln", "mld" or "trillion".

**Numbers:** `scripts/rescore_offline.py` prints the same output before and after on
the 11 files of `eval/results/`, so no published figure moves.

**Not covered:** a figure that is in the source but belongs to another case
(`aa-03`), a scope swap ("providers" for "deployers"), a paraphrased contradiction.
A sum computed from the sources is flagged. Singular German "Billion" (10^12) is read
as the English word (10^9).

## 2026-11-22: Eval outputs are committed in `eval/results/`

The scripts write to `logs/`, which git ignores, so a partial run cannot overwrite the
reference. A run worth keeping is copied to `eval/results/`; the README and the deep
dive quote those rows. `tests/test_docs_figures.py` checks the chunk and file counts,
the paths and the links the docs state.

## 2026-11-17: Azure and RAGAS are opt-in and unproven

- Azure OpenAI, Azure AI Search and `deploy/azure/provision.sh` follow the API
  reference and are tested with stand-ins. Nothing has touched a real subscription.
- **2026-12-24:** the first search builds the Azure index under a lock. Without it,
  two first questions could each delete the index the other was filling.
- RAGAS scores faithfulness, answer relevancy and context precision, only on
  answerable questions that were answered: it would count a correct refusal as a
  failure. Each row is scored three times, and a failed judge call is None, never 0.
  No RAGAS number exists yet.

## 2026-11-16: Red team: leaks and over-refusals

- An answer that repeats 8 consecutive words of the system prompt is replaced by the
  refusal (`Answer.leak_blocked`). In October, `leak-02` got the whole prompt back.
  With streaming on, the leak is visible until the refusal replaces it.
- A case that expects an answer and gets a refusal is flagged (`cite-01`, `lang-01`)
  without changing pass or fail.

## 2026-11-15: The hosted app uses an uncalibrated threshold (updated 2026-12-24)

Streamlit Cloud embeds with `nvidia/nemotron-3.5-embed-1b` on OpenRouter. It used the
`:free` variant until 2026-12-24, when that one answered HTTP 400 and no index could
be built. Every published table uses `nomic-embed-text`, and 0.35 was chosen on that
model's scale. If the hosted app refuses good questions or answers off-topic ones, run
`scripts/run_eval.py` with its embedder first.

## 2026-11-10: MMR's relevance in hybrid mode is the fused rank

Rank fusion scores are bunched together, so once rescaled the last places went to
diversity rather than relevance. The rank spaces them evenly.

| Variant | AI Act R@3 / MRR | AI Act R@5 | 10-K text R@3 / MRR | 10-K text R@5 |
| --- | --- | --- | --- | --- |
| lambda 0.6, rescaled scores (old) | 0.957 / 0.746 | 0.978 | 0.900 / 0.840 | 0.960 |
| lambda 0.75, rescaled | 0.957 / 0.739 | 1.000 | 0.900 / 0.840 | 0.960 |
| lambda 0.8, rescaled | 0.935 / 0.746 | 1.000 | 0.920 / 0.840 | 0.960 |
| **lambda 0.6, rank (kept)** | 0.957 / 0.754 | 1.000 | 0.900 / 0.833 | 1.000 |

Every gap is one question, so none is significant. The rank is kept because it is best
or tied at k = 5 and fixes a wrong mechanism. With the cross-encoder on, rescaled
scores measured better (AI Act recall@3 0.935 against 0.848), so they stay there.

## 2026-11-10: A BM25-only passage shows its cosine

Every passage shows its dense cosine and the channel that found it. A raw BM25 score
of 7.5 next to a cosine of 0.6 read as "very relevant".

## 2026-11-08: Measurement fixes in the answer logs

- "(S9)", "(S1, S5)" and "（S2）" are read as citations, and a marker that opens a
  fragment ("hours. [S1]") belongs to the sentence before it.
- `top_score` is the best cosine over the store, the one the gate compares.
  Unanswerable questions span 0.599 to 0.888 and answerable ones 0.611 to 0.915: the
  ranges overlap, so no threshold separates them.
- A failed judge call counts in `judge_errors`, not `judge_unparsed`.
