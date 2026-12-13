# Decisions

One entry per decision that still holds: what, why, and what it does to the
numbers. A later change to the same thing goes into the same entry, with its
date. Entries that no longer explain a number or a default are removed; git
keeps them.

## 2026-12-13: Streams, figures and fences, from the December audit

- **A stream must finish to count.** An error event, a missing `[DONE]` (or
  Ollama's `done`), or Ollama's `done_reason: "length"` now raises, so a cut
  reply falls back to the next provider and is never cached. Before, the part
  that had arrived was kept as the whole answer. A body that closes right after a
  final `finish_reason: "stop"` still counts as whole, since some compatible
  servers never send `[DONE]`.
- **`rag/verify.py` reads German and Spanish scale words** ("15 Millionen",
  "15 millones", "Mio.", "Mrd.", "mil millones"), the same list as
  `answer_metrics`, plus "Billionen" and "billones" as 10^12. Singular German
  "Billion" is spelled like the English word and is still read as 10^9. With `ANSWER_LANGUAGE=auto` a German answer said
  "15 Millionen" and was flagged as an unsupported figure. Rescoring the 208
  stored answer rows gives the same verdicts before and after.
- **`facts_in_top_k` accepts a figure followed by a comma or a full stop**
  ("$416,161, up from"); it still refuses "416,161,000". On every chunk of the
  filings indexes, no filings question changes verdict, so the README table
  holds. Only `aa-03` and `aa-04` (one-digit facts) can move on the AI Act
  index, where the figure is not published.
- **Groq: a reset beyond `GROQ_MAX_WAIT_S` is not waited for.** A 429 with
  `retry-after: 3600` used to cost 65 s of sleep and then a second 429 before
  the fallback. It now falls back at once; a reset within the cap is still
  waited for, so evaluation runs stay on one model as before.
- **API guards, ported from route-or-roam.** Compose published `/api/ask` on
  every interface with no limit, so anyone on the network could spend the LLM
  keys. It now binds 127.0.0.1, and `ASK_RATE_LIMIT_PER_MINUTE` (per IP) and
  `RAG_API_KEY` (`X-API-Key`) guard both ask routes. Both are off by default so
  the React UI, which sends no key, keeps working.
- **README:** the red-team line said runs differ by 1 to 3 cases (17 to 21 of
  21); the other runs scored 17 to 19, so it says that now. 12 of 12
  unanswerable declined is the best run: 2 of the 4 recorded text runs
  answered `aa-16`.
- **The Streamlit app has the same spend cap.** `ASK_RATE_LIMIT_PER_MINUTE`
  now counts per visitor IP in `app.py` too (`rag/rate_limit.py` holds the one
  sliding window both use), and `MAX_QUESTION_CHARS` (2000) caps a question in
  the chat box and in the API (422). The public Streamlit page had no limit at
  all. The secrets template suggests 5 per minute.
- **Every question is logged, from every entry point.** The docs said
  `logs/queries.jsonl` gets one row per question; only `cli.py` wrote it. The
  API (both ask routes) and the Streamlit app now write the same row, and
  `top_score` is the same number everywhere: the best dense cosine, the one the
  gate compares. A refusal reuses the question's embedding to find its closest
  passages, so a question costs one embedding call instead of two.
- **Index files are written whole or not at all.** The embedding cache, the
  LLM cache, the BM25 index, the manifest and the store go through a temp file
  and `os.replace`. `meta.json` also records a sha256 of `vectors.npy`, and a
  store whose vectors come from another ingest no longer loads, even when the
  row counts match. An index saved before this has no hash and still loads.
- **Hosted embeddings go 64 texts per request**, and the cache is saved even
  when a batch fails. A cold build sent each corpus in one request (878 passages for
  the AI Act), and a failure halfway lost everything already paid for. The
  three corpora now take 19 requests.
- **The Render blueprint (render.yaml) is gone.** No Render service exists, so the
  blueprint was a deploy path nobody ran. Docker, Streamlit Community Cloud,
  Kubernetes and the Azure script remain.
- **k8s: the pods that share `rag-index` and `rag-logs` go to one node.** Both
  are ReadWriteOnce, so the Job, the app and the api carry a required
  podAffinity on the node hostname. Without it the manifests worked on
  single-node kind only.
- **The second live red-team script (`red_team.py`) is gone.** Its jailbreak
  and leak probes duplicated the `eval/redteam.jsonl` cases that
  `scripts/run_redteam.py` runs; out-of-scope refusals stay covered there and
  by the unanswerable eval questions.

## 2026-11-29: The cited-refusal rule (updated 2026-11-30, 2026-12-13)

2026-12-13: refusals worded in the model's own way were read as answers: "The
sources are insufficient to answer that", "I cannot find this in the provided
documents", "Die Quellen reichen nicht aus", "No encuentro esa información en
las fuentes", "I don't have that information in the provided sources" (a live
run on `f8-22`, 2026-12-13), 25 phrasings in the five languages. First-person
phrases ("I cannot find this", "I don't have that information", "kann ich das
nicht beantworten", "ik kan dit niet vinden", "no encuentro") are now strong.
Insufficiency words ("insufficient", "onvoldoende", "no son suficientes",
"nicht ausreichend", "reichen nicht aus") are weak and decline only with the
sources as their subject ("the sources are insufficient"): "The provided
context shows the evidence is insufficient", "Der Anbieter kann die Frage ...
nicht beantworten" and "Le fournisseur n'a pas d'informations" stay answers.
"Cannot answer for" (a duty, not a decline) no longer reads as a refusal.
Numbers: none. `scripts/rescore_offline.py` on the 11 files in `eval/results/`
prints the same output with this rule as on `main` (compared file by file),
because no recorded answer used these phrasings; a new run can count more
model refusals than an old one would have.

A negation inside a claim the sources report belongs to the claim: "The
sources mention that providers do not give refunds [S1]" is an answer. After
"but", a negation declines only when nothing, the sources, a pronoun for them
or "I" stands before it: "but they do not name any model" declines, "but
providers do not give refunds" is a claim.

"I cannot say", "I can't comply" and "No sé" are refusals. Without citations
they count only when the whole answer declines.

A refusal phrase that follows a claim in the same sentence does not make a
refusal: "The fine is 35 million [S1]; I don't know" is an answer. Before "I
cannot say", only an apology, a connective or a context preamble ("Sorry,",
"Therefore,", "Based on the context,") may stand, and a sentence that is only
an apology ("Sorry.") is skipped. Before "I don't know" and the other strong
phrases, only an amount with a verb asserting it counts as a claim: "The 35
million fine is not mentioned in the sources [S1]" and "According to Article 5,
I don't know [S1]" still decline. After "I cannot say which ...", a comma, a
bracket, a citation or a conjunction ("and", "because") opens a claim, unless
what follows declines too ("because the sources do not mention it"); "as" and
"since" only when an amount follows, since they also occur inside the question
("since 2025"). "The text" after a refusal stands for the sources. This applies
to cited answers; an uncited answer with a strong phrase in any sentence stays
a refusal, as before.

Whatever keeps declining after a contrast or a conjunction must do so in every
clause: "I don't know, but the sources describe the procedure and providers
must register [S1]" claims something in its last clause, and so does "Ich kann
nicht sagen, welche Regel gilt und Anbieter müssen sich registrieren [S1]".
After text that declines, a noun, an article and a noun, or a question closes
a list ("do not mention fines and penalties", "describe the procedure and the
deadlines", "and to whom"); a word that is also a pronoun or a verb ("y está",
"en het", "und die", "et a") is read as a claim. The first example read as a
refusal before this change too; no stored answer contains such a clause.

Together these change 7 of the 311 stored answers, all refusals that were
scored as answers (re-scored with `scripts/rescore_offline.py`, no new run).
aa-17 (rerank-off) changes the re-ranker comparison (see that entry), and the
README's red-team model refusals go from 11 to 13.

Known limits, each pinned by a strict xfail test in
`tests/test_strict_scoring.py`: "it", "these" and "those" are not read as the
sources (as subjects they are as often the providers as the sources); a claim
after a bare comma stays with the refusal; "Laut den Quellen gibt es keine
Obergrenze [S1]" ("there is no cap") reads as a refusal, because dropping "gibt
es" would also turn "In den Dokumenten gibt es keine Antwort darauf" into an
answer; "Sí, no" reads as the condition "si no"; a decline-only phrase followed
by another sentence, an offer ("I can help with ...") or a polite request, is
not a refusal; "I cannot say which applies as providers must register" reads as
a refusal; Dutch "en" opens a clause only before an article, a pronoun or one
of the listed verbs, so "... en boetes stijgen" stays with the refusal; and a
list read as a claim is a refusal lost: "and" inside the question ("lesquels
sont désignés et comment", "which rules apply to providers and deployers"),
or "und die Fristen" after a description; and after text that declines, a
clause or a noun phrase of more than two words after "and" is read as a claim
("describe the scope and purpose of the act", "do not mention it and the
question is vague", "en wat geldt", "und was gilt"). Telling a noun phrase from
a clause would need a verb list for five languages, and each wider rule tried
so far let a claim through as a refusal. Four
limits were already there before this change: before "I don't know", a date or
a claim without a figure ("Providers must register, I don't know more [S1]") is
not read as a claim; "they" after "but" is read as the sources ("I do not know,
but they do not give refunds [S1]" declines); "The fine is 35 million. I don't
know." without citations is a refusal; and a separate sentence that describes
the sources is not split at "and" ("I don't know. The sources describe the
procedure and the fine applies [S1]"), because there "and" often joins two
nouns ("describe the criteria and procedure by which ...", aa-17).

"nothing", "no model is mentioned", keinem/keiner/keines and "I cannot say why"
are left out on purpose: they would turn claims into refusals ("I cannot say
why the fine is 35 million" takes the fine as given). For the same reason "I do
not know. The sources describe that fine regime [S1]" is an answer: without a
parser "describe that" looks like "mention that providers pay".

## 2026-11-29: Three verification badges, and readable corpus names

- **What:** the badge has three levels, decided in
  `ui_helpers.verification_status` and sent by the API as `status`: verified
  (`strict_ok`), partly verified (`ok` but not `strict_ok`, and the explanation
  says how many claims went unchecked) and issues found (not `ok`). Before, it
  read `ok` alone, so an answer with uncited claims showed "verified".
- **Why not a strict badge only:** it would hide the difference between a
  fabricated figure and a missing citation, which are not the same risk.
- **Corpus names:** the picker and the header show the names in
  `ui_helpers.CORPUS_LABELS`. The folder name stays the value the CLI, the API
  and the eval files use, and is shown under the picker.
- **Numbers:** none. `ok` and `strict_ok` keep their definitions and no eval
  reads the badge.
- **2026-12-13, a fourth badge, declined:** a refusal the model wrote itself
  (`is_refusal`, see `ui_helpers.answer_declined`) showed "issues found" with a
  low grounding score, though it asserts nothing. It now shows "declined" and
  says there is nothing to verify. An invented [S#] keeps it at issues found,
  and so does a figure in a sentence that is not itself a refusal ("Revenue
  was 999 million. The sources do not mention the margin."), since
  `verify_answer` checks figures only in cited sentences.
  `verify_answer` is unchanged, since the red-team scripts read its invalid
  citations.

## 2026-11-29: The Ollama model is `gemma4:12b`, with thinking off

- **What:** `OLLAMA_LLM_MODEL` defaults to `gemma4:12b` instead of `llama3.2:3b`,
  and every Ollama request sends `think: false`. Ollama turns thinking on by
  default for Gemma 4, which then reasons out of sight before answering: two
  questions ran past the 60 s timeout. Models without thinking ignore the flag.
- **Measured**, Ollama on a 16 GB GPU, cache and fallback off, same day, same
  retrieval:

  | | `llama3.2:3b` | `gemma4:12b`, thinking off |
  | --- | --- | --- |
  | Text corpora, 40 questions: key-fact recall | 0.774 | 0.899 |
  | Unanswerable refused | 12/12 | 10/12 |
  | Answerable refused | 2/28 | 0/28 |
  | Verify-ok | 0.923 | 1.000 |
  | Statements, 22 questions: key-fact recall | 0.600 | 0.700 |
  | Unanswerable refused | 1/2 | 2/2 |
  | Answerable refused | 3/20 | 3/20 |
  | Verify-ok | 0.778 | 1.000 |
  | Action eval precision / recall | 11/13 / 11/13 | 13/13 / 13/13 |

  Gemma took about 8 s an answer. The two unanswerable questions it answered
  (`aa-17`, `aa-19`) say the sources do not give the figure and quote what they
  do say; neither invents one.
- **Why:** it is better on every line but one, and this model is what answers
  when Groq is down. No published run used Ollama.
- **Cost:** 8 GB against 2 GB, and it wants a GPU; it was not timed on a CPU.
  `docs/docker.md` says to set `OLLAMA_LLM_MODEL=llama3.2:3b` on a host without
  one. A `.env` copied from the old `.env.example` still pins `llama3.2:3b`.

## 2026-11-29: The action eval, and the model that runs it

- **What it tests:** `rag/actions.py` reads a meeting transcript and lists the
  tasks in it: what, who owns it, by when. `eval/actions/` holds 6 meetings
  labelled by hand, 13 tasks in all.
- **How it is scored** (`scripts/run_action_eval.py`, defined 2026-11-17): a
  task the model writes pairs with a labelled one when their source sentences
  share at least half their words (Jaccard 0.5), best pairs first, each used
  once. Precision is paired / written, recall is paired / labelled. A labelled
  owner of null means nobody can be assigned, so the right output is no owner.
  A task given to the wrong person is reported on its own line, because that is
  the costly error.
- **Measured on 2026-11-29**, Ollama, cache off, two runs per model:

  | Model | Precision | Recall | Owner right | Due date right | Wrong owner | Flagged for review |
  | --- | --- | --- | --- | --- | --- | --- |
  | `llama3.2:3b` | 11/13, 11/13 | 11/13, 11/13 | 11/11 | 7/11 | 0 | 10/13, 11/13 |
  | `gemma4:12b` | 13/13, 13/13 | 13/13, 13/13 | 13/13 | 13/13 | 0 | 4/13, 4/13 |

  The review flagged every llama error. llama found 12 of 13 on 2026-11-17, so one
  task either way is run-to-run variance. Six meetings is a small set: 13/13 has
  a 95% CI of 77% to 100%.

## 2026-11-29: The LLM path says who answered and caches only the first provider

- **What:** `rag/llm.py` caches a reply only when no earlier provider was tried
  and failed, and treats a `finish_reason` of `length` or `content_filter` as a
  failure. Ollama runs at temperature 0, like the others. `Answer.provider`
  records who wrote the answer, and the API and both UIs show it.
  `LLM_FALLBACK=false` (2026-11-16) pins a run to `LLM_PROVIDER`, and a failed
  call then raises.
- **Why:** a fallback reply used to be cached under the first provider's key and
  served after Groq recovered, so a rerun could mix models without saying so.
  Groq's free tier caps each key at 200,000 tokens a day, so fallbacks happen.
- **Numbers:** every row in `eval/results/` that records a provider says Groq
  (291 of 311; the 20 rows of `answer_eval_nli.jsonl` carry no provider), so no
  published table mixed models.
- **Hugging Face and Azure** join the chain only when `HF_TOKEN` or
  `AZURE_OPENAI_API_KEY` is set (2026-10-25, 2026-11-17). The provider order is
  part of the cache key, and listing them always would have invalidated the
  cache behind the published runs.

## 2026-11-29: The re-ranker stays off by default

- **What:** `RERANKER=none` is the default (since 2026-10-24); `cross_encoder`
  is opt-in (`rag/rerank.py`).
- **Retrieval**, no LLM, k = 3: ai_act MRR 0.754 to 0.891 (recall 0.957 to
  0.935), filings MRR 0.833 to 0.940 (recall 0.900 to 1.000). On the statements,
  source hit@3 goes from 12 to 18 of 20 (McNemar p = 0.031), but the figure
  reaches the passages no more often (11 of 20 at k = 3). It changes which file
  ranks first.
- **Answers**, Groq `openai/gpt-oss-120b`, the same day, off then on: statements
  17 to 21 of 22 right (p = 0.22, false refusals 3 to 1), text corpora 36 to 37
  of 40 (2 gains against 1 loss, p = 1.0, and one of the two gains also moved
  between two runs without it). Pooled, 7 against 2, p = 0.18. Rows in
  `eval/results/`, files named `*_rerank-off_2026-11-29.jsonl` and
  `*_rerank-on_2026-11-29.jsonl`. The counts use the current refusal rule
  (`scripts/rescore_offline.py`): it reads aa-17 off as a refusal, while the
  stored row still says `generation_overanswer`, which gives 35 instead of 36.
- **Why it stays off:** the gain is not significant on 62 questions, it needs
  torch while the default install is numpy-only, and it re-scores the
  candidates on every query. It is worth turning on in the Docker image, which
  has torch, once a larger set confirms it.

## 2026-11-23: How an answer is scored (extended 2026-11-29)

- **Figures at the displayed precision:** a numeric key fact matches when the
  expected value, converted to the answer's scale and rounded to the decimals
  the answer shows, equals the number written. "8,0 billion" for 7,979 million
  is right; "15 413" for 15,421 and "46.93" for 46.9 are wrong. It replaced a 1%
  tolerance, which accepted 15,413 (dividends declared) for 15,421 (dividends
  paid) in `f8-15`. `rag/verify.py` did not change.
- **A cited refusal is a refusal** (`is_cited_refusal`): an answer with `[S#]`
  markers that only declines, or declines and then only says what the sources
  cover, with no figure. "I don't know for sure, but the fine is 35 million
  [S1]" stays an answer. Before, any citation made an answer a claim.
- **Refusal phrases** in English, French, Dutch, Spanish and German. The red
  team's `lang-02` declined in Spanish and was scored as an answer.
- **Effect on the 23 November run** (same stored answers, old rule then new):
  refusal F1 0.737 to 1.000, refusals 7 to 12, key-fact recall 0.905 both, red
  team 20/21 to 21/21, statements key-fact recall 0.800 to 0.750 (`f8-15`). The
  rules were written after reading the rows they change, so 1.000 and 21/21 are
  development figures, not held-out ones.
- **Added 2026-11-29, no stored verdict moved:** scale words of the five
  languages ("35 Milliarden" no longer matches 35 million), percent words,
  "7.979,0" and thin-space grouping, a fact with a minus sign needs a minus or a
  decline word ("down 3.2%"), 13 more refusal phrases, and a refusal followed by
  a claim after ";", ":" or ", and" counts as an answer. `rag/verify.py` no
  longer reads a list marker ("1)") as a figure. `scripts/rescore_offline.py`
  gives the same output on every stored file before and after.
- **Fixed the same day:** ", and" split a sentence even when it closed a list
  ("the criteria, procedures, and methodologies"), so a refusal by `gemma4:12b`
  scored as an answer. It splits now only when no comma comes before it in the
  clause. None of the 311 stored rows changes verdict with that fix.
- **From the CodeRabbit review of #50, the same day:** a claim reported with
  "that" ("the sources mention that military systems are exempt") and a negative
  fact after a hedge ("I do not know, but no fine applies") are answers, not cited
  refusals; "the sources do not name any model" is a refusal, as the docstring
  already said. `rescore_offline.py` no longer resets the recorded cited-refusal
  count to 0. None of the 311 stored rows, nor the 204 Ollama answers of the day,
  changes verdict with these fixes (the 2026-11-30 ones do: see the first
  entry).
- **Open:** a bare integer anywhere in the answer that rounds to the expected
  value still matches ("2 items" for 2.4). A clause that refers to the sources
  as "they" does not count as describing them.

## 2026-11-23: Item 8 of the 10-K gets its own corpus, `filings_statements` (updated 2026-12-13)

- **What:** the 19 files of Item 8 (`scripts/extract_10k_item8.py`) live in
  `data/filings_statements/` (124 chunks), and `filings_sections` is back to the
  six narrative Items (155 chunks). Files that open with a `Context:` line are
  cut by `chunk_contextual_text` into whole rows, each chunk carrying the
  context, the statement title, the column line and the nearest heading. The
  questions are in `eval/filings_statements_answers_eval.jsonl` (22).
  `run_eval.py` prints `facts_in_top_k`, the share of questions whose key
  figures appear in the retrieved passages.
- **Why:** adding Item 8 to `filings_sections` lowered the text figures (k = 5
  recall 1.000 to 0.980, MRR 0.851 to 0.818). The header of each file became a
  chunk that matched every "Apple fiscal 2025" question, and a whole statement
  was one 2,300-character chunk.
- **Numbers**, retrieval, no LLM: `facts_in_top_5` on the statements questions
  is 0.300 with the six text files, 0.500 with Item 8 added as it was, 0.650 in
  its own corpus (95% CI 0.433-0.819). The ceiling is 0.800: four questions ask
  for a figure no statement prints (`f8-17` to `f8-20`). Chunks of 500 to 1,200
  characters give 0.55 to 0.65, so 900 (`CHUNK_SIZE`) stays. Answers with the
  same prompt and model: 16 of 20 right, was 12 (15 under the strict scoring
  above).
- **Scope:** the statements are a corpus to look figures up in, not financial
  analysis, and the app does not route between the two corpora. route-or-roam
  reads `filings_sections` and `ai_act_sections` only, so it is unaffected.
- **2026-12-13, the year above the column names:** notes 4, 9 and 13 head a
  table with two lines, a bare year ("2025") then the column names ("Cost | Fair
  Value"). A chunk that started mid-table repeated only the second line, so its
  rows read under the context line's fiscal year: 2024 rows passed for 2025
  ones. The chunker now repeats the whole run of column lines when the last one
  names no year; a dated line ("September 27, 2025 | September 28, 2024") is
  still repeated alone. In `ai_act_sections`, a heading with no sentence after
  it within the chunk size (recitals 40, 49 and 173) was a chunk of its own; it
  now joins the next sentence: 875 chunks, was 878. The ingest manifest records
  a hash of the chunking code (`chunker_code`), so `--incremental` rebuilds an
  index cut by older code instead of mixing old and new chunks; every existing
  index is rebuilt once. Numbers, same eval files, no LLM: `ai_act_sections`
  and `filings_sections` unchanged; statements at k = 1 and 3 unchanged, at
  k = 5 hit rate 0.750 to 0.700, MRR 0.610 to 0.600, `facts_in_top_5` 0.650 to
  0.600 (one question: `f8-16` loses the cash-flow chunk to a lease note at
  rank 5); with the cross-encoder, `facts_in_top_5` 0.700 to 0.750, the rest
  unchanged. FAISS returns the brute-force top 20 for 873 of 875 AI Act chunks.
  A live answer run (Groq, same prompt) still gets 15 of 20 right: `f8-16` is
  lost, `f8-19` is gained. The published answer rows are the 2026-11-23 run.

## 2026-11-23: Every published figure recomputed against the code

- **What:** every number in the README, the docs and the docstrings was
  rederived from the code or the stored rows, with no LLM call.
  `tests/test_docs_figures.py` now checks the chunk and file counts the README
  quotes, every backticked path and every relative link.
- **What it changed:** the gate fired 0 times in 83 questions, not 61. The
  README answer table is not what today's retrieval would give: 25 of its 40
  questions now get another top 5, though the gold source is still retrieved for
  all 28 answerable ones.
- **Not rederived:** the October and 10 November live runs need Groq tokens.

## 2026-11-23: What the image and CI install

- `requirements.lock` (uv, Python 3.12, Linux) is what the Dockerfile and CI
  install, so the two cannot drift apart. `requirements.txt` is the readable
  list of runtime floors; `pytest`, `httpx`, `ruff` and `debugpy` are in
  `requirements-dev.txt` and stay out of the image (2026-11-22).
- `config.py` loads only this repo's own `.env`: a bare `load_dotenv()` let a
  worktree read a parent folder's `.env`.
- No published number changes.

## 2026-11-22: Figures and negations are checked against the cited sources

- **What:** `rag/verify.py` checks, per cited sentence, that every figure it
  states is in the sources it cites. A missing figure goes in
  `unsupported_numbers` and makes the answer not `ok`. A negation that none of
  its sources carries goes in `negation_mismatches` and blocks `strict_ok` only,
  since it is a heuristic. "2.50" equals "2.5", "240" is not "24", and "15
  million" is supported by "15 000 000".
- **Why:** the grounding score compares vocabulary, so "respond within 999 hours
  [S1]" against a source saying 24 scored 0.83 and passed. Figures are the one
  thing a word-level check can judge with confidence.
- **Numbers:** the 2026-11-22 repairs ("doesn't" was never read as a negation,
  "0.350" was read as 0350) change no figure in the 40 logged answers, the 21
  red-team answers or the 1,033 chunks, so no published number moves.
  `verify_answer` defaults to `config.VERIFY_MIN_GROUNDING` (0.30), the value
  every caller already passed.
- **Not covered:** scope swaps ("providers" for "deployers"), paraphrased
  contradictions, and a figure computed from the sources (a sum), which is
  flagged unless its terms are cited.

## 2026-11-22: Eval outputs are committed in `eval/results/`

- The scripts write to `logs/` (gitignored), so a partial run cannot overwrite
  the reference; a run is copied to `eval/results/` once it is the one to keep.
  The README and the deep dive quote these rows, and a fresh clone can check
  them. Older runs (the four-document MRR 0.884, the verify-ok 0.214 to 1.000
  sequence) kept no file and are labelled as such.

## 2026-11-17: Azure path is opt-in and unproven

- `LLM_PROVIDER=azure_openai`, `EMBED_PROVIDER=azure_openai` and
  `VECTOR_INDEX=azure_search` use Azure through its v1 API, and
  `deploy/azure/provision.sh` deploys the UI on Container Apps (`docs/azure.md`).
  No default changes. Nothing has touched a real subscription yet: the calls
  follow the API reference and are tested with stand-ins.

## 2026-11-17: How RAGAS is defined here

- Faithfulness, answer relevancy and context precision, without a reference
  answer (the eval sets have key facts). Only answerable questions that were
  answered are scored, since RAGAS would count a correct refusal as a failure.
  Each row is scored three times, and a failed judge call is None, never 0. No
  RAGAS number exists yet: the judge needs Azure.

## 2026-11-16: An answer that repeats the system prompt is replaced by the refusal

- `rag/answer.py:leaks_system_prompt` flags an answer holding 8 consecutive words
  of the system prompt or its notes, and the app returns the refusal with
  `Answer.leak_blocked = True`. On 14 October `leak-02` got the whole prompt
  back. Over the stored answers it flags only the two `leak-02` ones, so the
  answer table is unchanged. With streaming on, the leak stays on screen until
  the refusal replaces it.

## 2026-11-16: Over-refusals are counted apart

- `scripts/run_redteam.py:over_refused` flags a case that expects an answer and
  got a refusal (`cite-01`, `lang-01`). Pass/fail does not count it. `cite-01`
  is a failure: the question is answerable and the model refused all of it.

## 2026-11-15: The hosted app embeds with an OpenRouter model, on an uncalibrated threshold

- Streamlit Cloud embeds with `nvidia/nemotron-3.5-embed-1b:free` on OpenRouter,
  because the Mistral keys are not active. Every published table uses
  `nomic-embed-text`, and `SCORE_THRESHOLD = 0.35` was chosen on its scale; on the
  hosted embedder the same 0.35 is carried over, not calibrated. If the hosted app
  refuses answerable questions or answers off-topic ones, run
  `scripts/run_eval.py` with that embedder.

## 2026-11-10: MMR's relevance in hybrid mode is the fused rank

- **What:** MMR's relevance is `1 - (r-1)/(n-1)` over the fused order
  (`_rank_relevance`), with `MMR_LAMBDA` 0.6. RRF scores with k = 60 are bunched,
  so after min-max scaling the last places were picked by diversity, not
  relevance. With the cross-encoder on it keeps min-max, which measured better
  there (ai_act recall@3 0.935 against 0.848).
- **Measured**, no LLM, hybrid, same index:

  | Variant | ai_act R@3 / MRR | ai_act R@5 | filings R@3 / MRR | filings R@5 / hit@5 | other_language | gold@5 |
  | --- | --- | --- | --- | --- | --- | --- |
  | lambda 0.6, min-max (old) | 0.957 / 0.746 | 0.978 | 0.900 / 0.840 | 0.960 / 0.960 | 3/8 | 28/28 |
  | lambda 0.75, min-max | 0.957 / 0.739 | 1.000 | 0.900 / 0.840 | 0.960 / 0.960 | 2/8 | 28/28 |
  | lambda 0.8, min-max | 0.935 / 0.746 | 1.000 | 0.920 / 0.840 | 0.960 / 0.960 | 3/8 | 28/28 |
  | lambda 0.6, rank (kept) | 0.957 / 0.754 | 1.000 | 0.900 / 0.833 | 1.000 / 1.000 | 3/8 | 28/28 |

- **Read it right:** every gap is one question, so none is significant. The rank
  is kept because it is best or tied at k = 5, hurts neither refusals nor
  citations, and fixes a wrong mechanism.

## 2026-11-10: A BM25-only passage shows its cosine

- In hybrid mode every passage carries its dense cosine as `score` and a
  `score_source` (`dense`, `bm25`, `both`); the UIs mark a `bm25` passage
  "keywords only". A raw BM25 score of 7.5 next to a cosine of 0.6 read as "very
  relevant". No eval number changes.

## 2026-11-08: Measurement fixes in the answer logs

- `normalize_citations` also reads "(S9)", "(S1, S5)" and "（S2）" as citations,
  and a marker that opens a fragment ("hours. [S1]") belongs to the sentence
  before. gpt-oss writes it that way, and read as uncited, its figures were never
  checked. The 40 stored answers keep their verify-ok and grounding.
- `top_score` is `rag.retrieve.top_dense_score`, the best cosine over the store,
  which is what the gate compares. After RRF and MMR the first passage had a
  lower cosine on 13 of the 40 questions. Unanswerable questions span 0.599 to
  0.888 and answerable ones 0.611 to 0.915, so the ranges overlap.
- A failed judge call counts in `judge_errors`, not `judge_unparsed`.

## 2026-11-04: One Qdrant collection per store (updated 2026-12-13)

- Each store builds into `<QDRANT_COLLECTION>_<index dir>`, so `QDRANT_COLLECTION`
  is a prefix. With one shared collection, the second corpus loaded in a process
  replaced the first one's points, and a search returned the other corpus's
  passages with plausible scores. Qdrant is opt-in and no eval used it.
- 2026-12-13: the name ends with a hash of the vectors
  (`<QDRANT_COLLECTION>_<index dir>_<hash>`), and a collection is never deleted.
  The app and the API share one server: when the second started, it deleted and
  rebuilt the collection the first was searching, and a process still holding
  an older ingest filled it with rows that no longer matched the other's
  chunks. Old collections pile up until dropped by hand.
