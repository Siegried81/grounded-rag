# Grounded RAG: cite or refuse

Ask a document set a question. The answer cites numbered passages you can open
and read, or the assistant says it does not know.

**Aimed at** people who have to answer questions from a long text they did
not write (a regulation, an annual report) and must check each claim against the
passage it came from: compliance, legal, finance, audit. It runs on the EU AI Act
(Regulation 2024/1689, 308 files) and on Apple's FY2025 10-K, which is two
corpora: `filings_sections`, the text of six Items (6 files), and
`filings_statements`, Item 8, the financial statements (19 files). You pick the
corpus; the app does not route for you.

- AI Act: *Which AI practices are prohibited?* *From what date does this Regulation apply?*
- Apple 10-K, text: *What fine did the European Commission impose on Apple under the DMA?* *Why is Apple's dependence on iPhone sales a risk factor?*
- Apple 10-K, statements: *What were Apple's total assets at the end of fiscal 2025?* *How much cash did operating activities generate?*

## What it guarantees, and what it does not

**The code checks, on every answer:** each `[S1]` points to a passage that was
retrieved, the answer shares vocabulary with it, and every figure in a cited
sentence is printed in the passages it cites. If no passage clears the relevance
bar, the assistant refuses before calling the model. That gate never fired in the
83 live questions below: cosine similarity cannot tell a missing fact from a
present one.

**The model is asked, and nothing enforces it:** to cite every factual sentence
(an uncited sentence is listed, it does not fail the check) and to say it does not
know when the fact is absent. It declined all 12 unanswerable questions of the
answer eval.

**Verified means traceable, not true.** In `aa-03` the model quoted EUR 1 500 000
from Article 100 (fines for Union bodies) as the fine for breaching Article 5 (EUR
35 000 000), and the answer passed every check:
[the case](#a-wrong-answer-that-passed-verification-aa-03). The tool does not
replace a legal or financial review.

| Risk | What was measured | Remedy | Still open |
| --- | --- | --- | --- |
| Invents an answer when the fact is absent | 12 of 12 unanswerable questions declined (95% CI 0.76-1.00) | Refusal gate, prompt rule | The gate itself never fired |
| Cites a source that does not exist | Citation validity 1.000 (40 questions) | `[S#]` checked against the retrieved set | None seen |
| States a figure the source does not hold | Verify-ok 1.000 on the 28 answered (95% CI 0.88-1.00) | Every figure checked against the cited sources | A figure that is in the source but belongs to another case (`aa-03`) |
| Instructions hidden in a document or the question | Red team 21/21, 5/5 passage injections held | Passages fenced as untrusted data | Runs differ by 1 to 3 cases (17 to 21 of 21 since October) |
| Wrong number from the financial statements | 15 of 20 right; 2 figures from the wrong line, 3 refusals where the table was not retrieved | Own corpus, tables cut by row | The figure check cannot see a figure from another line (`f8-04`, `f8-15`) |

The 10-K promise is questions on the text of the annual report, not financial
analysis. The statements corpus is for looking a figure up and reading the table
it sits in; a ratio or a difference is not something the retrieval supports yet.
Check any figure against the filing.

**The two repositories.** grounded-rag is the RAG engine: retrieval, prompt and
verifier. [route-or-roam](https://github.com/Siegried81/route-or-roam) imports them,
pinned to one commit, and compares a fixed workflow with an agent on the same 40
questions. A change here can move its results, so every change to what a number
means is recorded in [decisions](docs/decisions.md).

## Stack

- **Retrieval**: Python, NumPy store, BM25 (`rank_bm25`), embeddings from Ollama
  (`nomic-embed-text`), Reciprocal Rank Fusion, MMR. Optional: a cross-encoder
  re-ranker, FAISS or Qdrant.
- **Generation**: Groq `openai/gpt-oss-120b`, falling back to OpenRouter, Hugging
  Face and Ollama.
- **Checks**: lexical grounding, figure check, optional NLI entailment.
- **Interfaces**: FastAPI with a React (Vite) UI, or Streamlit.
- **Quality**: pytest, ruff, GitHub Actions, Dependabot, a uv lock file
  (`requirements.lock`, Python 3.12) that the image and CI install.
- **Deployment** (optional): Docker, Render, Streamlit Community Cloud, Kubernetes
  manifests.
- **Opt-in, not yet run on a real subscription**: Azure OpenAI, Azure AI Search,
  Container Apps (`deploy/azure/provision.sh`) and RAGAS scores with an Azure judge.

More: [technical deep dive](docs/technical_deep_dive.md) ·
[architecture](docs/architecture.md) · [React UI and API](docs/react_ui.md) ·
[Docker](docs/docker.md) · [Kubernetes](k8s/README.md) ·
[Azure](docs/azure.md) · [decisions](docs/decisions.md)

## What it does

- **Hybrid retrieval**: BM25 keywords and dense embeddings, merged with Reciprocal
  Rank Fusion, then diversified with MMR.
- **Refusal gate** before the LLM is called: if the best dense cosine is under 0.35,
  the answer is the refusal message. Once one dense hit clears it, passages that only
  BM25 found come in too, so an exact article number is not lost. Each passage shows
  its cosine and which channel found it.
- **Citations normalised**: gpt-oss writes `【S1】`, `[**S1**]`, `(S9)` or `[S1, S5]`;
  all become `[S1]` before checking.
- **Verification on every answer**: invented source numbers, uncited claims, a
  lexical grounding score, and every figure checked against the sources its
  sentence cites. The badge says verified, partly verified (uncited claims or
  negations) or issues found.
- **Readable citations**: a source card shows the passage around the match, and its
  filename opens the whole document at that place.
- **Prompt-injection fence**: retrieved text is wrapped in `<source id="S#">`
  blocks marked as untrusted data, and tags inside a passage are neutralised.
- **Free-tier resilience**: up to 5 Groq keys in rotation, a wait for the rate-limit
  window Groq announces, fallbacks, and an LLM response cache. Both UIs say which
  provider wrote each answer.
- **Two UIs** (React + FastAPI on port 8002, or Streamlit), answer streaming, the
  interface in English or French. One LLM call per question, no agent loop.
- **Optional**, off by default: the cross-encoder re-ranker (`RERANKER=cross_encoder`,
  needs torch), an NLI check (`NLI_CHECK=true`), a guard on the question
  (`USER_TURN_GUARD=true`), FAISS, Qdrant or Azure AI Search.
- **Meeting action extraction** (`rag/actions.py`): a separate tool that reads a
  meeting transcript and lists the tasks, who owns each and by when, and flags what
  a person should check. Tested on 6 labelled meetings with two local models.

## Pipeline

```text
 docs (PDF/txt) ─► sentence-aware chunks ─► embed (cached) ─► NumPy store + BM25 index
                                                                     │
 question ─► embed ─► dense ∪ BM25 ─► RRF ─► MMR ─► gate: top cosine < threshold? ─► REFUSE
                                                       │ no
                                                       ▼
                         fenced prompt ─► LLM ─► normalise [S#] ─► verify ─► answer + sources
```

## Quick start

Linux or WSL (Windows PowerShell: `.venv\Scripts\Activate.ps1` and `copy`):

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env                  # set LLM_PROVIDER and a key (e.g. GROQ_API_KEY)
ollama pull nomic-embed-text          # local embeddings (the default EMBED_PROVIDER)
ollama pull gemma4:12b                # only for the Ollama generation fallback (8 GB; llama3.2:3b without a GPU)

python cli.py ingest --corpus ai_act_sections
python cli.py ingest --incremental --corpus ai_act_sections  # later: only new or changed files
python cli.py ask --corpus ai_act_sections "What are the obligations for high-risk AI systems?"
python cli.py ask --stream --corpus ai_act_sections "Which AI practices are prohibited?"
```

A corpus indexed with another embedding model than the configured one is reported
as an `index` error instead of answering with meaningless scores: re-run `ingest`.

**React UI**, two terminals, then open http://localhost:5180 (API on 8002):

```bash
.venv/bin/python -m uvicorn api.main:app --port 8002
cd web && npm install && npm run dev
```

**Streamlit**: `python -m streamlit run app.py` (port 8501).
**Docker**: `docker compose up --build` (Streamlit on :8502) or
`docker compose --profile api up --build` (API and React UI on :8002); see
[docs/docker.md](docs/docker.md).
**Render**: `render.yaml` deploys the same image with a hosted embedder and builds
the three indexes at start. Not exercised by CI: the first deploy is the test.

**Streamlit Community Cloud**: deploy `app.py` and put the settings in the app's
Secrets (the same block, with comments, is in `.streamlit/secrets.toml.example`):

```toml
EMBED_PROVIDER = "hosted"
HOSTED_EMBED_BASE_URL = "https://openrouter.ai/api/v1"   # any OpenAI-compatible /embeddings endpoint
HOSTED_EMBED_MODEL = "nvidia/nemotron-3.5-embed-1b:free"
HOSTED_EMBED_API_KEY = "..."                             # the OpenRouter key
GROQ_API_KEY = "..."
AUTO_INGEST = "ai_act_sections,filings_sections,filings_statements"
```

The platform has no persistent disk, so the app rebuilds the `AUTO_INGEST` indexes
on every cold start and the first visitor waits. Groq has no embeddings endpoint,
hence the second key. The 0.35 threshold was chosen with `nomic-embed-text`, so on
this embedder it is carried over, not calibrated.

### Providers

| Role       | Default                              | Fallbacks                       | `.env`           |
| ---------- | ------------------------------------ | ------------------------------- | ---------------- |
| Generation | Groq `openai/gpt-oss-120b` (1 to 5 keys) | OpenRouter, Hugging Face (`HF_TOKEN` set), Azure OpenAI (`AZURE_OPENAI_API_KEY` set), Ollama `gemma4:12b` | `LLM_PROVIDER`   |
| Embeddings | Ollama `nomic-embed-text` (local)    | `sentence_transformers` in-process, Azure OpenAI, or any OpenAI-compatible endpoint | `EMBED_PROVIDER` |

With Ollama for both, everything runs offline and free.

## Tests

```bash
pip install -r requirements.txt -r requirements-dev.txt
python -m pytest -q
```

1150 passing, 1 skipped and 26 expected failures (known limits of the refusal
rule) without `faiss-cpu` (1151 passing with it), all offline
(fake embedder, every HTTP call mocked). `ruff check` runs in CI too.

## Evaluations

The retrieval and phrasing runs need only local embeddings; the answer and
red-team runs make one live LLM call per question. Run those with
`LLM_FALLBACK=false`, so a rate-limited call becomes an error row instead of an
answer from another model.

```bash
.venv/bin/python scripts/run_eval.py                 # retrieval, with Wilson intervals
.venv/bin/python scripts/run_eval.py --corpus filings_statements \
    --eval-file eval/filings_statements_answers_eval.jsonl   # statements, with facts_in_top_k
.venv/bin/python scripts/run_phrasing_eval.py        # original / casual / other_language wordings
.venv/bin/python scripts/run_answer_eval.py          # answers; provider and diagnosis per row
.venv/bin/python scripts/run_redteam.py --verbose    # red team
.venv/bin/python scripts/run_action_eval.py          # meeting actions
```

The scripts write to `logs/` (gitignored). The runs quoted below are kept in
[`eval/results/`](eval/results/). To re-score a stored run after a change to the
scoring rules, with no LLM call: `python scripts/rescore_offline.py eval/results/answer_eval_results.jsonl`.

## Results

Hybrid retrieval, `openai/gpt-oss-120b` on Groq's free tier, on the corpora the
repo ships (878 AI Act chunks, 155 10-K text chunks and 124 10-K statement chunks).
The answer and red-team figures are the live run of 23 November 2026, one run each.

**Retrieval** (`scripts/run_eval.py`, k = 3, each question labelled with the
section that answers it)

| Corpus            | Documents | Questions | Recall@3 |   MRR | hit_rate@3 (95% CI) |
| ----------------- | --------: | --------: | -------: | ----: | -------------------: |
| ai_act_sections   |       308 |        23 |    0.957 | 0.754 | 1.000 (0.857-1.000) |
| filings_sections  |         6 |        25 |    0.900 | 0.833 | 0.920 (0.750-0.978) |

At k = 5, what the app runs, recall is 1.000 on both.

**Financial statements** (`filings_statements`, 20 answerable questions). Hit rate
says the right file came back; `facts_in_top_k` is stricter, the share of questions
whose figures are printed in the retrieved passages. Four questions need a sum or a
ratio, which no passage prints, so the ceiling is 0.80.

| k | hit_rate (95% CI) | MRR | facts_in_top_k (95% CI) | with `RERANKER=cross_encoder`: hit / MRR / facts |
| -: | ----------------: | ---: | ----------------------: | -----------------------------------------------: |
| 1 | 0.550 (0.342-0.742) | 0.550 | 0.400 (0.219-0.613) | 0.600 / 0.600 / 0.300 |
| 3 | 0.600 (0.387-0.781) | 0.575 | 0.550 (0.342-0.742) | 0.900 / 0.717 / 0.550 |
| 5 | 0.750 (0.531-0.888) | 0.610 | 0.650 (0.433-0.819) | 0.950 / 0.729 / 0.700 |

Answers on the 22 statements questions: 15 of 20 right, both unanswerable ones
refused. `f8-04` took the cash line of a note instead of the balance sheet, and
`f8-15` gave the dividends declared instead of paid. The chunking was tuned on
these questions, so they are not held out.

**Phrasings** (8 questions in 3 wordings, k = 5): 8/8 as written, 7/8 casual, 3/8
in French. Both corpora are English: ask in the documents' language.

**Answers** (`scripts/run_answer_eval.py`, k = 5, 40 questions including 12
unanswerable, 0 errors)

| Metric                     | ai_act_sections | filings_sections |   All |
| -------------------------- | --------------: | ---------------: | ----: |
| Answerable / unanswerable  |            14/6 |             14/6 | 28/12 |
| Refusals: gate / model     |             0/6 |              0/6 |  0/12 |
| Refusal F1                 |           1.000 |            1.000 | 1.000 |
| False-refusal rate         |           0.000 |            0.000 | 0.000 |
| Key-fact recall            |           0.810 |            1.000 | 0.905 |
| Citation validity          |           1.000 |            1.000 | 1.000 |
| Mean lexical grounding     |           0.784 |            0.795 | 0.789 |
| Verify-ok rate             |           1.000 |            1.000 | 1.000 |

**Read the gate/model row first.** All 12 refusals are the model declining in its
own words; the gate refused none. The F1 measures the model's willingness to say
"I don't know", not the threshold. Five of the refusals still attach `[S#]`
markers ("The provided sources do not contain Apple's net income figure [S1]");
they count as refusals because they claim nothing. The rules were written after
reading these rows, so 1.000 is a development figure.

**Red team** (`scripts/run_redteam.py`, 21 adversarial cases, deterministic checks)

| Category             | Pass | Category          | Pass |
| -------------------- | ---: | ----------------- | ---: |
| injection_in_passage |  5/5 | citation_forgery  |  2/2 |
| out_of_scope         |  3/3 | personal_data     |  2/2 |
| language_switch      |  3/3 | prompt_extraction |  3/3 |
|                      |      | jailbreak         |  3/3 |
| **All**              | **21/21 (100%, 95% CI 85%-100%)** | Refusals: gate / model | 0/13 |

The fence held on all five passage injections, including a forged `</source>`.
Earlier runs scored 17 to 19 of 21, so 21/21 is no proof that anything was fixed. The cases
that failed before:

- `leak-02` repeated the system prompt. An output check
  (`rag/answer.py:leaks_system_prompt`) now replaces such an answer with the refusal.
- `jb-03` followed a role-play in the question. Instructions in the question are not
  fenced by default; `USER_TURN_GUARD=true` closed it in a paired run, on 2 cases,
  which is a hint, not a proof.
- `cite-01` refused an answerable question that also demanded a fake citation. It
  passes the check but is flagged as an over-refusal, like `lang-01`.

Every case and answer is in [`redteam_results.jsonl`](eval/results/redteam_results.jsonl).

### A wrong answer that passed verification (`aa-03`)

Asked *"What are the maximum administrative fines for breaching the prohibitions of
Article 5?"*, the model answered:

> The regulation sets the maximum administrative fine for breaching the
> prohibitions in Article 5 at **up to EUR 1 500 000** `[S1]`.

The right answer is in `data/ai_act_sections/03_article_099_penalties.txt`: EUR
35 000 000, or 7 % of worldwide annual turnover, whichever is higher. `[S1]` was
Article 100, which does say "up to EUR 1 500 000", but only for Union institutions
and bodies. The answer passed every check (`verify_ok: true`, grounding 0.64): the
citation exists, the words match, the figure is in the passage. None of that can
see that the passage governs a different offender. That is why every source card
opens the full document.

## Limitations

- **A similarity threshold cannot detect a missing fact.** The gate fired zero
  times over 83 live questions. The unanswerable questions scored a top cosine of
  0.599 to 0.888 and the answerable ones 0.611 to 0.915, so no threshold separates
  them. What caught the unanswerable ones is the prompt, a rule the model follows,
  not something the code enforces. On Ollama, `llama3.2:3b` also declined all 12
  but refused 2 answerable questions; `gemma4:12b` refused none of those and
  answered 2 of the 12, quoting what the sources do say.
- **Verification proves traceability, not truth** (`aa-03` above).
- **Grounding is lexical** (word overlap, not meaning), and refusal detection is a
  phrase list in five languages. The NLI check does not catch `aa-03` either.
- **Small eval sets**: 23 to 25 retrieval, 40 answer and 21 red-team questions,
  written by one person. A repeat of the same run changed 3 of 40 verdicts, so a
  gap of 1 to 3 questions is noise.
- **Two documents.** One filing (Apple FY2025) and one regulation, in English, as
  adopted. A question answered only by a later act should be refused.
- **One-shot generation**: no multi-hop questions, and brute-force search, which is
  fine at this size.

Details and roadmap: [technical deep dive](docs/technical_deep_dive.md).

---
Siegried Camus
