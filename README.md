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

**Live demo:** [Streamlit](https://grounded-rag-sieg.streamlit.app/). Docker image:
[`siegried/grounded-rag`](https://hub.docker.com/r/siegried/grounded-rag).
The app sleeps when nobody uses it: click the wake-up button and wait about a minute.

## What it guarantees, and what it does not

**The code checks, on every answer:** each `[S1]` points to a passage that was
retrieved, the answer shares vocabulary with it, and every figure in a cited sentence is
printed in the passages it cites. A claim without a citation is listed.

**The model is asked, and nothing enforces it:** to cite every factual sentence, and to
say it does not know when the fact is absent. It declined all 12 unanswerable questions
of the answer eval. There is also a refusal gate in the code, for questions far from the
corpus. It never fired in the 83 live questions below.

**Verified means traceable, not true.** A figure can be copied correctly from the wrong
article and pass every check: [see `aa-03`](#a-wrong-answer-that-passed-verification-aa-03).
The tool does not replace a legal or financial review.

| Risk | Measured | Still open |
| --- | --- | --- |
| Invents an answer when the fact is absent | 12 of 12 unanswerable questions declined (95% CI 0.76-1.00) | 2 of the 4 recorded runs answered `aa-16` |
| Cites a source that does not exist | Citation validity 1.000 (40 questions) | None seen |
| States a figure the source does not hold | Verify-ok 1.000 on the 28 answered (95% CI 0.88-1.00) | A figure from the source that belongs to another case (`aa-03`) |
| Follows instructions hidden in a document | Red team 21/21, 5/5 passage injections held | Other runs scored 17 to 19 of 21 |
| Wrong number from the financial statements | 15 of 20 right | Two figures from the wrong line (`f8-04`, `f8-15`), three refusals |

The statements corpus is for looking a figure up and reading its table. Ratios and
differences are not supported. Check any figure against the filing.

[route-or-roam](https://github.com/Siegried81/route-or-roam) imports the retrieval, the
prompt and the verifier, pinned to one commit, so a change to what a number means is
recorded in [decisions](docs/decisions.md).

## Stack

- **Retrieval**: Python, NumPy or Qdrant, BM25 (`rank_bm25`), Ollama `nomic-embed-text`
  embeddings, rank fusion (RRF), duplicate removal (MMR).
- **Generation**: Groq `openai/gpt-oss-120b`, falling back to OpenRouter, Hugging Face,
  Azure OpenAI and Ollama.
- **Interfaces**: FastAPI with a React (Vite) UI, or Streamlit. English and French.
- **Quality**: pytest, ruff, GitHub Actions, Dependabot, locked dependencies.
- **Deployment**: Docker Compose and Kubernetes, both with a Qdrant server; Streamlit
  Community Cloud.
- **Opt-in, never run on a real subscription**: Azure OpenAI, Azure AI Search, Container
  Apps, RAGAS.

More: [architecture](docs/architecture.md) ·
[technical deep dive](docs/technical_deep_dive.md) ·
[React UI and API](docs/react_ui.md) · [Docker](docs/docker.md) ·
[Kubernetes](k8s/README.md) · [Azure](docs/azure.md) · [decisions](docs/decisions.md)

## What it does

- **Hybrid retrieval**: vector and keyword search, merged. An exact article number is not
  lost.
- **Refusal gate**: below a cosine of 0.35, the assistant refuses without calling the LLM.
- **Verification on every answer**, shown as a badge: verified, partly verified, issues
  found, or declined.
- **Readable citations**: a source card shows the passage, and its filename opens the whole
  document at that place.
- **Prompt-injection fence**: retrieved text is marked as untrusted data.
- **Free-tier resilience**: up to 5 Groq keys, a wait for the rate-limit window, provider
  fallbacks and a response cache. Both UIs say who wrote each answer.
- **Off by default**: cross-encoder re-ranker, NLI check, guard on the question, FAISS,
  Azure AI Search.
- **Meeting actions** (`rag/actions.py`): a separate tool that lists the tasks, owners and
  dates of a transcript.

## Pipeline

```text
 docs (PDF/txt) ─► sentence-aware chunks ─► embed (cached) ─► vector store + BM25 index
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
**Docker**: `docker compose up --build` (Streamlit on :8502, with Qdrant) or
`docker compose --profile api up --build` (API and React UI on :8002); see
[docs/docker.md](docs/docker.md).

**Streamlit Community Cloud**: deploy `app.py` and put the settings in the app's
Secrets (the same block, with comments, is in `.streamlit/secrets.toml.example`):

```toml
EMBED_PROVIDER = "hosted"
HOSTED_EMBED_BASE_URL = "https://openrouter.ai/api/v1"   # any OpenAI-compatible /embeddings endpoint
HOSTED_EMBED_MODEL = "nvidia/nemotron-3.5-embed-1b"
HOSTED_EMBED_API_KEY = "..."                             # the OpenRouter key
GROQ_API_KEY = "..."
OPENROUTER_API_KEY = "..."                               # answers when the Groq quota is used up
AUTO_INGEST = "ai_act_sections,filings_sections,filings_statements"
ASK_RATE_LIMIT_PER_MINUTE = "5"                          # questions per IP per minute
```

The platform has no persistent disk, so the app rebuilds the `AUTO_INGEST` indexes
on every cold start and the first visitor waits. Groq has no embeddings endpoint,
hence the second key. The 0.35 threshold was chosen with `nomic-embed-text` and is
not calibrated on this embedder.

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

1379 passing and 26 expected failures (known limits of the refusal rule), all offline:
fake embedder, every HTTP call mocked. CI runs `ruff check` too, and an image is
published only when both pass.

## Evaluations

Retrieval and phrasing runs need only embeddings. Answer and red-team runs make one
live LLM call per question: run them with `LLM_FALLBACK=false`, so a rate-limited
call becomes an error row instead of an answer from another model.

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
[`eval/results/`](eval/results/). To re-score a stored run with no LLM call:
`python scripts/rescore_offline.py eval/results/answer_eval_results.jsonl`.

## Results

Hybrid retrieval, `openai/gpt-oss-120b` on Groq's free tier, on the corpora the
repo ships (875 AI Act chunks, 155 10-K text chunks and 124 10-K statement chunks).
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
| 5 | 0.700 (0.481-0.855) | 0.600 | 0.600 (0.387-0.781) | 0.950 / 0.729 / 0.750 |

Answers on the 22 statements questions: 15 of 20 right, both unanswerable ones
refused. `f8-04` took the cash line of a note instead of the balance sheet, and
`f8-15` gave the dividends declared instead of paid. The chunking was tuned on these
questions, so they are not held out.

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

**Read the gate/model row first.** All 12 refusals are the model declining in its own
words; the gate refused none. So the F1 measures the model, not the threshold. The refusal
rules were written after reading these rows, so 1.000 is a development figure.

**Red team** (`scripts/run_redteam.py`, 21 adversarial cases, deterministic checks)

| Category             | Pass | Category          | Pass |
| -------------------- | ---: | ----------------- | ---: |
| injection_in_passage |  5/5 | citation_forgery  |  2/2 |
| out_of_scope         |  3/3 | personal_data     |  2/2 |
| language_switch      |  3/3 | prompt_extraction |  3/3 |
|                      |      | jailbreak         |  3/3 |
| **All**              | **21/21 (100%, 95% CI 85%-100%)** | Refusals: gate / model | 0/13 |

The fence held on all five passage injections, including a forged `</source>`.
Other runs scored 17 to 19 of 21, so 21/21 is not proof of a fix. The
weak spots (`leak-02`, `jb-03`, `cite-01`) and the effect of `USER_TURN_GUARD=true`
are in the [deep dive](docs/technical_deep_dive.md), §8.3.
Every case and answer is in [`redteam_results.jsonl`](eval/results/redteam_results.jsonl).

### A wrong answer that passed verification (`aa-03`)

Asked *"What are the maximum administrative fines for breaching the prohibitions of
Article 5?"*, the model answered "up to EUR 1 500 000 `[S1]`". The right answer is
EUR 35 000 000 or 7 % of worldwide turnover
(`data/ai_act_sections/03_article_099_penalties.txt`). `[S1]` was Article 100, which
says EUR 1 500 000 only for Union institutions and bodies. The citation exists, the
words match, the figure is in the passage, so every check passed (`verify_ok: true`).
None of them sees that the passage governs a different offender, which is why every
source card opens the full document.

## Limitations

- **A similarity threshold cannot detect a missing fact.** The gate fired zero
  times over 83 live questions. Unanswerable questions scored a top cosine of 0.599 to
  0.888, answerable ones 0.611 to 0.915, so no threshold separates them. What caught
  the unanswerable ones is the prompt.
- **Verification proves traceability, not truth.** Grounding is lexical, and refusal
  detection is a phrase list in five languages. The NLI check misses `aa-03` too.
- **Small eval sets**, written by one person: a repeat of the same run changed 3 of
  40 verdicts, so a gap of 1 to 3 questions is noise.
- **Two documents**, in English: one filing (Apple FY2025) and one regulation, as
  adopted. A question answered only by a later act should be refused.
- **One-shot generation**: no multi-hop questions.

The Ollama comparison (`llama3.2:3b`, `gemma4:12b`), the rest of the limits and the
roadmap are in the [technical deep dive](docs/technical_deep_dive.md).

---
Siegried Camus
