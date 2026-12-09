# Architecture (overview)

A one-page map of the engine. The full reference is in
[`technical_deep_dive.md`](technical_deep_dive.md).

## Pipeline

**Ingestion (offline, `rag/ingest.py`)**

1. **Chunk** (`rag/smart_chunk.py`): documents are split into sentence-aware
   passages (`chunk.py` is a fixed-character fallback). A file that opens with a
   `Context:` line (the flattened financial statements) is packed by whole rows,
   with its context, title and column line on every chunk. PDFs are chunked page by
   page so a citation can name a page.
2. **Embed** (`rag/embed.py` + `rag/cache.py`): chunk texts become vectors via an
   `Embedder` (Ollama, hosted, in-process sentence-transformers, Azure OpenAI or a
   fake). An on-disk cache means unchanged passages are never re-embedded.
3. **Index**: vectors go into a NumPy cosine store (`rag/store.py`) and a BM25
   keyword index (`rag/lexical.py`), both saved under `index/<corpus>`.

**Query (`cli.py`, `app.py` Streamlit, `api/main.py` FastAPI + `web/` React)**

4. **Retrieve** (`rag/retrieve.py`): the question is embedded; dense cosine and BM25
   rankings are fused (RRF) and diversified (MMR), both in `rag/fusion.py`.
5. **Answer** (`rag/answer.py` + `rag/llm.py`): the surviving passages go to the LLM
   in one call, each wrapped in a `<source>` fence that marks it as untrusted data.
   The model must answer only from them and cite `[S1]`, `[S2]`, ... Other markers
   (`【S1】`) are normalised to `[S1]`. The LLM client rotates Groq keys, waits for an
   announced rate-limit reset, falls back across providers and caches responses.
6. **Verify** (`rag/verify.py`): on every answer, each `[S#]` is checked to be real,
   a lexical grounding score is computed, and every figure a cited sentence states
   must appear in the sources it cites.

**Evaluation (`scripts/`)**: retrieval metrics (`run_eval.py`, `rag/metrics.py`),
answer-level metrics (`run_answer_eval.py`, `rag/answer_metrics.py`), a red-team
suite (`run_redteam.py`) and a phrasing check (`run_phrasing_eval.py`). The first and
last need only embeddings; the other two make one live LLM call per question. Every
rate is printed with a 95% Wilson interval (`rag/stats.py`), and each live run writes
its per-question rows to `logs/`.

## Cite or refuse

The refusal gate is anchored to the **dense cosine**: if no passage reaches
`SCORE_THRESHOLD` (default 0.35), the assistant returns `REFUSAL_MESSAGE` instead of
answering, whatever the retrieval mode. The gate is per query: once one dense hit
clears it, hybrid mode also lets in passages BM25 found on its own, whatever their
cosine (that is how an exact article number gets through). Each passage carries its
dense cosine as `score` and a `score_source` (`dense`, `bm25` or `both`). The
threshold is the one setting that changes what an answer means: too low gives
confident but ungrounded text, too high refuses answerable questions. It lives in
`config.py`, was chosen with `nomic-embed-text` and is not calibrated on any other
embedding model.

**What the gate does not do.** It has never fired over 83 live questions: cosine
measures topic, not whether a fact is present, so no threshold separates answerable
from unanswerable questions. What refuses in practice is the model following the
"answer only from the sources" instruction, so both live reports print `refusals:
gate / model` beside every refusal metric (deep dive, §8.2).

**What verification does not do.** `rag/verify.py` checks that a citation exists,
points inside the retrieved set, shares vocabulary with the answer and carries every
figure the sentence states. None of that checks truth. The worked example is `aa-03`
([deep dive](technical_deep_dive.md) §8.2): a fine quoted correctly from the wrong
article's scope, `verify_ok: true`. It is why a source card's filename opens the
whole cited document, not just the excerpt.

## Why a NumPy store, not a vector DB

A corpus here is hundreds to a few thousand chunks. Brute-force cosine takes a few
milliseconds, needs no server, deploys with the repo and is easy to inspect and test.
The `VectorStore` interface (`add`, `search`, `save`, `load`) is small enough to
re-implement on another backend. Three exist, all off by default: `VECTOR_INDEX=faiss`
(`rag/ann.py`) lets an HNSW graph propose the candidates while the store keeps
scoring them, `VECTOR_INDEX=qdrant` (`rag/qdrant_index.py`) does the same with a
Qdrant server, and `VECTOR_INDEX=azure_search` (`rag/azure_search_index.py`) with an
Azure AI Search index. All three go through one scoring step,
`VectorStore._score_rows`.
