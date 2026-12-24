# Architecture

One page on how the parts fit. Details are in the
[technical deep dive](technical_deep_dive.md).

## Ingestion (offline)

1. **Chunk** (`rag/smart_chunk.py`): documents become passages of whole sentences, or of
   whole table rows for the financial statements.
2. **Embed** (`rag/embed.py`, `rag/cache.py`): passages become vectors, through Ollama,
   a hosted model, Azure OpenAI or an in-process model. Unchanged text is never embedded
   twice.
3. **Index**: vectors go to `rag/store.py`, keywords to `rag/lexical.py` (BM25), both
   under `index/<corpus>`.

## Question (`cli.py`, `app.py`, `api/main.py` + `web/`)

4. **Retrieve** (`rag/retrieve.py`): vector and keyword rankings are merged (RRF), then
   near-duplicates are dropped (MMR).
5. **Gate**: if no passage reaches a cosine of 0.35, the assistant refuses and the LLM is
   not called.
6. **Answer** (`rag/answer.py`, `rag/llm.py`): one LLM call. Each passage is fenced as
   untrusted data, and the model must cite `[S1]`, `[S2]`.
7. **Verify** (`rag/verify.py`): citations, figures and wording are checked against the
   cited passages, with no LLM.

## What refuses, and what does not

The gate only catches questions far from the corpus: it never fired over 83 live
questions, because cosine measures the topic, not whether the fact is there. The model
refuses in practice, by following the prompt. Every report prints
`refusals: gate / model` for that reason.

Verification shows where an answer comes from, not that it is true. In `aa-03` a fine was
quoted correctly from the wrong article ([deep dive](technical_deep_dive.md), §8.2). That
is why every source card opens the whole document.

## Vector search

The store keeps every vector in memory and does the scoring. `VECTOR_INDEX` picks who
proposes the passages:

- **`numpy`** (default): exact search in the process. No server, and the fastest at this
  size.
- **`qdrant`**: a Qdrant server, used by Compose and Kubernetes. Same passages as `numpy`
  on every eval question.
- **`faiss`, `azure_search`**: off by default.

The scores come from the store in every case, so the refusal threshold means the same
thing everywhere.
