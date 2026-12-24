# grounded-rag - cite or refuse

## Quick reference

- **Source code, Dockerfile, issues:** https://github.com/Siegried81/grounded-rag
- **Maintained by:** Siegried81
- **Also on:** GitHub Container Registry, `ghcr.io/siegried81/<image>`
- **Architecture:** `linux/amd64`

## Supported tags

- `latest`: the current `main` branch
- `sha-xxxxxxx`: one specific commit, the tag to pin
- `X.Y.Z` and `X`: for tagged releases; there is none yet

## What is it?

Retrieval-augmented question answering where every claim cites a passage you can read, or the assistant refuses. Hybrid BM25 + dense retrieval, citation and figure verification, Streamlit and FastAPI UIs. The corpora are the EU AI Act and Apple's FY2025 10-K (`ai_act_sections`, `filings_sections`, `filings_statements`); ingest each one you need.

The image runs the Streamlit UI on 8501 by default and the API on 8002 with another command.

## How to use this image

```bash
docker run -d -p 127.0.0.1:8501:8501 -v rag_index:/app/index -e GROQ_API_KEY=... siegried/grounded-rag
# open http://localhost:8501

# build the index once (persisted in the named volume)
docker run --rm -v rag_index:/app/index -e GROQ_API_KEY=... siegried/grounded-rag \
  python cli.py ingest --corpus ai_act_sections
```

## Environment variables

None are required to start the UI. Secrets are never baked into the image: pass them
at run time with `-e NAME=value` or `--env-file .env` (see `.env.example` in the repo).

| Variable | Purpose |
|---|---|
| `LLM_PROVIDER` | `groq`, `openrouter`, `huggingface`, `azure_openai` or `ollama` |
| `GROQ_API_KEY` | Groq key (free tier is enough) |
| `OPENROUTER_API_KEY` | OpenRouter key |
| `HF_TOKEN` | Hugging Face token, adds it to the fallback chain (paid from your credits) |
| `OLLAMA_URL` | Ollama server, e.g. `http://host.docker.internal:11434` |
| `EMBED_PROVIDER` | embedding backend: `ollama`, `hosted`, `azure_openai` or `sentence_transformers` |
| `VECTOR_INDEX` | `numpy` (default, in the process) or `qdrant` with `QDRANT_URL`; the repo's Compose file runs a Qdrant server |
| `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_DEPLOYMENT`, `AZURE_OPENAI_EMBED_DEPLOYMENT` | Azure OpenAI, see `docs/azure.md` in the repository |

## Volumes

- `/app/index`: vector + BM25 index (keep it in a named volume)
- `/app/logs`: query logs
- `/app/data`: your documents, mount read-only

## License

See the LICENSE file in the source repository, if any. Check that your use complies
with the licenses of the software the image contains.
