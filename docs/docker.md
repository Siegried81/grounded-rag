# Running with Docker

Compose starts the Streamlit app and a Qdrant server for vector search. The API, the
bundled Ollama and ingestion are optional profiles.

You need Docker with Compose v2.24 or newer. On Windows with WSL, turn on Docker Desktop's
WSL integration. Copy `.env.example` to `.env` and add your keys: they are read at run
time and never enter the image.

## 1. Build the image and the indexes

```bash
docker compose build
docker compose --profile local-llm up -d ollama
docker compose --profile local-llm exec ollama ollama pull nomic-embed-text
docker compose --profile tools --profile local-llm run --rm ingest --corpus ai_act_sections
docker compose --profile tools --profile local-llm run --rm ingest --corpus filings_sections
docker compose --profile tools --profile local-llm run --rm ingest --corpus filings_statements
```

After a later ingest, restart what is running: the app and the API both keep the old
index in memory.

```bash
docker compose --profile api restart app api
```

## 2. Run the app

| You want | Command |
|---|---|
| Hosted LLM, Ollama on your machine for embeddings | `OLLAMA_URL_IN_DOCKER=http://host.docker.internal:11434 docker compose up -d app` |
| Everything local | `docker compose --profile local-llm up -d`, then `ollama pull gemma4:12b` in the `ollama` service, with `LLM_PROVIDER=ollama` in `.env` |
| API and React UI | build `web/dist` (below), then `docker compose --profile api up -d api` |
| One question from the CLI | `docker compose run --rm app python cli.py ask --corpus ai_act_sections "Which AI practices are prohibited?"` |

Streamlit is on http://localhost:8502 and the API on http://localhost:8002 (`UI_PORT` and
`API_PORT` change them). `gemma4:12b` wants a GPU; without one, use `llama3.2:3b` and
`OLLAMA_LLM_MODEL=llama3.2:3b`.

The image has no Node, so build the React UI on the host first:

```bash
cd web && npm install && npm run build && cd ..
docker compose build
```

**Both ports are open to this machine only**, because every question spends LLM quota.
Before opening one to a network, edit its `ports:` line and set
`ASK_RATE_LIMIT_PER_MINUTE`.

## Qdrant

The app and the API upload each corpus to Qdrant on their first question, which takes
about a second. There is nothing to load by hand. Qdrant is not published on the host.

- **Without it:** `VECTOR_INDEX=numpy` in `.env`. Answers use the same passages.
- **Another server:** set `QDRANT_URL_IN_DOCKER`, and `QDRANT_API_KEY` if it needs one.
- **Old data:** each new build of a corpus gets its own collection, and old ones stay. To
  clear them, `docker compose --profile api down`, remove the `qdrant_data` volume
  (`docker volume ls` shows its full name) and start again.

## Addresses inside a container

In a container, `localhost` is the container itself, so Compose ignores `OLLAMA_URL` and
`QDRANT_URL` from `.env`:

| Service | Default | To change it |
|---|---|---|
| Ollama | `http://ollama:11434` | `OLLAMA_URL_IN_DOCKER` |
| Qdrant | `http://qdrant:6333` | `QDRANT_URL_IN_DOCKER` |

An Ollama running inside WSL must be started with `OLLAMA_HOST=0.0.0.0` to be reachable.

## Why it is built this way

- **Lock file:** the image installs `requirements.lock`, the versions CI tests. Refresh it
  with `uv pip compile requirements.txt --python-version 3.12 --python-platform x86_64-manylinux_2_28 -o requirements.lock`.
- **Unprivileged user** (uid 10001), and corpora mounted read-only.
- **`.dockerignore`** keeps secrets, indexes, logs and private files out of the image.
- **Named volumes** for indexes, logs, Qdrant and Ollama models, so they survive a
  rebuild.
- **Ingest is a separate one-shot service:** the web container never builds an index at
  start-up.
