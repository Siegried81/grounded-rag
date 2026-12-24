# grounded-rag on Kubernetes

The Compose setup, ported to Kubernetes to practise its objects. One RAG app does not
need Kubernetes: Compose or a PaaS is enough.

| Compose | Kubernetes |
|---|---|
| `app` (Streamlit, 8501) | Deployment + Service `rag-app` |
| `api` (8002) | Deployment + Service `rag-api` |
| `qdrant` (6333) | Deployment + Service `rag-qdrant` |
| `ollama` (11434) | Deployment + Service `rag-ollama` |
| `ingest`, one-shot | Job `rag-ingest` |
| `.env` | Secret `rag-secrets` |
| volumes | PVCs `rag-index`, `rag-logs`, `rag-qdrant`, `rag-ollama-models` |

The corpora are baked into the image.

## Run it with kind

```bash
kind create cluster --name rag
docker build -t siegried/grounded-rag:latest ..
kind load docker-image siegried/grounded-rag:latest --name rag
kubectl create secret generic rag-secrets --from-env-file=../.env

kubectl apply -f grounded-rag.yaml
kubectl rollout status deploy/rag-ollama
kubectl exec deploy/rag-ollama -- ollama pull nomic-embed-text   # skip if EMBED_PROVIDER is hosted
kubectl wait --for=condition=complete job/rag-ingest --timeout=600s

kubectl port-forward svc/rag-api 8002:8002   # http://localhost:8002
kubectl port-forward svc/rag-app 8501:8501   # http://localhost:8501

kind delete cluster --name rag
```

Wait for the Job before asking anything: until it ends there is no index. If it failed
because the embedding model was not there yet, run it again:

```bash
kubectl delete job rag-ingest && kubectl apply -f grounded-rag.yaml
```

After a later ingest, `kubectl rollout restart deploy/rag-app deploy/rag-api`: both keep
the old index in memory.

## Good to know

- **Access:** the Services are only reachable inside the cluster, or through
  `port-forward`. Before adding an Ingress, set `ASK_RATE_LIMIT_PER_MINUTE`, since every
  question spends LLM quota.
- **Qdrant settings:** `VECTOR_INDEX`, `QDRANT_URL` and `OLLAMA_URL` are set in
  `grounded-rag.yaml` and win over the Secret. Edit them there.
- **One node:** `rag-index` and `rag-logs` can be mounted on one node only, so the Job, the
  app and the api are kept together by a podAffinity.
- **Memory:** the app and the api use about 100 MB, or 710 MB with the cross-encoder, for a
  limit of 2Gi. Ollama may take 12Gi, for `gemma4:12b`. On a small node, lower that limit
  and use `llama3.2:3b`. A pod killed for memory shows `OOMKilled` in
  `kubectl describe pod`.
- **Unprivileged:** every pod runs as a normal user, with no added rights.
- **Old Ollama volume:** if `ollama pull` says "permission denied", the volume was filled by
  an older manifest that ran as root. Start it over. This deletes the pulled models, so
  pull them again afterwards:

  ```bash
  kubectl delete deploy/rag-ollama pvc/rag-ollama-models
  kubectl apply -f grounded-rag.yaml
  ```

- **Checking the file:** `kubectl apply --dry-run=client -f grounded-rag.yaml` needs a
  running cluster. "Connection refused" means there is none.
