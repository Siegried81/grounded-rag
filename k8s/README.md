# grounded-rag on Kubernetes

A learning port of `docker-compose.yml` to Kubernetes: the Streamlit app (8501), the
FastAPI API (8002), the index builder as a Job, and an Ollama Deployment (11434).

Is k8s needed here? No. One RAG app belongs on Compose or a PaaS. This port is for
practising the objects: Deployment, Service, Job, PVC, Secret.

## What maps to what

| Compose | Kubernetes |
|---|---|
| `app` service (Streamlit 8501) | Deployment + Service `rag-app` |
| `api` service (uvicorn 8002) | Deployment + Service `rag-api` |
| `ingest` one-shot (`restart: no`) | Job `rag-ingest` |
| `ollama` service (11434) | Deployment + Service `rag-ollama` |
| `.env` file | Secret `rag-secrets` |
| named volume `rag_index` | PVC `rag-index` |
| named volume `rag_logs` | PVC `rag-logs` |
| named volume `ollama_models` | PVC `rag-ollama-models` |

`ingest` becomes a Job, not a Deployment: a Job runs to completion and stops, which
is the "build the index once" shape. A Deployment would restart it forever.

Compose mounted `./data` read-only. Here the data is assumed baked into the image; if
you keep corpora outside, add a read-only PVC mounted at `/app/data`.

Every container sets requests and limits. The app, the api and the Job request 256Mi
and 100m CPU, with a cap of 2Gi and 2 CPUs. With the three indexes loaded the app and
the api used 78 to 103 MB, and about 710 MB with `RERANKER=cross_encoder`. The Job
peaked at 87 MB building the largest corpus with 768-dim vectors. `rag-ollama` requests
1Gi with a cap of 12Gi and 4 CPUs, room for `gemma4:12b` (8 GB) and its context cache.
On a smaller node, lower that cap and use `llama3.2:3b`. A model that doesn't fit gets
the pod killed, and `kubectl describe pod` then shows `OOMKilled`. A Job killed while
it writes an index leaves that corpus with no index, rather than half of two builds;
run the Job again with `kubectl delete job rag-ingest && kubectl apply -f grounded-rag.yaml`.

`rag-index` and `rag-logs` are ReadWriteOnce PVCs mounted by three pods (the Job, the
app, the api). A ReadWriteOnce volume mounts on one node only, so those pods carry the
label `rag-data: shared` and a required podAffinity on `kubernetes.io/hostname`: on a
multi-node cluster they all go to the same node. The app and the api therefore can't
spread across nodes; a ReadWriteMany storage class would lift that.

`rag-ollama` runs as uid 10001 with its models at `/home/ollama/.ollama`, where
Compose still runs Ollama as root on `/root/.ollama`. A `rag-ollama-models` volume
filled by an older manifest, when Ollama ran as root, stays root-owned on kind:
Ollama lists the models but `ollama pull` fails with "permission denied". Start
that volume over; this deletes every pulled model, so pull them again afterwards:

```bash
kubectl delete deploy/rag-ollama pvc/rag-ollama-models
kubectl apply -f grounded-rag.yaml
kubectl rollout status deploy/rag-ollama
kubectl exec deploy/rag-ollama -- ollama pull nomic-embed-text   # the default embedder; skip if EMBED_PROVIDER is hosted
kubectl exec deploy/rag-ollama -- ollama pull gemma4:12b         # your OLLAMA_LLM_MODEL (llama3.2:3b on a CPU-only host), if you generate locally
kubectl exec deploy/rag-ollama -- ollama list                    # both listed before sending traffic
```

The indexes live on `rag-index` and survive this. With the default Ollama embedder,
every question fails at retrieval with an `embedding` error until it is back, and no
fallback applies. Until the generation model is back, a question either fails or,
with `LLM_FALLBACK` on and a hosted key set, goes with its passages to the next
provider in the fallback order.

## Run it locally with kind

```bash
kind create cluster --name rag
docker build -t siegried/grounded-rag:latest ..
kind load docker-image siegried/grounded-rag:latest --name rag

kubectl create secret generic rag-secrets --from-env-file=../.env

# Apply everything at once; the Job builds the three indexes onto the shared rag-index
# volume. The app and api come up alongside it (their health probes don't check the
# index), so wait for the Job before sending traffic: queries error until the index
# exists.
kubectl apply -f grounded-rag.yaml
kubectl exec deploy/rag-ollama -- ollama pull nomic-embed-text   # the default embedder; skip if EMBED_PROVIDER is hosted
kubectl wait --for=condition=complete job/rag-ingest --timeout=600s
kubectl get pods

kubectl port-forward svc/rag-api 8002:8002   # http://localhost:8002
kubectl port-forward svc/rag-app 8501:8501   # http://localhost:8501

kind delete cluster --name rag
```

Both Services are ClusterIP, so nothing is reachable from outside the cluster
except through `port-forward`. Before adding an Ingress for `rag-api`, set
`ASK_RATE_LIMIT_PER_MINUTE` (and `RAG_API_KEY` for script-only use) on it: every
ask spends LLM quota (see `docs/react_ui.md`).

## Check the manifests before applying them

```bash
kubectl apply --dry-run=client -f grounded-rag.yaml
```

Even a client dry run asks an API server for its resource types, so run it after
`kind create cluster --name rag`. With no cluster it fails with "connection refused"
on `localhost:8080`, which says nothing about the manifests.
