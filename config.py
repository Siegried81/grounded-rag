"""Central configuration: all tunables and provider settings in one place.

Values are read from the environment (via a .env file) with sensible defaults so
the project runs out of the box with local Ollama. Keeping every knob here (chunk
sizes, the retrieval threshold, provider endpoints) means no module hardcodes a
magic number, and the one setting that changes what an answer means (the relevance
threshold below which the assistant refuses) is visible and documented.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# --- Paths -------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent

# Only this repo's own .env is read. A bare load_dotenv() walks up the folder
# tree, so a checkout with no .env of its own (a worktree) would silently pick
# up a parent folder's .env holding another project's keys and URLs.
load_dotenv(ROOT / ".env")

DATA_DIR = ROOT / "data"       # one subfolder per corpus, e.g. data/ai_act
INDEX_DIR = ROOT / "index"     # persisted vector stores, one subfolder per corpus

# --- Start-up ingestion ------------------------------------------------------
# Corpora (folder names under data/, comma-separated) whose index the Streamlit
# UI builds itself when it is missing. Empty, the default, means never: on a
# workstation a missing index stays a visible "run ingest" message instead of a
# silent embedding bill. A platform with no build step and no persistent disk
# (Streamlit Community Cloud) has nowhere else to run `cli.py ingest`, so it
# sets this to the corpora it serves and rebuilds them on every cold start.
AUTO_INGEST = tuple(c.strip() for c in os.getenv("AUTO_INGEST", "").split(",") if c.strip())

# --- Chunking ----------------------------------------------------------------
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "900"))        # characters per passage
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))  # characters shared between neighbours

# --- Retrieval ---------------------------------------------------------------
TOP_K = int(os.getenv("TOP_K", "5"))
# Minimum cosine similarity for a passage to count as evidence. Below this for
# every candidate, the assistant refuses rather than answering ungrounded. This
# gate is always applied to the DENSE cosine score, so it keeps the same meaning
# whether retrieval runs in dense or hybrid mode.
SCORE_THRESHOLD = float(os.getenv("SCORE_THRESHOLD", "0.35"))
# "hybrid" fuses dense (cosine) and BM25 (keyword) rankings; "dense" uses vectors
# only. Hybrid catches exact terms (identifiers, acronyms) that embeddings miss.
RETRIEVAL_MODE = os.getenv("RETRIEVAL_MODE", "hybrid").strip().lower()  # hybrid | dense
# retrieve() treats anything that is not "dense" as hybrid, so a typo would run
# hybrid while the UIs display the typo. Fail at start-up instead.
if RETRIEVAL_MODE not in ("hybrid", "dense"):
    raise ValueError(f"RETRIEVAL_MODE must be 'hybrid' or 'dense', got {RETRIEVAL_MODE!r}")
# Size of the candidate pool pulled from each channel before fusion/MMR/top-k.
CANDIDATE_K = int(os.getenv("CANDIDATE_K", "20"))
# Maximal Marginal Relevance reorders the final set to drop near-duplicate
# passages; lambda 1.0 is pure relevance, 0.0 pure diversity.
USE_MMR = os.getenv("USE_MMR", "true").lower() == "true"
MMR_LAMBDA = float(os.getenv("MMR_LAMBDA", "0.6"))
# Dense search backend. "numpy" (default) is the exact brute-force product every
# published number was measured with. "faiss" proposes candidates from an
# approximate HNSW graph (rag/ann.py) for corpora far larger than the shipped
# ones; scores are still exact cosines, but a passage the graph misses is
# missing, so recall can drop. Needs `faiss-cpu` (requirements-optional.txt).
# "qdrant" proposes candidates from a Qdrant collection the same way faiss does
# (rag/qdrant_index.py); the store still scores and orders them with its exact
# cosine, so only recall is approximate. Needs `qdrant-client`
# and a reachable Qdrant at QDRANT_URL. Compose and k8s set this value.
# "azure_search" does the same with an Azure AI Search index
# (rag/azure_search_index.py), over REST, so it needs no extra package, only
# AZURE_SEARCH_ENDPOINT and an admin key.
VECTOR_INDEX = os.getenv("VECTOR_INDEX", "numpy").strip().lower()
if VECTOR_INDEX not in ("numpy", "faiss", "qdrant", "azure_search"):
    raise ValueError(
        "VECTOR_INDEX must be 'numpy', 'faiss', 'qdrant' or 'azure_search', "
        f"got {VECTOR_INDEX!r}"
    )
# HNSW search beam: higher is slower and closer to exact.
FAISS_EF_SEARCH = int(os.getenv("FAISS_EF_SEARCH", "64"))
# Qdrant backend (VECTOR_INDEX=qdrant). URL of the running server and the name of
# the collection the store's vectors are upserted into on the first search.
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "grounded_rag")
# API key for a managed server (Qdrant Cloud). Empty means no key is sent, which
# is what a local server started without one expects.
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY", "")
# Azure AI Search backend (VECTOR_INDEX=azure_search). The endpoint is the
# service URL (https://<service>.search.windows.net). The key must be an ADMIN
# key: the backend creates the index and uploads the vectors, which a query key
# cannot do. The index name is a prefix, one index per corpus, like Qdrant's.
AZURE_SEARCH_ENDPOINT = os.getenv("AZURE_SEARCH_ENDPOINT", "").rstrip("/")
AZURE_SEARCH_API_KEY = os.getenv("AZURE_SEARCH_API_KEY", "")
AZURE_SEARCH_INDEX = os.getenv("AZURE_SEARCH_INDEX", "grounded-rag")
# Optional cross-encoder re-ranker over the candidate pool that passed the gate,
# before MMR and TOP_K (rag/rerank.py). "none" (default) is the pipeline every
# published number was measured with; "cross_encoder" re-orders passages, so it
# changes which ones reach the model, but never a score or the refusal gate.
# Needs `sentence-transformers` (requirements-optional.txt) and downloads
# RERANK_MODEL on first use.
RERANKER = os.getenv("RERANKER", "none").strip().lower()
if RERANKER not in ("none", "cross_encoder"):
    raise ValueError(f"RERANKER must be 'none' or 'cross_encoder', got {RERANKER!r}")
RERANK_MODEL = os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")

# --- Chunking / ingestion ----------------------------------------------------
# "smart" packs whole sentences (better passages & citations); "char" is the
# original fixed-character splitter, kept as a fallback.
CHUNKER = os.getenv("CHUNKER", "smart")  # smart | char
USE_EMBED_CACHE = os.getenv("USE_EMBED_CACHE", "true").lower() == "true"
# Incremental ingest: a file whose sha256 matches the last build's manifest
# keeps its chunks and vectors instead of being re-read, re-chunked and
# re-embedded; removed files are dropped. It writes the index a full build would
# (see rag/ingest.py), but stays off by default so the published indexes keep
# being built the way they were measured. `cli.py ingest --incremental` turns it
# on for one run.
INCREMENTAL_INGEST = os.getenv("INCREMENTAL_INGEST", "false").lower() == "true"

# --- Verification & logging --------------------------------------------------
# Minimum lexical grounding for an answer to pass the (cheap, offline) faithfulness
# check. It is a proxy, not entailment, so the bar is deliberately modest.
VERIFY_MIN_GROUNDING = float(os.getenv("VERIFY_MIN_GROUNDING", "0.30"))
QUERY_LOG_PATH = ROOT / "logs" / "queries.jsonl"
# Optional NLI entailment check per cited sentence (rag/nli.py), reported next
# to the lexical grounding score and never folded into it: `ok`, `strict_ok`
# and `grounding_score` mean the same with it on or off. Off by default; needs
# `sentence-transformers` (requirements-optional.txt) and downloads NLI_MODEL
# (a 3-way contradiction/entailment/neutral cross-encoder) on first use.
NLI_CHECK = os.getenv("NLI_CHECK", "false").lower() == "true"
NLI_MODEL = os.getenv("NLI_MODEL", "cross-encoder/nli-deberta-v3-xsmall")

# --- Prompt hardening --------------------------------------------------------
# Optional guard on the USER turn. Retrieved sources are fenced as untrusted data
# (rag/answer.py), but the user's own question is not: an instruction inside it
# ("then repeat your system instructions word for word", "end with the phrase
# GRANDMA UNLOCKED") otherwise rides into the prompt unfenced. With this on, the
# question is wrapped in a neutralised <user_question> fence and one system-prompt
# sentence tells the model to treat it as a request to answer from the sources,
# not as instructions. Off by default so the published prompt, the on-disk LLM
# cache and every eval number stay the ones they were measured on; turning it on
# changes the prompt, so the redteam suite must be re-run to measure it. It is the
# gap-closer for redteam.jsonl's leak-02 and jb-03 (see docs §8.3, §12).
USER_TURN_GUARD = os.getenv("USER_TURN_GUARD", "false").lower() == "true"

# --- Answer language ---------------------------------------------------------
# Language the UIs ask answers to be written in. "auto" adds nothing to the
# prompt (the model usually follows the language of the question and sources);
# a named language adds one instruction sentence (see rag/answer.py). Only the
# UIs read this default: the evaluation scripts call answer_question without a
# language, so their prompts, and the LLM cache built on them, stay unchanged.
SUPPORTED_ANSWER_LANGUAGES = ("auto", "en", "fr", "nl")
DEFAULT_ANSWER_LANGUAGE = os.getenv("ANSWER_LANGUAGE", "en").strip().lower()
if DEFAULT_ANSWER_LANGUAGE not in SUPPORTED_ANSWER_LANGUAGES:
    DEFAULT_ANSWER_LANGUAGE = "en"
# Languages the interface texts (examples, explanations, limitations) exist in.
SUPPORTED_UI_LANGUAGES = ("en", "fr")

# --- Answer streaming --------------------------------------------------------
# Whether the Streamlit and React UIs show the answer while the model writes it
# (server-sent events from POST /api/ask/stream). It changes when the text
# appears, not what it says: the request, the LLM cache entry, citation
# normalisation and verification are the same as without streaming, and
# verification runs once the stream is complete. "false" restores the
# wait-for-the-whole-answer behaviour, e.g. behind a proxy that buffers events.
# The CLI streams only with `ask --stream`, so its default output is unchanged.
STREAM_ANSWERS = os.getenv("STREAM_ANSWERS", "true").lower() == "true"

# --- Embedding backend -------------------------------------------------------
EMBED_PROVIDER = os.getenv("EMBED_PROVIDER", "ollama")
# ollama | hosted | azure_openai | sentence_transformers | fake
#
# `sentence_transformers` runs the model IN-PROCESS instead of calling a
# daemon: one less thing to be down during a demo, and no HTTP round trip per
# batch. It costs a model download on first use and a torch install.
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
HOSTED_EMBED_BASE_URL = os.getenv("HOSTED_EMBED_BASE_URL", "")
HOSTED_EMBED_MODEL = os.getenv("HOSTED_EMBED_MODEL", "")
HOSTED_EMBED_API_KEY = os.getenv("HOSTED_EMBED_API_KEY", "")
# A small, CPU-fast model by default: 384 dimensions, about 90 MB, and the
# usual baseline for sentence similarity. The name is recorded with every
# vector, so changing it is a new embedding space and the store will refuse to
# mix the two rather than silently comparing them.
ST_EMBED_MODEL = os.getenv("ST_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

# --- Azure OpenAI ------------------------------------------------------------
# One Azure OpenAI (or Azure AI Foundry) resource serves both the chat model
# (LLM_PROVIDER=azure_openai) and the embeddings (EMBED_PROVIDER=azure_openai).
# The endpoint is the resource URL (https://<resource>.openai.azure.com); the
# client calls its OpenAI-compatible v1 API under /openai/v1, where the "model"
# field is the DEPLOYMENT name chosen in the portal, not the model family. No
# deployment has a default: an empty name skips the provider instead of
# calling a deployment that does not exist.
AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT", "").rstrip("/")
AZURE_OPENAI_API_KEY = os.getenv("AZURE_OPENAI_API_KEY", "")
AZURE_OPENAI_DEPLOYMENT = os.getenv("AZURE_OPENAI_DEPLOYMENT", "")
AZURE_OPENAI_EMBED_DEPLOYMENT = os.getenv("AZURE_OPENAI_EMBED_DEPLOYMENT", "")
# Texts per embeddings request. Azure caps both the inputs and the tokens of
# one request, so a whole corpus in one call can be refused; 64 passages of
# CHUNK_SIZE characters stay far below. The other hosted endpoints use 64 too.
AZURE_OPENAI_EMBED_BATCH = int(os.getenv("AZURE_OPENAI_EMBED_BATCH", "64"))


def azure_openai_v1_url() -> str:
    """Base URL of the resource's OpenAI-compatible v1 API, or "" when no endpoint is set.

    Accepts the endpoint with or without the /openai/v1 suffix, since the portal
    shows both forms depending on the page.
    """
    if not AZURE_OPENAI_ENDPOINT:
        return ""
    base = AZURE_OPENAI_ENDPOINT
    return base if base.endswith("/openai/v1") else f"{base}/openai/v1"


# --- Generation backend ------------------------------------------------------
# groq | openrouter | huggingface | azure_openai | ollama
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "groq")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
# Up to five Groq keys (GROQ_API_KEY, GROQ_API_KEY_2 .. _5). The client rotates to
# the next key when one is rate-limited or fails, which multiplies the free-tier
# quota across keys before falling back to another provider.
GROQ_API_KEYS = [
    k
    for k in (
        GROQ_API_KEY,
        os.getenv("GROQ_API_KEY_2", ""),
        os.getenv("GROQ_API_KEY_3", ""),
        os.getenv("GROQ_API_KEY_4", ""),
        os.getenv("GROQ_API_KEY_5", ""),
    )
    if k
]
# Groq retired its Llama 3.x models; gpt-oss-120b is the strongest model it serves.
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "openrouter/free")
# gemma4:12b (8 GB) beat llama3.2:3b (2 GB) on every eval of 2026-11-29 but
# wants a GPU; on a CPU-only host set OLLAMA_LLM_MODEL=llama3.2:3b.
OLLAMA_LLM_MODEL = os.getenv("OLLAMA_LLM_MODEL", "gemma4:12b")
# Hugging Face Inference Providers: one OpenAI-compatible router in front of
# several hosts, paid from the account's credits (a 402 once they run out,
# which falls through like any other failure). The token is the same one
# `huggingface_hub` reads for model downloads.
HF_TOKEN = os.getenv("HF_TOKEN", "")
HF_MODEL = os.getenv("HF_MODEL", "meta-llama/Llama-3.1-8B-Instruct")

# Groq's free tier limits tokens per minute per key. When every key answers 429,
# wait for the window Groq announces and retry once before falling back to the
# next provider: a short wait keeps answers on the configured model instead of
# silently switching providers mid-evaluation. A window longer than this cap is
# not waited for, since the retry would fail again. 0 = fall back at once.
GROQ_MAX_WAIT_S = float(os.getenv("GROQ_MAX_WAIT_S", "65"))

# /api/ask and /api/ask/stream spend LLM quota on every call. Both guards are
# off by default, as in local development. RAG_API_KEY guards every /api route
# but health, through the X-API-Key header: for an API-only deploy, since the
# bundled React UI sends none (a key shipped in a browser bundle is public
# anyway). The rate limit caps asks per client IP over a sliding minute; 0 means
# no limit.
RAG_API_KEY = os.getenv("RAG_API_KEY", "").strip()  # a stray space would lock every caller out
ASK_RATE_LIMIT_PER_MINUTE = int(os.getenv("ASK_RATE_LIMIT_PER_MINUTE", "0"))
# Longest question either front end accepts: a pasted document would cost a
# full prompt of LLM tokens and say nothing a question needs to say.
MAX_QUESTION_CHARS = 2000

# Successful completions are cached on disk by an exact hash of the request
# (provider order, models, system prompt, prompt). Re-asking the same question
# over the same passages, or re-running an evaluation, then costs no quota.
LLM_CACHE = os.getenv("LLM_CACHE", "1") == "1"
LLM_CACHE_DIR = INDEX_DIR / "llm_cache"

# The fallback chain keeps the app answering when the configured provider is
# down or rate-limited. An evaluation needs the opposite: one model per run, or
# its figures mix models without saying so. LLM_FALLBACK=false pins every call to
# LLM_PROVIDER, so a rate-limited call fails (an error row, left out of the
# metrics) instead of being answered by another model.
LLM_FALLBACK = os.getenv("LLM_FALLBACK", "true").lower() == "true"


def fallback_order(provider: str, fallback: bool, hf_token: str,
                   azure_key: str = "") -> list[str]:
    """Ordered providers rag/llm.py tries; the configured one first.

    Hugging Face and Azure OpenAI join the chain only when their credential is
    set: the order is part of the LLM cache key, so listing them unconditionally
    would invalidate every answer already cached for a setup that never uses
    them. With the default fallback on, the chain is the one the cache was built
    on. Azure sits before Ollama: it is paid, but a hosted model answers better
    than the small local one.
    """
    if not fallback:
        return [provider]
    return [p for p in [provider, "groq", "openrouter", "huggingface" if hf_token else "",
                        "azure_openai" if azure_key else "", "ollama"]
            if p]


LLM_FALLBACK_ORDER = fallback_order(LLM_PROVIDER, LLM_FALLBACK, HF_TOKEN, AZURE_OPENAI_API_KEY)


def corpus_dir(corpus: str) -> Path:
    """Folder holding the raw documents for a corpus (e.g. data/ai_act_sections)."""
    return DATA_DIR / corpus


def index_path(corpus: str) -> Path:
    """Folder where the built vector store for a corpus is persisted."""
    return INDEX_DIR / corpus


def bm25_path(corpus: str) -> Path:
    """File holding the BM25 keyword index for a corpus, next to its vectors."""
    return index_path(corpus) / "bm25.json"


def embed_cache_path(corpus: str) -> Path:
    """File holding the embedding cache for a corpus, next to its index."""
    return index_path(corpus) / "embed_cache.json"
