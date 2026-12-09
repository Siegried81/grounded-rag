# Container image for the grounded RAG assistant (Streamlit UI + CLI).
#
# Why it is built this way:
# - python:3.12-slim: small Debian base with wheels available for every
#   dependency in requirements.txt (numpy, pypdf...), so no compiler is needed.
# - requirements.lock is copied and installed BEFORE the source code, so editing
#   code only rebuilds the last, cheap layer instead of reinstalling packages.
#   It pins every runtime package (and its dependencies) to the versions CI
#   tests; requirements.txt stays the readable list of what is supported.
#   pytest, httpx, pyyaml, ruff and debugpy are in requirements-dev.txt,
#   which the image never installs.
# - The app runs as an unprivileged user: a compromised dependency or a prompt
#   gone wrong cannot write outside the folders that user owns.
# - Secrets (.env), the local venv, built indexes, caches and logs are excluded
#   by .dockerignore; indexes and logs live in volumes (see docker-compose.yml),
#   so the image stays reproducible and never contains an API key.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    STREAMLIT_SERVER_HEADLESS=true

WORKDIR /app

# Dependency layer: cached until requirements.lock changes.
# The pip bundled with python:3.12-slim lags behind and carries known CVEs, and
# it stays in the final image, so it is replaced by a pinned release first.
# Pinned rather than "latest" so two builds of the same commit stay identical;
# tests/test_dockerfile.py keeps the pin in place.
COPY requirements.lock .
RUN pip install "pip==26.3" \
    && pip install -r requirements.lock

# Non-root user. index/ and logs/ are created and owned by it so the named
# volumes mounted there inherit that ownership on first use.
RUN useradd --create-home --uid 10001 app \
    && mkdir -p /app/index /app/logs /app/data \
    && chown -R app:app /app/index /app/logs

# Source layer: changes often, so it comes last.
COPY --chown=app:app . .

USER app

EXPOSE 8501

# Streamlit exposes a lightweight liveness endpoint; python is used instead of
# curl because the slim image does not ship curl.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=4).status == 200 else 1)"]

# Streamlit listens on $PORT when a platform sets one (Render does), 8501
# otherwise. `exec` keeps Streamlit as PID 1 so it receives SIGTERM directly
# on `docker stop`, which the shell form would otherwise swallow.
CMD exec python -m streamlit run app.py --server.port="${PORT:-8501}" --server.address=0.0.0.0
