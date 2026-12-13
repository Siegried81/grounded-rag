"""The Dockerfile replaces the base image's pip before it installs anything.

python:3.12-slim ships an old pip that a security scanner flags, and pip stays
in the published image. The upgrade must be an exact pin (reproducible builds)
and must run before the lock is installed, or the old pip does the install.
"""

import re
from pathlib import Path

DOCKERFILE = Path(__file__).resolve().parent.parent / "Dockerfile"
PIN = re.compile(r'pip install "pip==(\d+)\.(\d+)(?:\.\d+)?"')


def _text() -> str:
    """The Dockerfile without its comment lines.

    A comment that quotes an install command would otherwise be found instead
    of the instruction itself.
    """
    lines = DOCKERFILE.read_text(encoding="utf-8").splitlines()
    return "\n".join(line for line in lines if not line.lstrip().startswith("#"))


def test_pip_is_pinned_to_an_exact_release():
    match = PIN.search(_text())
    assert match, "Dockerfile must upgrade pip with an exact pin: pip install \"pip==X.Y\""
    # 25.3 is the first release with the tarfile-extraction fix (CVE-2025-8869).
    assert (int(match.group(1)), int(match.group(2))) >= (25, 3), match.group(0)


def test_pip_is_upgraded_before_the_lock_is_installed():
    text = _text()
    match = PIN.search(text)
    assert match, "no pinned pip upgrade in the Dockerfile"
    assert match.start() < text.index("pip install -r requirements.lock")


def test_env_files_are_kept_out_of_the_image_at_any_depth():
    # Docker matches a bare `.env` at the context root only; `COPY . .` would
    # otherwise ship a nested web/.env.local into the public Docker Hub image.
    lines = {
        line.strip()
        for line in (DOCKERFILE.parent / ".dockerignore").read_text(encoding="utf-8").splitlines()
    }
    assert {"**/.env", "**/.env.*", "!.env.example"} <= lines


def test_editor_and_agent_folders_stay_out_of_the_image():
    # .claude/worktrees/* are full checkouts with their own .env files.
    lines = {
        line.strip()
        for line in (DOCKERFILE.parent / ".dockerignore").read_text(encoding="utf-8").splitlines()
    }
    assert {".claude/", ".vscode/"} <= lines


def test_render_binds_the_port_before_building_the_indexes():
    # An ingest chained before Streamlit kept the port closed for minutes, so
    # the deploy could time out; the app builds AUTO_INGEST itself instead.
    import yaml

    svc = yaml.safe_load((DOCKERFILE.parent / "render.yaml").read_text(encoding="utf-8"))["services"][0]
    assert "ingest" not in svc["dockerCommand"]
    env = {e["key"]: e.get("value") for e in svc["envVars"]}
    assert set(env["AUTO_INGEST"].split(",")) == {"ai_act_sections", "filings_sections", "filings_statements"}
