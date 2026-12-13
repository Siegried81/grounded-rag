"""No key file reaches the Docker build context, at any depth.

The image carries the Docker Hub name, so whatever `COPY . .` takes from a
local checkout can be published. Git worktrees under `.claude/worktrees/`
hold their own `.env`, and a `.dockerignore` pattern without `**/` only
matches at the root of the context. The matcher below follows Docker's rules
(moby/patternmatcher): `*` and `?` stay inside one path segment, `**` spans
segments, a file is excluded when it or one of its parent folders matches,
and the last matching line wins, so `!` lines re-include.
"""

import re
from pathlib import Path

import pytest

DOCKERIGNORE = Path(__file__).resolve().parent.parent / ".dockerignore"


def _regex(pattern: str) -> re.Pattern:
    """Docker's translation of one .dockerignore pattern to a regex.

    shortcut: handles `*`, `?` and `**` only, not `[...]` classes, which the
    file does not use; add them here before a pattern needs one.
    """
    out, i = "", 0
    while i < len(pattern):
        c = pattern[i]
        if pattern.startswith("**/", i):
            out, i = out + "(.*/)?", i + 3
            continue
        if pattern.startswith("**", i):
            out, i = out + ".*", i + 2
            continue
        out += "[^/]*" if c == "*" else "[^/]" if c == "?" else re.escape(c)
        i += 1
    return re.compile(f"^{out}$")


def _rules() -> list[tuple[bool, re.Pattern]]:
    """(re-include?, regex) for every pattern line, in file order."""
    rules = []
    for line in DOCKERIGNORE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        negate = line.startswith("!")
        rules.append((negate, _regex(line.lstrip("!").strip("/"))))
    return rules


def _excluded(path: str) -> bool:
    """Whether Docker leaves `path` (relative to the context) out of the build."""
    parts = path.split("/")
    candidates = ["/".join(parts[: n + 1]) for n in range(len(parts))]
    excluded = False
    for negate, rx in _rules():
        if any(rx.match(c) for c in candidates):
            excluded = not negate
    return excluded


@pytest.mark.parametrize("path", [
    ".env",
    ".env.local",
    "web/.env",
    "api/.env.prod",
    ".claude/worktrees/fix-x/.env",
    ".claude/worktrees/fix-x/index/ai_act_sections/vectors.npy",
    ".claude/settings.local.json",
    ".vscode/settings.json",
    ".streamlit/secrets.toml",
    "web/.streamlit/secrets.toml",
    "web/node_modules/react/index.js",
])
def test_secrets_and_local_state_stay_out(path):
    assert _excluded(path), path


@pytest.mark.parametrize("path", [
    ".env.example",
    ".streamlit/secrets.toml.example",
    "app.py",
    "requirements.txt",
    "requirements.lock",
    "data/ai_act_sections/recital_001.txt",
    "web/dist/index.html",
])
def test_what_the_image_needs_stays_in(path):
    assert not _excluded(path), path
