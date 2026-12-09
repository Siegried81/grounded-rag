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
