"""requirements.lock pins every package that requirements.txt asks for.

The Dockerfile and CI install the lock, so a package added to requirements.txt
but missing from the lock would pass review and then be absent at run time.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _names(path: Path) -> set[str]:
    names = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith(("#", "-")):
            names.add(re.split(r"[<>=!~\[; ]", line, maxsplit=1)[0].lower().replace("_", "-"))
    return names


def test_lock_covers_every_requirement():
    missing = _names(ROOT / "requirements.txt") - _names(ROOT / "requirements.lock")
    assert not missing, f"not in requirements.lock: {sorted(missing)}"


def test_lock_pins_exact_versions():
    for line in (ROOT / "requirements.lock").read_text(encoding="utf-8").splitlines():
        if line and not line.startswith(("#", " ")):
            assert "==" in line, line


def test_lock_versions_meet_every_floor():
    # Dependabot raises the floors in requirements.txt without touching the lock,
    # which the Dockerfile and CI install: pypdf>=7.2.0 once shipped as 7.1.1.
    from packaging.requirements import Requirement

    pins = {}
    for line in (ROOT / "requirements.lock").read_text(encoding="utf-8").splitlines():
        if "==" in line and not line.startswith(("#", " ")):
            name, version = line.split("==", 1)
            pins[name.strip().lower().replace("_", "-")] = version.split(";")[0].strip()
    for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith(("#", "-")):
            continue
        req = Requirement(line)
        name = req.name.lower().replace("_", "-")
        assert name in pins, f"{name} is in requirements.txt but not in requirements.lock"
        assert req.specifier.contains(pins[name], prereleases=True), (
            f"requirements.lock pins {name}=={pins[name]}, outside {req.specifier}")
