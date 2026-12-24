"""Compose and k8s really run Qdrant: a server, the setting, and one client version.

A deploy file that stops wiring it would fall back to NumPy with no visible error,
and a server that drifts from the client in the lock may refuse its requests.
"""

import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
COMPOSE = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
K8S = [d for d in yaml.safe_load_all((ROOT / "k8s/grounded-rag.yaml").read_text(encoding="utf-8")) if d]


def _deployment(name: str) -> dict:
    return next(d for d in K8S if d["kind"] == "Deployment" and d["metadata"]["name"] == name)


def test_compose_searches_through_its_own_qdrant():
    assert "volumes" in COMPOSE["services"]["qdrant"], "a recreated server would lose its points"
    assert "ports" not in COMPOSE["services"]["qdrant"], "it has no key: keep it off the host"
    for name in ("app", "api"):
        service = COMPOSE["services"][name]
        assert service["environment"]["VECTOR_INDEX"] == "${VECTOR_INDEX:-qdrant}"
        assert "http://qdrant:6333" in service["environment"]["QDRANT_URL"]
        assert service["depends_on"]["qdrant"]["condition"] == "service_healthy"


def test_k8s_searches_through_its_own_qdrant():
    service = next(d for d in K8S if d["kind"] == "Service" and d["metadata"]["name"] == "rag-qdrant")
    assert service["spec"]["ports"][0]["port"] == 6333
    # A rolling update would start a second server on the same storage folder.
    assert _deployment("rag-qdrant")["spec"]["strategy"]["type"] == "Recreate"
    for name in ("rag-app", "rag-api"):
        (container,) = _deployment(name)["spec"]["template"]["spec"]["containers"]
        env = {e["name"]: e["value"] for e in container["env"]}
        assert env["VECTOR_INDEX"] == "qdrant"
        assert env["QDRANT_URL"] == "http://rag-qdrant:6333"


def test_the_server_and_the_client_share_a_minor_version():
    lock = (ROOT / "requirements.lock").read_text(encoding="utf-8")
    client = re.search(r"^qdrant-client==(\d+\.\d+)\.", lock, re.M).group(1)
    images = [COMPOSE["services"]["qdrant"]["image"],
              _deployment("rag-qdrant")["spec"]["template"]["spec"]["containers"][0]["image"]]
    assert [re.search(r":v(\d+\.\d+)\.", i).group(1) for i in images] == [client, client]


def test_every_published_port_is_bound_to_this_machine():
    for name, service in COMPOSE["services"].items():
        for port in service.get("ports", []):
            assert port.startswith("127.0.0.1:"), f"{name} publishes {port} on every interface"
