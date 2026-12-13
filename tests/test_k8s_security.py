"""Every pod in the k8s manifests runs as an unprivileged user.

A security scanner flags a container that may run as root. The app images set
their own uid, but a third-party image such as ollama defaults to root, so the
manifest has to say runAsNonRoot itself. A volume mounted under /root would
then be out of reach, which is why that path is checked too.
"""

from pathlib import Path

import pytest
import yaml

K8S = Path(__file__).resolve().parent.parent / "k8s"
TEMPLATED = {"Deployment", "StatefulSet", "DaemonSet", "Job"}


def _pod_spec(doc: dict) -> dict | None:
    """The pod spec a workload creates, or None for a kind that runs no pod.

    A kind not listed here that still carries a pod template (ReplicaSet, a List
    of workloads) fails loudly: skipped, it would leave its pods unchecked.
    """
    kind = doc.get("kind")
    if kind in TEMPLATED:
        return doc["spec"]["template"]["spec"]
    if kind == "CronJob":
        return doc["spec"]["jobTemplate"]["spec"]["template"]["spec"]
    if kind == "Pod":
        return doc["spec"]
    if kind == "List" or "template" in (doc.get("spec") or {}):
        raise ValueError(f"{kind} {doc.get('metadata', {}).get('name')}: teach _pod_spec this kind")
    return None


def _pods() -> list[tuple[str, dict]]:
    """(name, pod spec) for every workload in k8s/*.yaml."""
    pods = []
    for path in sorted(K8S.glob("*.yaml")):
        for doc in yaml.safe_load_all(path.read_text(encoding="utf-8")):
            spec = _pod_spec(doc) if doc else None
            if spec is not None:
                pods.append((f"{path.name}:{doc['kind']}/{doc['metadata']['name']}", spec))
    return pods


def _containers(pod: dict) -> list[dict]:
    """Init containers run in the same pod, with the same rights, so they count."""
    return pod.get("initContainers", []) + pod["containers"]


PODS = _pods()


def test_the_manifests_hold_workloads():
    """Without this, a moved k8s/ folder would leave every check below empty."""
    assert PODS, f"no workload found under {K8S}"


def _effective(pod: dict, container: dict, key: str):
    """A securityContext field as the kubelet reads it: the container's own
    value wins, the pod's applies otherwise."""
    own = (container.get("securityContext") or {}).get(key)
    return own if own is not None else (pod.get("securityContext") or {}).get(key)


@pytest.mark.parametrize(("name", "pod"), PODS, ids=[n for n, _ in PODS])
def test_every_container_runs_as_non_root(name, pod):
    """The scanner's finding: a container whose image defaults to root."""
    for container in _containers(pod):
        assert _effective(pod, container, "runAsNonRoot") is True, (
            f"{name}: container {container['name']} may run as root"
        )


@pytest.mark.parametrize(("name", "pod"), PODS, ids=[n for n, _ in PODS])
def test_every_container_has_a_numeric_non_root_uid(name, pod):
    """runAsNonRoot alone only works when the image's USER is a number other
    than 0. ollama's is root, so without a uid the kubelet refuses to start it."""
    for container in _containers(pod):
        uid = _effective(pod, container, "runAsUser")
        assert isinstance(uid, int) and not isinstance(uid, bool) and uid > 0, (
            f"{name}: container {container['name']} has runAsUser {uid!r}"
        )


@pytest.mark.parametrize(("name", "pod"), PODS, ids=[n for n, _ in PODS])
def test_no_volume_is_mounted_under_root_home(name, pod):
    """/root is mode 700, so a non-root user cannot reach a volume mounted there."""
    for container in _containers(pod):
        for mount in container.get("volumeMounts", []):
            path = mount["mountPath"]
            assert path != "/root" and not path.startswith("/root/"), (
                f"{name}: {path} is unreachable for a non-root user"
            )


def test_the_ollama_models_volume_is_mounted():
    """Keeps the check below from passing on nothing if the mount is renamed."""
    mounts = [
        m["mountPath"]
        for _, pod in PODS
        for c in _containers(pod)
        for m in c.get("volumeMounts", [])
        if m["mountPath"].endswith("/.ollama")
    ]
    assert len(mounts) == 1, f"expected one Ollama models mount, found {mounts}"


@pytest.mark.parametrize(("name", "pod"), PODS, ids=[n for n, _ in PODS])
def test_ollama_models_sit_in_its_home(name, pod):
    """Ollama keeps its key and models in $HOME/.ollama. If HOME and the mount
    drift apart, it writes to the image's filesystem, or to a path the
    unprivileged user cannot create, and the models volume goes unused."""
    for container in _containers(pod):
        home = {e["name"]: e.get("value") for e in container.get("env", [])}.get("HOME")
        for mount in container.get("volumeMounts", []):
            if mount["mountPath"].endswith("/.ollama"):
                assert home and mount["mountPath"] == f"{home.rstrip('/')}/.ollama", (
                    f"{name}: models at {mount['mountPath']} but HOME is {home!r}"
                )


@pytest.mark.parametrize(("name", "pod"), PODS, ids=[n for n, _ in PODS])
def test_every_container_meets_the_restricted_pod_security_standard(name, pod):
    """The rest of the "restricted" profile: no privilege escalation, no Linux
    capabilities, and the runtime's default seccomp filter. ollama had the first
    two; the app containers had none of them."""
    for container in _containers(pod):
        own = container.get("securityContext") or {}
        assert own.get("allowPrivilegeEscalation") is False, f"{name}: {container['name']}"
        assert (own.get("capabilities") or {}).get("drop") == ["ALL"], f"{name}: {container['name']}"
        seccomp = _effective(pod, container, "seccompProfile") or {}
        assert seccomp.get("type") == "RuntimeDefault", f"{name}: {container['name']}"


@pytest.mark.parametrize(("name", "pod"), PODS, ids=[n for n, _ in PODS])
def test_every_container_has_cpu_and_memory_bounds(name, pod):
    """Without a memory limit, Ollama loading gemma4:12b (8 GB) can take the
    whole node and get the app and api evicted with it. Requests let the
    scheduler place each pod; limits cap what one pod can take."""
    for container in _containers(pod):
        res = container.get("resources") or {}
        for kind in ("requests", "limits"):
            assert {"cpu", "memory"} <= (res.get(kind) or {}).keys(), (
                f"{name}: {container['name']} has no cpu/memory {kind}")


def test_pods_sharing_a_read_write_once_volume_land_on_one_node():
    """A ReadWriteOnce claim mounts on one node only, so every pod sharing it needs
    a required podAffinity, on the node hostname, that selects the other pods."""
    docs = [d for path in sorted(K8S.glob("*.yaml"))
            for d in yaml.safe_load_all(path.read_text(encoding="utf-8")) if d]
    rwo = {d["metadata"]["name"] for d in docs if d["kind"] == "PersistentVolumeClaim"
           and "ReadWriteOnce" in d["spec"]["accessModes"]}
    users = {}
    for d in docs:
        spec = _pod_spec(d)
        for v in (spec or {}).get("volumes", []):
            claim = v.get("persistentVolumeClaim", {}).get("claimName")
            if claim in rwo:
                users.setdefault(claim, []).append(d)
    shared = [d for pods in users.values() if len(pods) > 1 for d in pods]
    assert shared, "no ReadWriteOnce claim is shared: drop this test or the affinity"
    for d in shared:
        labels = d["spec"]["template"]["metadata"]["labels"]
        terms = (_pod_spec(d).get("affinity", {}).get("podAffinity", {})
                 .get("requiredDuringSchedulingIgnoredDuringExecution", []))
        name = d["metadata"]["name"]
        assert any(t["topologyKey"] == "kubernetes.io/hostname"
                   and t["labelSelector"]["matchLabels"].items() <= labels.items()
                   for t in terms), f"{name} can land on another node than its volume"
        others = [o for o in shared if o is not d]
        assert all(t["labelSelector"]["matchLabels"].items()
                   <= o["spec"]["template"]["metadata"]["labels"].items()
                   for t in terms for o in others), f"{name}'s affinity misses a pod"
