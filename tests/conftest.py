"""
The gateway with stand-ins for everything around it: Kubernetes, Redis and the models.

They are connected the way the real ones are. A model only answers while its
deployment in the fake cluster is ready, so a test can stop, remove or break a model
and see what the gateway's clients get.
"""
import asyncio
import json
import os
import threading
from datetime import datetime, timedelta, timezone

os.environ["PEAG_API_KEYS"] = "test-key,second-key"  # read when the gateway is imported

import httpx
import pytest
from fastapi.testclient import TestClient
from kubernetes import client as k8s, config as kube_config
from kubernetes.client.rest import ApiException

import learning
import main
import scheduler
import state
from state import ModelState

AUTH = {"Authorization": "Bearer test-key"}
CPU_MODEL = {
    "modelName": "qwen2.5:1.5b", "hardware": "cpu", "coldStartBehaviour": "sse",
    "resources": {"requests": {"cpu": "500m", "memory": "2Gi"}},
}
GPU_MODEL = {
    "modelName": "llama3", "hardware": "gpu", "coldStartBehaviour": "sse",
    "resources": {"requests": {"cpu": "1", "memory": "6Gi"}, "limits": {"nvidia.com/gpu": "1"}},
}


class FakeRedis:
    def __init__(self):
        self.data = {}

    def get(self, key):
        return self.data.get(key)

    def set(self, key, value, ex=None):
        self.data[key] = value

    def lpush(self, key, value):
        self.data.setdefault(key, []).insert(0, value)

    def ltrim(self, key, start, end):
        self.data[key] = self.data.get(key, [])[start:end + 1]

    def lrange(self, key, start, end):
        return self.data.get(key, [])[start:end + 1]

    def hincrby(self, key, field, n):
        fields = self.data.setdefault(key, {})
        fields[field] = str(int(fields.get(field, 0)) + n)
        return int(fields[field])

    def hget(self, key, field):
        return self.data.get(key, {}).get(field)

    def hset(self, key, field, value):
        self.data.setdefault(key, {})[field] = value

    def hgetall(self, key):
        return dict(self.data.get(key, {}))

    def delete(self, *keys):
        for key in keys:
            self.data.pop(key, None)

    def incr(self, key):
        self.data[key] = str(int(self.data.get(key, 0)) + 1)
        return int(self.data[key])

    def decr(self, key):
        self.data[key] = str(int(self.data.get(key, 0)) - 1)

    def expire(self, key, seconds):
        pass


class FakeCluster:
    """The parts of the Kubernetes API the gateway uses, for ModelConfigs and model pods."""

    def __init__(self):
        self.configs = {"fast": dict(CPU_MODEL), "smart": dict(GPU_MODEL)}
        self.agents = {}            # AgentConfigs: name → spec
        self.deployments = {}
        self.services = set()
        self.created = []           # every deployment ever created, in order
        self.checks_until_ready = 1  # how often the gateway finds a new model still starting
        self.unschedulable = None   # the scheduler's message, if it can't place new pods
        self.room_for_one = False   # only one model fits; tiers that don't fit even alone:
        self.never_fits = set()
        self.down = False           # the API server doesn't answer

    # What tests do to the cluster
    def running(self, *tiers):
        """These models are up, and the gateway knows."""
        for tier in tiers:
            self._add(scheduler._build_deployment(tier, self.configs[tier]), checks=0)
            state.set_state(tier, ModelState.WARM)

    def stopping(self, tier, checks=2):
        """The model's pod is shutting down, for this many more checks."""
        self._add(scheduler._build_deployment(tier, self.configs[tier]), checks=checks)
        self.deployments[f"peag-{tier}"].metadata.deletion_timestamp = datetime.now(timezone.utc)

    def remove(self, tier):
        """What `peag set-model` does: the pod goes, and nobody tells the gateway."""
        del self.deployments[f"peag-{tier}"]

    def is_ready(self, tier):
        deployment = self.deployments.get(f"peag-{tier}")
        return bool(
            deployment and not deployment.metadata.deletion_timestamp
            and deployment.status.ready_replicas
        )

    def _add(self, deployment, checks):
        deployment.status = k8s.V1DeploymentStatus(ready_replicas=0 if checks else 1)
        deployment.checks = checks
        self.deployments[deployment.metadata.name] = deployment

    def cant_place(self, name):
        """The scheduler's message if the deployment's pod can't be placed, else None."""
        if self.unschedulable:
            return self.unschedulable
        others = [d for d in self.deployments if d != name]
        if name.removeprefix("peag-") in self.never_fits or (self.room_for_one and others):
            return "0/1 nodes are available: 1 Insufficient memory."
        return None

    def _answer(self):
        if self.down:
            raise ApiException(status=503, reason="the API server is down")

    # The Kubernetes API
    def get_namespaced_custom_object(self, name, plural, **_):
        self._answer()
        objects = self.agents if plural == "agentconfigs" else self.configs
        if name not in objects:
            raise ApiException(status=404)
        return {"metadata": {"name": name}, "spec": objects[name]}

    def list_namespaced_custom_object(self, **_):
        self._answer()
        return {"items": [{"metadata": {"name": n}, "spec": s} for n, s in self.configs.items()]}

    def read_namespaced_deployment(self, name, **_):
        self._answer()
        deployment = self.deployments.get(name)
        if not deployment:
            raise ApiException(status=404)
        if deployment.checks:
            deployment.checks -= 1
        elif deployment.metadata.deletion_timestamp:
            del self.deployments[name]
            raise ApiException(status=404)
        elif not self.cant_place(name):
            deployment.status.ready_replicas = 1
        return deployment

    def create_namespaced_deployment(self, body, **_):
        self._answer()
        if body.metadata.name in self.deployments:
            raise ApiException(status=409)
        self.created.append(body.metadata.name)
        self._add(body, checks=self.checks_until_ready)

    def delete_namespaced_deployment(self, name, **_):
        self._answer()
        if not self.deployments.pop(name, None):
            raise ApiException(status=404)

    def create_namespaced_service(self, body, **_):
        self._answer()
        if body.metadata.name in self.services:
            raise ApiException(status=409)
        self.services.add(body.metadata.name)

    def delete_namespaced_service(self, name, **_):
        self.services.discard(name)

    def list_namespaced_pod(self, label_selector, **_):
        self._answer()
        deployment = self.deployments.get(label_selector.removeprefix("app="))
        if not deployment:
            return k8s.V1PodList(items=[])
        scheduled = k8s.V1PodCondition(type="PodScheduled", status="True")
        if self.cant_place(deployment.metadata.name):
            scheduled = k8s.V1PodCondition(
                type="PodScheduled", status="False", reason="Unschedulable",
                message=self.cant_place(deployment.metadata.name),
                last_transition_time=datetime.now(timezone.utc) - timedelta(minutes=1),
            )
        return k8s.V1PodList(items=[k8s.V1Pod(
            metadata=k8s.V1ObjectMeta(name="pod"),
            spec=deployment.spec.template.spec,
            status=k8s.V1PodStatus(conditions=[scheduled]),
        )])


class OneAtATime:
    """The gateway calls Kubernetes from several threads; the API server handles each call whole."""

    def __init__(self, cluster):
        self.cluster = cluster
        self.lock = threading.Lock()

    def __getattr__(self, name):
        def call(*args, **kwargs):
            with self.lock:
                return getattr(self.cluster, name)(*args, **kwargs)
        return call


class FakeModels:
    """Answers the requests the gateway sends to the model pods and to the plain Ollama server."""

    def __init__(self, cluster):
        self.cluster = cluster
        self.requests = []   # (server, path, body)
        self.respond = None  # async (server, body) -> httpx.Response, to replace the normal reply
        self.web = {}        # pages on the internet: URL → text or httpx.Response
        self.fetched = []    # every URL anything asked for

    async def handle(self, request: httpx.Request) -> httpx.Response:
        self.fetched.append(str(request.url))
        if str(request.url) in self.web:
            page = self.web[str(request.url)]
            return page if isinstance(page, httpx.Response) else httpx.Response(200, text=page)
        server = request.url.host.split(".")[0].removeprefix("peag-")  # "fast", "smart" or "ollama"
        if server != "ollama" and not self.cluster.is_ready(server):
            raise httpx.ConnectError("connection refused", request=request)
        body = json.loads(request.content) if request.content else None
        self.requests.append((server, request.url.path, body))
        if self.respond:
            return await self.respond(server, body)
        if server == "ollama":
            return httpx.Response(404, json={"error": "model not found"})
        if request.url.path == "/v1/chat/completions":
            return sse_reply(body) if body.get("stream") else chat_reply(body)
        return httpx.Response(200, json={
            "model": body["model"], "message": {"role": "assistant", "content": "Hi!"}, "done": True,
        })


def chat_reply(body, text="Hi!"):
    return httpx.Response(200, json={
        "id": "1", "object": "chat.completion", "created": 1, "model": body["model"],
        "choices": [{"index": 0, "finish_reason": "stop",
                     "message": {"role": "assistant", "content": text}}],
    })


def sse_reply(body, words=("Hi", "!")):
    lines = [
        "data: " + json.dumps({
            "id": "1", "object": "chat.completion.chunk", "created": 1, "model": body["model"],
            "choices": [{"index": 0, "delta": {"content": word}, "finish_reason": None}],
        }) for word in words
    ]
    return httpx.Response(
        200, text="\n\n".join([*lines, "data: [DONE]", ""]),
        headers={"content-type": "text/event-stream"},
    )


@pytest.fixture(autouse=True)
def redis(monkeypatch):
    fake = FakeRedis()
    monkeypatch.setattr(state, "redis_client", fake)
    return fake


@pytest.fixture(autouse=True)
def cluster(monkeypatch, redis):
    fake = FakeCluster()
    monkeypatch.setattr(kube_config, "load_incluster_config", lambda: None)
    api_server = OneAtATime(fake)
    for api in ("AppsV1Api", "CoreV1Api", "CustomObjectsApi"):
        monkeypatch.setattr(k8s, api, lambda: api_server)
    monkeypatch.setattr(scheduler, "_last_failure", {})
    monkeypatch.setattr(scheduler, "_room_in_vain", {})
    monkeypatch.setattr(scheduler, "_in_use", scheduler.Counter())
    monkeypatch.setattr(learning, "_cache", (0.0, {}))
    monkeypatch.setattr(learning, "CACHE_SECONDS", 0)
    return fake


@pytest.fixture(autouse=True)
def models(monkeypatch, cluster):
    fake = FakeModels(cluster)

    async def handle(transport, request):
        return await fake.handle(request)

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle)
    return fake


@pytest.fixture(autouse=True)
def quick_waits(monkeypatch):
    """The gateway waits seconds between checks; here those are hundredths of a second."""
    sleep = asyncio.sleep
    monkeypatch.setattr(asyncio, "sleep", lambda delay, *args: sleep(delay / 500, *args))


@pytest.fixture
def gateway():
    """A client with a valid API key. The background tasks (idle watcher) don't run."""
    return TestClient(main.app, headers=AUTH)


@pytest.fixture
def ask(gateway):
    """Send a chat message the OpenAI way."""
    def send(model, prompt="Say hi", **options):
        body = {"model": model, "messages": [{"role": "user", "content": prompt}], **options}
        return gateway.post("/v1/chat/completions", json=body)
    return send


def pending(redis, tier):
    return int(redis.get(f"model:pending:{tier}") or 0)


@pytest.fixture
def served(gateway):
    """The gateway served on localhost:8000, as in its pod, for what calls it there (peag CLI)."""
    import time
    import uvicorn

    server = uvicorn.Server(uvicorn.Config(main.app, host="127.0.0.1", port=8000, log_level="warning", lifespan="off"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.01)
    yield "http://127.0.0.1:8000"
    server.should_exit = True
    thread.join(5)


FAKE_KUBECTL = """#!/bin/bash
# `kubectl exec ... deploy/peag-gateway -- cmd` runs cmd here; anything else is noted
if [ "$1 $2 $3 $4 $5" = "exec -i -n ai deploy/peag-gateway" ] && [ "$6" = "--" ]; then
  shift 6; exec "$@"
fi
echo "kubectl $*" >> "$KUBECTL_LOG"
"""


@pytest.fixture
def peag_cli(tmp_path, served):
    """Runs the real `peag` CLI, its kubectl a stand-in that runs gateway commands here."""
    import subprocess
    import sys
    from test_install_files import REPO

    cli = (REPO / "install.sh").read_text().split("<< 'CLISCRIPT'\n")[1].split("\nCLISCRIPT")[0]
    (tmp_path / "peag").write_text(cli)
    (tmp_path / "kubectl").write_text(FAKE_KUBECTL)
    (tmp_path / "kubectl").chmod(0o755)
    (tmp_path / "python").symlink_to(sys.executable)
    log = tmp_path / "kubectl.log"

    def run(*args, **env):
        result = subprocess.run(
            ["bash", tmp_path / "peag", *args], capture_output=True, text=True, cwd=tmp_path, stdin=subprocess.DEVNULL,
            env={"PATH": f"{tmp_path}:/usr/bin:/bin", "HOME": str(tmp_path), "PEAG_API_KEYS": "test-key, other",
                 "KUBECTL_LOG": str(log), "PEAG_POLL_SECONDS": "0.1", **env},
        )
        return result.returncode, result.stdout + result.stderr
    run.kubectl = lambda: log.read_text().splitlines() if log.exists() else []
    return run

