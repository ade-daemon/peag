"""Models start when they are needed and stop when they aren't."""
import asyncio
import os
import subprocess
import time

import httpx
import pytest

import main
import scheduler
import state
import watcher
from conftest import AUTH, chat_reply, pending
from state import ModelState

NO_MEMORY = "0/1 nodes are available: 1 Insufficient memory. preemption: none."


def data_lines(reply):
    return [line for line in reply.text.split("\n") if line.startswith("data: ")]


def ask_together(*models):
    """Send several requests at the same moment."""
    async def send():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(main.app), base_url="http://peag", headers=AUTH
        ) as http:
            return await asyncio.gather(*(
                http.post("/v1/chat/completions", json={
                    "model": m, "messages": [{"role": "user", "content": "Say hi"}],
                }) for m in models
            ))
    return asyncio.run(send())


# ── Starting ─────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("stream", [False, True])
def test_a_stopped_model_is_started(ask, cluster, redis, stream):
    reply = ask("fast", stream=stream)
    assert reply.status_code == 200 and "Hi" in reply.text
    assert cluster.created == ["peag-fast"]
    assert state.get_state("fast") == ModelState.WARM
    assert pending(redis, "fast") == 0


def test_a_stopped_model_is_started_for_open_webui(gateway, cluster):
    reply = gateway.post("/api/chat", json={"model": "fast", "messages": []})
    assert reply.json()["message"]["content"] == "Hi!"
    assert cluster.created == ["peag-fast"]


def test_requests_at_the_same_time_start_it_once(cluster):
    replies = ask_together("fast", "fast", "qwen2.5:1.5b", "peag-auto")
    assert [r.status_code for r in replies] == [200] * 4
    assert cluster.created == ["peag-fast"]


def test_a_slow_start_keeps_the_stream_open(ask, cluster, monkeypatch):
    monkeypatch.setattr(main, "STREAM_HOLD_SECONDS", 0)
    cluster.checks_until_ready = 3
    reply = ask("fast", stream=True)
    assert reply.headers["content-type"].startswith("text/event-stream")
    assert ": fast is starting" in reply.text  # a comment, which clients skip
    assert data_lines(reply)[-1] == "data: [DONE]"
    assert "error" not in reply.text


def test_a_model_can_be_set_to_answer_503_instead_of_waiting(ask, cluster):
    cluster.configs["fast"]["coldStartBehaviour"] = "503"
    reply = ask("fast")
    assert reply.status_code == 503 and reply.headers["retry-after"] == "30"
    assert cluster.created == ["peag-fast"]


def test_a_model_that_is_shutting_down_is_started_again_afterwards(ask, cluster):
    cluster.stopping("fast")
    assert ask("fast").status_code == 200
    assert cluster.created == ["peag-fast"]


@pytest.mark.parametrize("path", ["/v1/chat/completions", "/api/chat"])
def test_a_model_removed_behind_the_gateways_back_is_started_again(gateway, cluster, models, path):
    cluster.running("fast")
    cluster.remove("fast")  # peag set-model; the gateway still believes it runs
    body = {"model": "fast", "messages": [{"role": "user", "content": "Say hi"}]}
    assert gateway.post(path, json=body).status_code == 200
    assert cluster.created == ["peag-fast"]
    assert len(models.requests) == 1


# ── When a model can't start ─────────────────────────────────────────────────

@pytest.mark.parametrize("message, reason", [
    (NO_MEMORY, "not enough free memory (it asks for 6Gi)"),
    ("0/1 nodes are available: 1 Insufficient nvidia.com/gpu.", "no free GPU"),
    ("0/1 nodes are available: 1 Insufficient cpu.", "not enough free CPU (it asks for 1)"),
    ("0/1 nodes are available: 1 node(s) had untolerated taint.", "untolerated taint"),
])
@pytest.mark.parametrize("stream", [False, True])
def test_the_reason_is_explained(ask, cluster, redis, message, reason, stream):
    cluster.unschedulable = message
    reply = ask("smart", stream=stream)
    assert reply.status_code == 503
    assert reason in reply.json()["error"]["message"]
    assert cluster.deployments == {}  # or it would take the memory later, for nobody
    assert pending(redis, "smart") == 0


def test_open_webui_gets_the_reason_as_text(gateway, cluster):
    cluster.unschedulable = NO_MEMORY
    reply = gateway.post("/api/chat", json={"model": "smart", "messages": []})
    assert reply.status_code == 503 and "not enough free memory" in reply.json()["error"]


NEEDS_SMART = "Write a python function"
CHAT_APIS = pytest.mark.parametrize("path, options", [
    ("/v1/chat/completions", {}), ("/v1/chat/completions", {"stream": True}), ("/api/chat", {}),
])


@pytest.fixture
def auto(gateway):
    """Send a prompt to peag-auto."""
    def send(prompt, path="/v1/chat/completions", **options):
        messages = [{"role": "user", "content": prompt}]
        return gateway.post(path, json={"model": "peag-auto", "messages": messages, **options})
    return send


@CHAT_APIS
@pytest.mark.parametrize("prompt, running, runs", [
    ("Say hi", "smart", "llama3"), (NEEDS_SMART, "fast", "qwen2.5:1.5b"),
])
@pytest.mark.parametrize("message", [NO_MEMORY, "0/1 nodes are available: 1 Insufficient cpu."])
def test_auto_uses_the_running_model_if_the_other_doesnt_fit(
    auto, cluster, models, redis, path, options, prompt, running, runs, message
):
    cluster.running(running)
    cluster.unschedulable = message
    reply = auto(prompt, path, **options)
    assert reply.status_code == 200 and "Hi" in reply.text
    assert [(server, body["model"]) for server, _, body in models.requests] == [(running, runs)]
    assert list(cluster.deployments) == [f"peag-{running}"]
    assert pending(redis, "fast") == pending(redis, "smart") == 0


def test_everyone_waiting_gets_the_running_model(cluster, models):
    cluster.running("smart")
    cluster.unschedulable = NO_MEMORY
    assert [r.status_code for r in ask_together("peag-auto", "peag-auto", "peag-auto")] == [200] * 3
    assert [server for server, _, _ in models.requests] == ["smart"] * 3


@CHAT_APIS
def test_auto_doesnt_try_again_for_every_prompt(auto, cluster, models, path, options):
    cluster.running("smart")
    cluster.unschedulable = NO_MEMORY
    assert [auto("Say hi", path, **options).status_code for _ in range(3)] == [200] * 3
    assert cluster.created == ["peag-fast"]
    # Once there is room, it goes back to the model that suits the prompt
    cluster.unschedulable = None
    failed_at, reason = scheduler._last_failure["fast"]
    scheduler._last_failure["fast"] = (failed_at - 301, reason)  # five minutes ago
    assert auto("Say hi", path, **options).status_code == 200
    assert models.requests[-1][0] == "fast"


def test_auto_tries_again_once_the_running_model_has_stopped(auto, cluster, models):
    cluster.running("smart")
    cluster.unschedulable = NO_MEMORY
    auto("Say hi")
    cluster.remove("smart")
    state.set_state("smart", ModelState.COLD)
    cluster.unschedulable = None
    assert auto("Say hi").status_code == 200
    assert models.requests[-1][0] == "fast"


@CHAT_APIS
def test_auto_waits_for_the_other_model_if_that_is_starting(
    auto, cluster, models, monkeypatch, path, options
):
    cluster.running("smart")
    cluster.deployments["peag-smart"].status.ready_replicas = 0
    state.set_state("smart", ModelState.WARMING)
    cluster.unschedulable = NO_MEMORY
    gives_up_on_fast = scheduler.scale_to_zero

    async def then_smart_is_ready(model):
        await gives_up_on_fast(model)
        cluster.deployments["peag-smart"].status.ready_replicas = 1
    monkeypatch.setattr(scheduler, "scale_to_zero", then_smart_is_ready)
    assert auto("Say hi", path, **options).status_code == 200
    assert models.requests[-1][0] == "smart"


@CHAT_APIS
def test_auto_when_the_gateway_wrongly_believes_its_choice_is_running(auto, cluster, models, path, options):
    cluster.running("fast", "smart")
    cluster.remove("fast")
    cluster.unschedulable = NO_MEMORY
    assert auto("Say hi", path, **options).status_code == 200
    assert [server for server, _, _ in models.requests] == ["smart"]


@CHAT_APIS
def test_auto_explains_if_nothing_is_running(auto, cluster, path, options):
    cluster.unschedulable = NO_MEMORY
    reply = auto("Say hi", path, **options)
    assert reply.status_code == 503 and "not enough free memory" in reply.text
    assert cluster.created == ["peag-fast"]


@CHAT_APIS
@pytest.mark.parametrize("name", ["fast", "qwen2.5:1.5b"])
def test_a_model_asked_for_by_name_is_never_replaced(gateway, cluster, models, path, options, name):
    cluster.running("smart")
    cluster.unschedulable = NO_MEMORY
    body = {"model": name, "messages": [{"role": "user", "content": "Say hi"}], **options}
    for _ in range(2):
        reply = gateway.post(path, json=body)
        assert reply.status_code == 503 and "not enough free memory" in reply.text
    assert models.requests == []


def test_auto_still_reports_a_missing_gpu(auto, cluster):
    cluster.running("fast")
    cluster.unschedulable = "0/2 nodes are available: 1 Insufficient memory, 1 Insufficient nvidia.com/gpu."
    reply = auto(NEEDS_SMART)
    assert reply.status_code == 503 and "no free GPU" in reply.text


def test_everyone_waiting_gets_the_reason(cluster):
    cluster.unschedulable = NO_MEMORY
    for reply in ask_together("smart", "smart", "smart"):
        assert reply.status_code == 503
        assert "not enough free memory" in reply.json()["error"]["message"]


def test_the_reason_reaches_a_request_that_finds_the_model_gone(cluster):
    async def another_request_gives_up_first():
        await scheduler.spin_up("smart")
        await scheduler.stop_if_unschedulable("smart")
        await scheduler.check_startup("smart")
    cluster.unschedulable = NO_MEMORY
    with pytest.raises(scheduler.ModelDoesntFit, match="not enough free memory"):  # so peag-auto can fall back
        asyncio.run(another_request_gives_up_first())


def test_a_model_removed_while_it_starts(cluster):
    async def start_and_remove():
        await scheduler.spin_up("fast")
        cluster.remove("fast")
        await scheduler.check_startup("fast")
    with pytest.raises(scheduler.ModelUnavailable, match="stopped while it was starting"):
        asyncio.run(start_and_remove())


def test_a_failure_after_the_stream_began_is_reported_in_it(ask, cluster, monkeypatch):
    monkeypatch.setattr(main, "STREAM_HOLD_SECONDS", 0)
    cluster.unschedulable = NO_MEMORY
    reply = ask("smart", stream=True)
    assert '"error"' in data_lines(reply)[-1] and "not enough free memory" in data_lines(reply)[-1]


def test_kubernetes_not_answering(ask, gateway, cluster):
    cluster.down = True
    assert ask("fast").status_code == 503
    assert gateway.get("/v1/models").status_code == 503


# ── Replies ──────────────────────────────────────────────────────────────────

def test_the_models_own_errors_are_passed_on(ask, cluster, models):
    async def refuse(server, body):
        return httpx.Response(400, json={"error": "does not support tools"})
    cluster.running("fast")
    models.respond = refuse
    reply = ask("fast")
    assert (reply.status_code, reply.json()) == (400, {"error": "does not support tools"})


@pytest.mark.parametrize("error, status", [
    (httpx.ReadTimeout("silent"), 504), (httpx.RemoteProtocolError("gone"), 503), (httpx.ReadError("reset"), 503),
])
def test_a_model_that_fails_while_replying(ask, cluster, models, redis, error, status):
    async def fail(server, body):
        raise error
    cluster.running("fast")
    models.respond = fail
    assert ask("fast").status_code == status
    assert len(models.requests) == 1  # it may have done the work, so it isn't asked twice
    assert pending(redis, "fast") == 0


@pytest.mark.parametrize("error", [
    httpx.RemoteProtocolError("Server disconnected without sending a response."),
    httpx.ReadError("Connection reset by peer"),
])
@pytest.mark.parametrize("stopped_by", ["idle watcher", "peag set-model"])
def test_a_request_the_model_was_stopped_under_is_asked_again(ask, cluster, models, redis, error, stopped_by):
    first = True

    async def stopped(server, body):
        nonlocal first
        if not first:
            return chat_reply(body)
        first = False
        if stopped_by == "idle watcher":
            cluster.stopping("fast")    # its pod is still shutting down
        else:
            cluster.remove("fast")
        raise error
    cluster.running("fast")
    models.respond = stopped
    reply = ask("fast")
    assert reply.status_code == 200 and reply.json()["choices"][0]["message"]["content"] == "Hi!"
    assert cluster.created == ["peag-fast"] and len(models.requests) == 2
    assert pending(redis, "fast") == 0


def test_the_model_stops_when_the_client_hangs_up(cluster, models, redis):
    stopped = []

    async def write_forever(server, body):
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            stopped.append(server)
            raise

    async def request_then_hang_up():
        incoming = [{"type": "http.request", "body": b'{"model": "fast", "messages": []}'}]
        sent = []

        async def receive():
            if incoming:
                return incoming.pop()
            while not models.requests:
                await asyncio.sleep(1)
            return {"type": "http.disconnect"}

        async def send(message):
            sent.append(message)

        await asyncio.wait_for(main.app({
            "type": "http", "method": "POST", "path": "/v1/chat/completions", "query_string": b"",
            "headers": [(b"authorization", b"Bearer test-key")],
        }, receive, send), timeout=10)

    cluster.running("fast")
    models.respond = write_forever
    asyncio.run(request_then_hang_up())
    assert stopped == ["fast"]
    assert pending(redis, "fast") == 0


def test_a_model_writing_a_long_reply_counts_as_in_use(ask, cluster, models, redis):
    async def check_in_use(server, body):
        redis.set("model:last_request:fast", "0")
        await asyncio.sleep(60)
        seen.append(state.get_last_request("fast"))
        return httpx.Response(200, json={})
    seen = []
    cluster.running("fast")
    models.respond = check_in_use
    ask("fast")
    assert seen[0] > 0


# ── The idle watcher ─────────────────────────────────────────────────────────

def watch(tier="fast", ttl=300):
    asyncio.run(watcher._check_model(tier, ttl))


def last_used(redis, seconds_ago, tier="fast"):
    redis.set(f"model:last_request:{tier}", str(time.time() - seconds_ago))


def test_an_idle_model_is_stopped(cluster, redis):
    cluster.running("fast")
    cluster.services.add("peag-fast")
    last_used(redis, 301)
    watch()
    assert cluster.deployments == {} and state.get_state("fast") == ModelState.COLD
    assert cluster.services == {"peag-fast"}  # a new one would be unreachable for a while


def test_a_model_in_use_is_kept(cluster, redis):
    cluster.running("fast")
    last_used(redis, 200)
    watch()
    assert cluster.is_ready("fast")


def test_a_running_model_is_tracked_again_after_redis_lost_everything(cluster, redis):
    cluster.running("fast")
    redis.data.clear()
    watch()
    assert state.get_state("fast") == ModelState.WARM
    assert time.time() - state.get_last_request("fast") < 60  # idle time counts from now


def test_a_model_is_kept_if_its_last_use_is_unknown(cluster, redis):
    cluster.running("fast")  # and Redis went away just after answering that
    watch()
    assert cluster.is_ready("fast")


@pytest.mark.parametrize("recorded", [ModelState.WARM, ModelState.WARMING])
def test_a_model_that_is_gone_is_marked_as_stopped(recorded):
    state.set_state("fast", recorded)
    watch()
    assert state.get_state("fast") == ModelState.COLD


def test_nothing_is_changed_while_kubernetes_does_not_answer(cluster, redis):
    cluster.running("fast")
    last_used(redis, 9999)
    cluster.down = True
    watch()
    assert state.get_state("fast") == ModelState.WARM and cluster.is_ready("fast")


# ── The model's pod ──────────────────────────────────────────────────────────

@pytest.mark.parametrize("name, hardware, volume", [
    ("fast", "cpu", "ollama-models-fast"),
    ("smart", "cpu", "ollama-models-smart"),  # each tier keeps its own, whatever it runs on
    ("fast", "gpu", "ollama-models-fast"),
    ("custom", "gpu", "ollama-models-smart"),
    ("custom", "cpu", "ollama-models-fast"),
])
def test_volumes(name, hardware, volume):
    pod = scheduler._build_deployment(name, {"hardware": hardware}).spec.template.spec
    assert pod.volumes[0].persistent_volume_claim.claim_name == volume


@pytest.mark.parametrize("hardware, runtime", [("gpu", "nvidia"), ("cpu", None)])
def test_a_model_on_the_gpu_runs_with_the_runtime_that_gives_it_the_gpu(hardware, runtime):
    pod = scheduler._build_deployment("smart", {"hardware": hardware, "runtimeClassName": "nvidia"}).spec.template.spec
    assert pod.runtime_class_name == runtime


def test_a_model_on_the_gpu_needs_no_runtime_class_where_there_is_none():
    assert scheduler._build_deployment("smart", {"hardware": "gpu"}).spec.template.spec.runtime_class_name is None


@pytest.mark.parametrize("downloaded, pulls", [(True, ""), (False, "qwen2.5:1.5b")])
def test_a_downloaded_model_starts_without_internet(tmp_path, downloaded, pulls):
    ollama = tmp_path / "ollama"
    ollama.write_text(f"""#!/bin/sh
case "$1" in
  show) {"exit 0" if downloaded else "exit 1"};;
  pull) printf "$2" > {tmp_path}/pulled;;
esac""")
    ollama.chmod(0o755)
    command = scheduler._build_deployment("fast", {"modelName": "qwen2.5:1.5b"}) \
        .spec.template.spec.containers[0].command
    env = {**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}"}
    subprocess.run(command, env=env, timeout=20, check=True)
    pulled = tmp_path / "pulled"
    assert (pulled.read_text() if pulled.exists() else "") == pulls


# ── Agents ───────────────────────────────────────────────────────────────────

AGENT_NEEDS_SMART = "First write a python function. Then test it. Finally explain how it works."


def run_agent(gateway, model, message=AGENT_NEEDS_SMART):
    return gateway.post(f"/v1/agents/helper-{model}/run", json={"message": message}).json()


@pytest.fixture
def agents(cluster):
    for model in ("auto", "fast", "smart"):
        cluster.agents[f"helper-{model}"] = {"name": "Helper", "model": model, "tools": []}


@pytest.mark.parametrize("model, chosen, running, runs", [
    ("auto", "smart", "fast", "qwen2.5:1.5b"),
    ("smart", "smart", "fast", "qwen2.5:1.5b"),
    ("fast", "fast", "smart", "llama3"),
])
def test_an_agent_uses_the_running_model_if_its_own_doesnt_fit(
    gateway, cluster, models, agents, model, chosen, running, runs
):
    cluster.running(running)
    cluster.unschedulable = NO_MEMORY
    for _ in range(2):  # the second time without trying the other again
        result = run_agent(gateway, model)
        assert (result.get("response"), result.get("model_used"), result.get("actual_model")) == ("Hi!", running, runs)
    assert cluster.created == [f"peag-{chosen}"]


def test_an_agent_explains_if_no_model_can_answer(gateway, cluster, agents):
    cluster.unschedulable = NO_MEMORY
    assert "not enough free memory" in run_agent(gateway, "auto")["error"]
    assert cluster.created == ["peag-smart"]  # not another 10 seconds on the other model


def test_an_agent_still_reports_a_missing_gpu(gateway, cluster, agents):
    cluster.running("fast")
    cluster.unschedulable = "0/1 nodes are available: 1 Insufficient nvidia.com/gpu."
    assert "no free GPU" in run_agent(gateway, "smart")["error"]


def test_an_agent_uses_its_model_when_there_is_room(gateway, cluster, models, agents):
    cluster.running("fast")
    assert run_agent(gateway, "auto")["model_used"] == "smart"


@pytest.mark.parametrize("running, answers", [([], "fast"), (["fast"], "fast"), (["smart"], "smart")])
def test_the_agent_builder_uses_the_running_model_if_fast_doesnt_fit(cluster, models, running, answers):
    import agent_builder
    cluster.running(*running)
    cluster.unschedulable = NO_MEMORY if running == ["smart"] else None
    assert asyncio.run(agent_builder._call_llm("Summarise the news every day")) == "Hi!"
    assert models.requests[-1][0] == answers


def test_the_agent_builder_explains_if_no_model_can_answer(gateway, cluster):
    cluster.unschedulable = NO_MEMORY
    reply = gateway.post("/v1/agents/build", json={"description": "Summarise the news every day"})
    assert reply.status_code == 503 and "not enough free memory" in reply.json()["detail"]


def test_the_agent_builder_cant_write_forever(cluster, models):
    import agent_builder
    asyncio.run(agent_builder._call_llm("Summarise the news every day"))
    assert models.requests[-1][2]["max_tokens"] == 1000


def test_an_agent_is_built_even_if_the_model_gets_stuck(gateway, cluster, models, monkeypatch):
    import agent_builder
    created = []
    monkeypatch.setattr(agent_builder, "_apply_agent_config", lambda slug, spec: created.append(spec) or {})

    async def stuck(server, body):
        from conftest import chat_reply
        return chat_reply(body, '{"name": "Word", "systemPrompt": "What does \u2019\u2019\u2019')
    models.respond = stuck
    reply = gateway.post("/v1/agents/build", json={"description": "Search the news every day"})
    assert reply.status_code == 200 and created[0]["tools"] == ["web_search"]

