"""peag-auto learning from escalations which kinds of request a tier answers badly."""
import pytest

import learning
import state
from conftest import chat_reply
from state import ModelState

QUESTION = "What is the capital of Nigeria?"
FACT = "a fact, or a small change to a short text"   # the kind the router names for QUESTION
FIRST = [{"role": "user", "content": QUESTION}]


@pytest.fixture(autouse=True)
def both_running(cluster):
    cluster.running("fast", "smart")


@pytest.fixture
def chat(gateway, models):
    """Send a conversation to peag-auto; returns the tier that answered."""
    def send(messages):
        reply = gateway.post("/v1/chat/completions", json={"model": "peag-auto", "messages": messages})
        assert reply.status_code == 200, reply.text
        return models.requests[-1][0]
    return send


def seen(kind=FACT, tier="fast", model="qwen2.5:1.5b"):
    return learning.counts(fresh=True).get((kind, tier, model), {"answered": 0, "escalated": 0})


def counted(redis, answered, escalated, kind=FACT, tier="fast", model="qwen2.5:1.5b", days_ago=0):
    """Counts as if they had come in some days ago."""
    fields = redis.data.setdefault(learning.DAY_KEY + learning._day(days_ago), {})
    for what, n in (("answered", answered), ("escalated", escalated)):
        key = "\t".join((kind, tier, model, what))
        fields[key] = str(int(fields.get(key, 0)) + n)


# ── Counting ─────────────────────────────────────────────────────────────────

def test_answers_and_escalations_are_counted_by_kind_and_tier(chat):
    assert chat(FIRST) == "fast"
    assert seen() == {"answered": 1, "escalated": 0}
    assert chat(FIRST) == "smart"   # Regenerate
    assert seen() == {"answered": 1, "escalated": 1}
    assert seen(tier="smart", model="llama3") == {"answered": 1, "escalated": 0}


def test_a_complaint_counts_against_the_kind_it_complains_about(chat):
    chat(FIRST)
    chat([*FIRST, {"role": "assistant", "content": "Lagos."}, {"role": "user", "content": "That's wrong."}])
    assert seen() == {"answered": 1, "escalated": 1}


def test_a_reply_that_was_no_good_counts_against_its_tier(ask, models):
    async def respond(server, body):
        return chat_reply(body, "" if server == "fast" else "Abuja.")
    models.respond = respond
    assert ask("peag-auto", QUESTION).json()["choices"][0]["message"]["content"] == "Abuja."
    assert seen() == {"answered": 1, "escalated": 1}
    assert seen(tier="smart", model="llama3") == {"answered": 1, "escalated": 0}


def test_models_asked_for_by_name_and_open_webuis_requests_are_not_counted(ask, chat):
    from test_choosing_a_model import NAME_THIS_CHAT
    ask("fast", QUESTION)
    chat([{"role": "user", "content": NAME_THIS_CHAT}])
    assert learning.counts(fresh=True) == {}


def test_kinds_with_numbers_are_counted_together():
    assert learning.kind_of("450 words") == learning.kind_of("1200 words") == "N words"
    assert learning.kind_of("") == "a general request"


# ── Learning ─────────────────────────────────────────────────────────────────

def test_a_kind_a_tier_often_gets_wrong_goes_to_the_tier_above(chat, redis):
    counted(redis, answered=20, escalated=5)
    assert chat(FIRST) == "smart"
    other_kind = [{"role": "user", "content": "hello"}]
    assert chat(other_kind) == "fast"


@pytest.mark.parametrize("answered, escalated", [(19, 19), (20, 4), (100, 24)])
def test_too_few_answers_or_escalations_change_nothing(chat, redis, answered, escalated):
    counted(redis, answered, escalated)
    assert chat(FIRST) == "fast"


def test_only_the_last_two_weeks_count(chat, redis):
    counted(redis, answered=20, escalated=20, days_ago=learning.LEARN_DAYS)
    assert chat(FIRST) == "fast"
    counted(redis, answered=10, escalated=10, days_ago=1)
    counted(redis, answered=10, escalated=10, days_ago=learning.LEARN_DAYS - 1)
    assert chat(FIRST) == "smart"


def test_a_tier_switched_to_another_model_starts_afresh(chat, redis, cluster):
    counted(redis, answered=20, escalated=20, model="qwen2.5:0.5b")
    assert chat(FIRST) == "fast"


def test_learning_never_moves_a_request_down(chat, redis):
    counted(redis, answered=50, escalated=50, kind="simple code", tier="smart", model="llama3")
    assert chat([{"role": "user", "content": "Write a python function that adds two numbers"}]) == "smart"


def test_a_learned_tier_without_room_doesnt_stop_models(chat, redis, cluster):
    """Like the router's own choice: the running model stands in."""
    cluster.remove("smart")
    state.set_state("smart", ModelState.COLD)
    cluster.room_for_one = True
    counted(redis, answered=20, escalated=20)
    assert chat(FIRST) == "fast"
    assert "peag-fast" in cluster.deployments


def test_without_redis_the_router_alone_decides(chat, redis, monkeypatch):
    def down(*args, **kwargs):
        raise ConnectionError("Redis can't be reached")
    counted(redis, answered=20, escalated=20)
    for command in ("hgetall", "hincrby", "get", "set", "lpush"):
        monkeypatch.setattr(redis, command, down)
    assert chat(FIRST) == "fast"


# ── Seeing and forgetting it ─────────────────────────────────────────────────

def test_what_was_learned_can_be_seen(gateway, chat, redis):
    counted(redis, answered=20, escalated=6)
    chat(FIRST)            # smart now, as learned
    chat(FIRST)            # Regenerate: smart is the highest tier, so it stays
    learned = gateway.get("/v1/learned").json()
    assert (learned["days"], learned["skip_after"], learned["skip_rate"]) == (14, 20, 0.25)
    assert {(k["tier"], k["answered"], k["escalated"], k["skipped"]) for k in learned["kinds"]} == {
        ("fast", 20, 6, True), ("smart", 2, 0, False),
    }
    assert learned["escalations"] == []


def test_escalations_are_listed_newest_first(gateway, chat):
    chat(FIRST)
    chat(FIRST)
    chat([{"role": "user", "content": "Who wrote Hamlet?"}])
    chat([{"role": "user", "content": "Who wrote Hamlet?"}])
    listed = gateway.get("/v1/learned", params={"escalations": 1}).json()["escalations"]
    assert [(e["prompt"], e["from"], e["to"], e["reason"]) for e in listed] == [
        ("Who wrote Hamlet?", "fast", "smart", "asked again"),
    ]


def test_forgetting_leaves_the_router_alone_to_decide(gateway, chat, redis):
    counted(redis, answered=20, escalated=20)
    chat(FIRST)
    chat(FIRST)
    assert gateway.delete("/v1/learned").json() == {"forgotten": True}
    assert gateway.get("/v1/learned").json()["kinds"] == []
    assert chat([{"role": "user", "content": "What is the capital of Ghana?"}]) == "fast"


def test_seeing_and_forgetting_need_a_key(gateway):
    gateway.headers.pop("Authorization")
    assert gateway.get("/v1/learned").status_code == 401
    assert gateway.delete("/v1/learned").status_code == 401


# ── peag learned ─────────────────────────────────────────────────────────────

@pytest.fixture
def peag_learned(tmp_path, gateway):
    """The real `peag learned`, talking to this gateway, served on localhost:8000 as in its pod."""
    import subprocess
    import sys
    import threading
    import time

    import uvicorn

    import main
    from test_install_files import FAKE_GATEWAY, REPO

    server = uvicorn.Server(uvicorn.Config(main.app, host="127.0.0.1", port=8000, log_level="warning"))
    server.config.lifespan = "off"  # no idle watcher
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.01)

    cli = (REPO / "install.sh").read_text().split("<< 'CLISCRIPT'\n")[1].split("\nCLISCRIPT")[0]
    (tmp_path / "peag").write_text(cli)
    (tmp_path / "kubectl").write_text(FAKE_GATEWAY)
    (tmp_path / "kubectl").chmod(0o755)
    (tmp_path / "python").symlink_to(sys.executable)

    def run(*args):
        result = subprocess.run(
            ["bash", tmp_path / "peag", "learned", *args], capture_output=True, text=True, cwd=tmp_path,
            env={"PATH": f"{tmp_path}:/usr/bin:/bin", "HOME": str(tmp_path), "PEAG_API_KEYS": "test-key, other"},
        )
        return result.returncode, result.stdout + result.stderr
    yield run
    server.should_exit = True
    thread.join(5)


def test_peag_learned_shows_the_counts_and_latest_escalations(peag_learned, chat, redis):
    assert "Nothing counted yet" in peag_learned()[1]
    counted(redis, answered=19, escalated=5)
    chat(FIRST)
    chat(FIRST)    # Regenerate: escalated, and now fast is skipped for facts
    code, output = peag_learned()
    assert code == 0, output
    lines = output.splitlines()
    assert lines[0] == "Answers and escalations over the last 14 days. A tier is skipped for a kind"
    assert "20 times and 25% of those" in lines[1]
    assert lines[3].split() == ["KIND", "TIER", "MODEL", "ANSWERED", "ESCALATED"]
    assert lines[4].endswith("fast       qwen2.5:1.5b             20     6  30%  skipped")
    assert lines[5].endswith("smart      llama3                    1     0   0%")
    assert lines[7] == "Latest escalations:"
    assert lines[8].endswith("fast -> smart    asked again  What is the capital of Nigeria?")


def test_peag_learned_cases_are_ready_for_the_routing_tests(peag_learned, chat):
    chat(FIRST)
    chat(FIRST)
    chat([{"role": "user", "content": 'Who wrote "Hamlet"?'}])
    chat([{"role": "user", "content": 'Who wrote "Hamlet"?'}])
    code, output = peag_learned("cases")
    assert code == 0, output
    cases = [line for line in output.splitlines() if not line.startswith("#")]
    assert cases == [
        '  - {level: 4, prompt: "Who wrote \\"Hamlet\\"?"}  # router said 2; fast -> smart, asked again',
        '  - {level: 4, prompt: "What is the capital of Nigeria?"}  # router said 2; fast -> smart, asked again',
    ]
    import yaml
    assert yaml.safe_load("\n".join(cases))[0] == {"level": 4, "prompt": 'Who wrote "Hamlet"?'}


def test_peag_learned_forget(peag_learned, redis):
    counted(redis, answered=20, escalated=20)
    assert peag_learned("forget") == (0, "Forgotten. peag-auto goes by the router alone until it learns again.\n")
    assert learning.counts(fresh=True) == {}
    assert peag_learned("nonsense")[0] != 0
