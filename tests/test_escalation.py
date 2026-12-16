"""peag-auto moving a request up a tier when the answer was wrong."""
import asyncio
import json
import time

import httpx
import pytest

import escalation
import scheduler
import state
from model_client import model_client
from state import ModelState
from conftest import chat_reply, sse_reply
from escalation import is_complaint, is_looping, reply_problem
from tiers import Tier, tier_above

QUESTION = "What is the capital of Nigeria?"  # level 2: fast answers it
FIRST = [{"role": "user", "content": QUESTION}]
ANSWERED = [*FIRST, {"role": "assistant", "content": "Lagos."}]
LOOP = "The keeper had seen the rise and fall of the tide. " * 12


@pytest.fixture(autouse=True)
def both_running(cluster):
    cluster.running("fast", "smart")


@pytest.fixture
def chat(gateway, models):
    """Send a conversation to peag-auto the OpenAI way; returns the tier that answered."""
    def send(messages, model="peag-auto", headers=None, **options):
        reply = gateway.post(
            "/v1/chat/completions", json={"model": model, "messages": messages, **options},
            headers=headers or {},
        )
        assert reply.status_code == 200, reply.text
        return models.requests[-1][0]
    return send


def escalations(redis):
    return [json.loads(e) for e in redis.data.get(escalation.ESCALATIONS_KEY, [])]


# ── Regenerate ───────────────────────────────────────────────────────────────

def test_asking_again_goes_up_a_tier(chat, redis):
    assert chat(FIRST) == "fast"
    assert chat(FIRST) == "smart"
    assert escalations(redis) == [{
        "at": escalations(redis)[0]["at"], "level": 2, "kind": "a fact, or a small change to a short text",
        "from": "fast", "to": "smart", "reason": "asked again", "prompt": QUESTION,
    }]


def test_asking_a_third_time_stays_at_the_top(chat):
    chat(FIRST)
    chat(FIRST)
    assert chat(FIRST) == "smart"


def test_asking_again_much_later_is_a_new_question(chat, redis):
    chat(FIRST)
    for key, value in redis.data.items():
        if key.startswith("peag:answered:"):
            redis.data[key] = json.dumps({**json.loads(value), "at": time.time() - escalation.AGAIN_SECONDS - 1})
    assert chat(FIRST) == "fast"


def test_the_same_question_in_another_chat_is_not_moved_up(chat):
    assert chat(FIRST, headers={"X-PEAG-Chat": "1", "X-PEAG-User": "ade"}) == "fast"
    assert chat(FIRST, headers={"X-PEAG-Chat": "2", "X-PEAG-User": "ade"}) == "fast"
    assert chat(FIRST, headers={"X-PEAG-Chat": "1", "X-PEAG-User": "ade"}) == "smart"


def test_the_same_question_with_another_key_is_not_moved_up(chat):
    assert chat(FIRST) == "fast"
    assert chat(FIRST, headers={"Authorization": "Bearer second-key"}) == "fast"


def test_small_talk_asked_again_is_not_moved_up(chat):
    hello = [{"role": "user", "content": "hello"}]
    assert chat(hello) == "fast"
    assert chat(hello) == "fast"


def test_a_model_asked_for_by_name_is_never_changed(chat, redis):
    assert chat(FIRST, model="fast") == "fast"
    assert chat(FIRST, model="fast") == "fast"
    assert chat(FIRST) == "fast"  # nothing was noted for peag-auto either
    assert escalations(redis) == []


def test_open_webuis_own_requests_are_not_noted(gateway, chat, redis):
    from test_choosing_a_model import NAME_THIS_CHAT
    chat([{"role": "user", "content": NAME_THIS_CHAT}])
    assert not [k for k in redis.data if k.startswith("peag:answered:")]


def test_regenerate_in_open_webui(gateway, models):
    """Open WebUI talks to the gateway as if it were Ollama, and streams."""
    headers = {"X-PEAG-Chat": "c1", "X-PEAG-User": "u1"}
    body = {"model": "peag-auto:latest", "messages": FIRST}
    for tier in ("fast", "smart"):
        assert gateway.post("/api/chat", json=body, headers=headers).status_code == 200
        assert models.requests[-1][:2] == (tier, "/api/chat")


# ── Complaints ───────────────────────────────────────────────────────────────

@pytest.mark.parametrize("complaint", [
    "That's wrong.", "no, that is not right", "Are you sure?", "It doesn't work",
    "try again", "wrong answer", "that's not what I asked",
])
def test_a_complaint_goes_up_a_tier(chat, complaint):
    assert chat(FIRST) == "fast"
    assert chat([*ANSWERED, {"role": "user", "content": complaint}]) == "smart"


def test_a_complaint_is_kept_with_the_question(chat, redis):
    chat(FIRST)
    chat([*ANSWERED, {"role": "user", "content": "That's wrong."}])
    [kept] = escalations(redis)
    # The question that was answered wrong, as the router judged it
    assert (kept["from"], kept["to"], kept["reason"], kept["prompt"], kept["level"]) == (
        "fast", "smart", "complaint", QUESTION, 2)


def test_a_follow_up_that_isnt_a_complaint_stays(chat):
    chat(FIRST)
    assert chat([*ANSWERED, {"role": "user", "content": "Thanks! And of Ghana?"}]) == "fast"


def test_a_complaint_about_an_answer_the_gateway_doesnt_know_isnt_moved(chat, redis):
    assert chat([*ANSWERED, {"role": "user", "content": "That's wrong."}]) in ("fast", "smart")
    assert escalations(redis) == []


def test_without_redis_nothing_is_moved_up_and_chats_still_work(chat, redis, monkeypatch):
    def down(*args, **kwargs):
        raise ConnectionError("Redis can't be reached")
    for command in ("get", "set", "lpush"):
        monkeypatch.setattr(redis, command, down)
    assert chat(FIRST) == "fast"
    assert chat(FIRST) == "fast"


# ── Making room ──────────────────────────────────────────────────────────────

@pytest.fixture
def small_machine(cluster):
    """Room for one model at a time: fast is running, smart is stopped."""
    cluster.remove("smart")
    state.set_state("smart", ModelState.COLD)
    cluster.room_for_one = True


def test_regenerate_stops_the_idle_smaller_model_to_make_room(chat, cluster, redis, small_machine):
    assert chat(FIRST) == "fast"
    assert chat(FIRST) == "smart"
    assert list(cluster.deployments) == ["peag-smart"]
    assert state.get_state("fast") == ModelState.COLD


def test_a_complaint_makes_room_too(chat, cluster, small_machine):
    chat(FIRST)
    assert chat([*ANSWERED, {"role": "user", "content": "That's wrong."}]) == "smart"
    assert list(cluster.deployments) == ["peag-smart"]


def test_regenerate_in_open_webui_makes_room(gateway, models, cluster, small_machine):
    headers = {"X-PEAG-Chat": "c1", "X-PEAG-User": "u1"}
    body = {"model": "peag-auto:latest", "messages": FIRST}
    for tier in ("fast", "smart"):
        assert gateway.post("/api/chat", json=body, headers=headers).status_code == 200
        assert models.requests[-1][0] == tier


def stopped_while_idle(cluster, tier, running):
    """The idle watcher stopped the tier, and the other one started since."""
    cluster.remove(tier)
    state.set_state(tier, ModelState.COLD)
    cluster.running(running)


def test_once_it_is_known_that_there_is_no_room_it_is_made_at_once(chat, cluster, small_machine):
    chat(FIRST)
    assert chat(FIRST) == "smart"
    stopped_while_idle(cluster, "smart", running="fast")
    scheduler._last_failure["smart"] = (time.monotonic(), scheduler.ModelDoesntFit("no room"))
    other = [{"role": "user", "content": "What is the capital of Ghana?"}]
    assert chat(other) == "fast"
    created = len(cluster.created)
    assert chat(other) == "smart"   # stops fast before it tries smart
    assert cluster.created[created:] == ["peag-smart"]


def test_asking_again_at_the_top_makes_room_for_the_top(chat, cluster, small_machine):
    chat(FIRST)
    assert chat(FIRST) == "smart"
    stopped_while_idle(cluster, "smart", running="fast")
    assert chat(FIRST) == "smart"
    assert list(cluster.deployments) == ["peag-smart"]


def test_a_model_that_someone_is_using_is_not_stopped(chat, cluster, small_machine):
    chat(FIRST)
    with scheduler.using("fast"):  # someone else's reply is still coming
        assert chat(FIRST) == "fast"
    assert "peag-fast" in cluster.deployments


def test_if_the_bigger_model_doesnt_fit_even_alone_the_smaller_answers(chat, cluster, small_machine):
    cluster.never_fits.add("smart")
    chat(FIRST)
    assert chat(FIRST) == "fast"     # stopped, smart couldn't start, so started again
    assert cluster.created.count("peag-fast") == 1
    assert chat(FIRST) == "fast"     # not stopped again for nothing
    assert cluster.created.count("peag-fast") == 1
    assert "peag-fast" in cluster.deployments


def test_at_the_top_the_routers_choice_answers_if_there_is_no_room_even_alone(chat, cluster, small_machine):
    chat(FIRST)
    assert chat(FIRST) == "smart"
    stopped_while_idle(cluster, "smart", running="fast")
    cluster.never_fits.add("smart")  # e.g. something else took the memory
    assert chat(FIRST) == "fast"
    assert "peag-fast" in cluster.deployments


def test_the_router_alone_doesnt_stop_models(chat, cluster, small_machine):
    """Only a wrong answer is worth the wait; otherwise the running model stands in."""
    assert chat([{"role": "user", "content": "Write a python function that adds two numbers"}]) == "fast"
    assert "peag-fast" in cluster.deployments


def test_a_reply_that_is_no_good_makes_room(ask, models, cluster, fast_replies, small_machine):
    fast_replies("")
    reply = ask("peag-auto", QUESTION)
    assert reply.json()["choices"][0]["message"]["content"] == "Abuja."
    assert list(cluster.deployments) == ["peag-smart"]


def test_a_model_counts_as_in_use_while_a_request_talks_to_it():
    async def talk():
        async with model_client("fast"):
            return scheduler.in_use("fast")
    assert asyncio.run(talk())
    assert not scheduler.in_use("fast")


# ── Replies that are no good ─────────────────────────────────────────────────

@pytest.fixture
def fast_replies(models):
    """What fast answers; smart answers "Abuja."."""
    def set_reply(text):
        async def respond(server, body):
            said = text if server == "fast" else "Abuja."
            return sse_reply(body, (said,)) if body.get("stream") else chat_reply(body, said)
        models.respond = respond
    return set_reply


@pytest.mark.parametrize("bad, reason", [("", "empty"), ("   \n", "empty"), (LOOP, "loop")])
def test_a_reply_that_is_no_good_is_answered_again_a_tier_up(ask, models, redis, fast_replies, bad, reason):
    fast_replies(bad)
    reply = ask("peag-auto", QUESTION)
    assert reply.status_code == 200
    assert reply.json()["choices"][0]["message"]["content"] == "Abuja."
    assert [r[0] for r in models.requests] == ["fast", "smart"]
    assert escalations(redis)[0]["reason"] == reason


def test_the_tier_up_is_noted_as_the_one_that_answered(ask, chat, fast_replies):
    fast_replies("")
    ask("peag-auto", QUESTION)
    fast_replies("Abuja.")
    assert chat([*[{"role": "user", "content": QUESTION}],
                 {"role": "assistant", "content": "Abuja."},
                 {"role": "user", "content": "That's wrong."}]) == "smart"


def test_a_good_reply_is_given_as_it_came(ask, models, fast_replies):
    fast_replies("Abuja is the capital.")
    reply = ask("peag-auto", QUESTION)
    assert reply.json()["choices"][0]["message"]["content"] == "Abuja is the capital."
    assert [r[0] for r in models.requests] == ["fast"]


def test_a_streamed_reply_is_not_held_back(ask, models, fast_replies):
    fast_replies("")
    assert ask("peag-auto", QUESTION, stream=True).status_code == 200
    assert [r[0] for r in models.requests] == ["fast"]


def test_the_highest_tiers_reply_is_given_even_if_no_good(ask, models, redis, fast_replies):
    async def respond(server, body):
        return chat_reply(body, "")
    models.respond = respond
    reply = ask("peag-auto", "Write a python function that adds two numbers")  # smart's
    assert reply.status_code == 200 and reply.json()["choices"][0]["message"]["content"] == ""
    assert [r[0] for r in models.requests] == ["smart"]
    assert escalations(redis) == []


def test_a_model_asked_for_by_name_gives_its_reply_whatever_it_is(ask, models, fast_replies):
    fast_replies("")
    assert ask("fast", QUESTION).json()["choices"][0]["message"]["content"] == ""
    assert [r[0] for r in models.requests] == ["fast"]


def test_if_the_tier_up_cant_answer_the_first_reply_is_given(ask, cluster, models, fast_replies):
    fast_replies("")
    cluster.remove("smart")
    cluster.unschedulable = "0/1 nodes are available: 1 Insufficient memory."
    state.set_state("smart", ModelState.COLD)
    reply = ask("peag-auto", QUESTION)
    assert reply.status_code == 200
    assert reply.json()["choices"][0]["message"]["content"] == ""


def test_an_ollama_reply_that_is_no_good_is_answered_again(gateway, models):
    async def respond(server, body):
        said = "" if server == "fast" else "Abuja."
        return httpx.Response(200, json={
            "model": body["model"], "message": {"role": "assistant", "content": said}, "done": True,
        })
    models.respond = respond
    reply = gateway.post("/api/chat", json={"model": "peag-auto", "messages": FIRST, "stream": False})
    assert reply.json()["message"]["content"] == "Abuja."


# ── The checks themselves ────────────────────────────────────────────────────

@pytest.mark.parametrize("text", [
    "The keeper had seen the rise and fall of the tide. " * 4,
    "Some story.\n" + "    elif char == '\\r':\n        tokens.append('end')\n" * 5,
    LOOP[:-17],  # cut off in the middle of a repeat
])
def test_loops_are_found(text):
    assert is_looping(text)


@pytest.mark.parametrize("text", [
    "Abuja.",
    "def add(a, b):\n    return a + b\n\nprint(add(1, 2))\nprint(add(3, 4))\n",
    "| a | b |\n|---|---|\n| 1 | 2 |\n| 3 | 4 |\n",
    "Ha" * 60,  # shorter than any loop worth stopping
    "1. Preheat the oven.\n2. Mix the flour and sugar.\n3. Add the eggs.\n4. Bake for 20 minutes.\n",
])
def test_ordinary_replies_are_not_loops(text):
    assert not is_looping(text)


def test_reply_problems():
    def openai(content, **extra):
        return json.dumps({"choices": [{"message": {"content": content, **extra}}]}).encode()
    assert reply_problem(openai("")) == "empty"
    assert reply_problem(openai(None, tool_calls=[{"id": "1"}])) is None
    assert reply_problem(openai(LOOP)) == "loop"
    assert reply_problem(openai("Abuja.")) is None
    assert reply_problem(json.dumps({"message": {"content": ""}}).encode()) == "empty"
    assert reply_problem(b"not json") is None
    assert reply_problem(json.dumps({"models": []}).encode()) is None


@pytest.mark.parametrize("text, complains", [
    ("That's wrong", True),
    ("this is incorrect, the capital is Abuja", True),
    ("Your answer is not correct", True),
    ("it still doesn't work", True),
    ("The code didn't compile", True),
    ("Is that right?", True),
    ("Please double-check that", True),
    ("Thanks, that works", False),
    ("What's wrong with this code?", False),
    ("Write a function that checks whether a number is right-angled", False),
    ("Explain it again in simpler words", False),
    ("That's wrong. " + "word " * 50, False),  # too long: a new request that quotes it
])
def test_complaints(text, complains):
    assert is_complaint(text) == complains


def test_the_tier_above():
    tiers = [Tier("tiny", 1, "a"), Tier("fast", 2, "b"), Tier("also-fast", 2, "c"), Tier("smart", 4, "d")]
    assert tier_above("tiny", tiers).name == "fast"
    assert tier_above("fast", tiers).name == "smart"
    assert tier_above("also-fast", tiers).name == "smart"
    assert tier_above("smart", tiers) is None
    assert tier_above("gone", tiers) is None
