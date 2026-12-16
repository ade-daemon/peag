"""Thumbs up and down in Open WebUI, counted for learning which tier gets what wrong."""
import json
import os
import sqlite3
import subprocess
import sys
import time

import pytest
import yaml

import escalation
import learning
import ratings
from test_install_files import REPO

QUESTION = "What is the capital of Nigeria?"  # level 2: fast answers it
FIRST = [{"role": "user", "content": QUESTION}]
KIND = "a fact, or a small change to a short text"


@pytest.fixture(autouse=True)
def both_running(cluster):
    cluster.running("fast", "smart")


@pytest.fixture
def ask(gateway, models):
    """Ask peag-auto in an Open WebUI chat, as Open WebUI does; returns the tier that answered."""
    def send(messages, answer, chat="c1", user="u1", path="/api/chat"):
        headers = {"X-PEAG-Chat": chat, "X-PEAG-User": user, "X-PEAG-Message": answer}
        reply = gateway.post(path, json={"model": "peag-auto:latest", "messages": messages}, headers=headers)
        assert reply.status_code == 200, reply.text
        return models.requests[-1][0]
    return send


@pytest.fixture
def rate(gateway):
    def send(answer, rating, chat="c1", user="u1", prompt=QUESTION):
        reply = gateway.post("/v1/ratings", json={"ratings": [
            {"user": user, "chat": chat, "message": answer, "rating": rating, "prompt": prompt},
        ]})
        assert reply.status_code == 200, reply.text
        return reply.json()
    return send


def counted(tier):
    """Answers and escalations of the question's kind by a tier."""
    found = [v for (kind, t, _), v in learning.counts(fresh=True).items() if kind == KIND and t == tier]
    return found[0] if found else {"answered": 0, "escalated": 0}


def kept(redis):
    return [json.loads(e) for e in redis.data.get(escalation.ESCALATIONS_KEY, [])]


def test_an_answer_rated_down_counts_against_the_tier_that_wrote_it(ask, rate, redis):
    assert ask(FIRST, "a1") == "fast"
    assert rate("a1", -1) == {"counted": 1}
    assert counted("fast") == {"answered": 1, "escalated": 1}
    assert kept(redis) == [{
        "at": kept(redis)[0]["at"], "level": 2, "kind": KIND, "from": "fast", "to": "smart",
        "reason": "rated down", "prompt": QUESTION,
    }]


def test_a_rating_sent_again_counts_once(ask, rate):
    ask(FIRST, "a1")
    rate("a1", -1)
    assert rate("a1", -1) == {"counted already": 1}
    assert counted("fast")["escalated"] == 1


def test_rating_up_after_down_takes_it_back(ask, rate, redis):
    ask(FIRST, "a1")
    rate("a1", -1)
    assert rate("a1", 1) == {"taken back": 1}
    assert counted("fast") == {"answered": 1, "escalated": 0}
    assert rate("a1", -1) == {"counted": 1}     # changed their mind again
    assert counted("fast")["escalated"] == 1
    assert len(kept(redis)) == 1


def test_taking_a_rating_away_takes_it_back_too(ask, rate):
    ask(FIRST, "a1")
    rate("a1", -1)
    assert rate("a1", 0) == {"taken back": 1}
    assert counted("fast")["escalated"] == 0


def test_rating_up_counts_nothing(ask, rate):
    ask(FIRST, "a1")
    assert rate("a1", 1) == {"nothing to do": 1}
    assert counted("fast") == {"answered": 1, "escalated": 0}


def test_rated_down_then_regenerated_counts_once(ask, rate, redis):
    ask(FIRST, "a1")
    rate("a1", -1)
    assert ask(FIRST, "a2") == "smart"       # Regenerate still moves it up
    assert counted("fast")["escalated"] == 1
    assert [e["reason"] for e in kept(redis)] == ["asked again", "rated down"]


def test_regenerated_then_rated_down_counts_once(ask, rate):
    ask(FIRST, "a1")
    assert ask(FIRST, "a2") == "smart"
    assert rate("a1", -1) == {"counted already": 1}
    assert counted("fast")["escalated"] == 1
    assert rate("a1", 1) == {"nothing to do": 1}   # Regenerate said so too: it stays
    assert counted("fast")["escalated"] == 1


def test_the_regenerated_answer_rated_down_counts_against_its_tier(ask, rate):
    ask(FIRST, "a1")
    ask(FIRST, "a2")
    assert rate("a2", -1) == {"counted": 1}
    assert counted("smart") == {"answered": 1, "escalated": 1}
    assert counted("fast")["escalated"] == 1


def test_a_complaint_after_rating_down_counts_once(ask, rate):
    ask(FIRST, "a1")
    rate("a1", -1)
    complaint = [*FIRST, {"role": "assistant", "content": "Lagos."}, {"role": "user", "content": "That's wrong."}]
    assert ask(complaint, "a2") == "smart"
    assert counted("fast")["escalated"] == 1


def test_answers_it_doesnt_know_are_ignored(ask, rate):
    ask(FIRST, "a1")
    assert rate("a9", -1) == {"unknown": 1}
    assert rate("a1", -1, user="u2") == {"unknown": 1}     # someone else's chat
    assert rate("a1", -1, chat="c2") == {"unknown": 1}
    assert counted("fast")["escalated"] == 0


def test_only_peag_autos_answers_are_known(gateway, models, rate):
    headers = {"X-PEAG-Chat": "c1", "X-PEAG-User": "u1", "X-PEAG-Message": "a1"}
    gateway.post("/api/chat", json={"model": "fast", "messages": FIRST}, headers=headers)
    assert rate("a1", -1) == {"unknown": 1}


def test_the_openai_way_is_known_too(ask, rate):
    assert ask(FIRST, "a1", path="/v1/chat/completions") == "fast"
    assert rate("a1", -1) == {"counted": 1}


def test_chat_housekeeping_doesnt_take_the_answers_place(ask, rate, gateway):
    """Open WebUI asks for a title with the same message id, after the answer."""
    ask(FIRST, "a1")
    title = [{"role": "user", "content": "### Task:\nGenerate a concise, 3-5 word title with an emoji "
                                          "summarizing the chat history.\n### Chat History:\n<chat_history>\n"
                                          f"USER: {QUESTION}\n</chat_history>"}]
    ask(title, "a1")
    assert rate("a1", -1) == {"counted": 1}
    assert counted("fast")["escalated"] == 1


def test_answers_are_remembered_as_long_as_learning_counts(ask, redis):
    ask(FIRST, "a1")
    record = next(json.loads(v) for k, v in redis.data.items() if k.startswith(ratings.REPLY_KEY))
    assert ratings.REMEMBER_SECONDS == learning.LEARN_DAYS * 86400
    assert record == {"tier": "fast", "model": record["model"], "kind": KIND, "at": record["at"]}


def test_a_message_id_without_a_chat_is_ignored(gateway, models, redis):
    gateway.post("/v1/chat/completions", json={"model": "peag-auto", "messages": FIRST},
                 headers={"X-PEAG-Message": "a1"})
    assert not any(k.startswith(ratings.REPLY_KEY) for k in redis.data)


def test_ratings_need_a_key(gateway):
    gateway.headers.pop("Authorization")
    assert gateway.post("/v1/ratings", json={"ratings": []}).status_code == 401


def test_without_redis_ratings_are_ignored_and_chats_still_work(ask, rate, redis, monkeypatch):
    def down(*args, **kwargs):
        raise ConnectionError("Redis can't be reached")
    for command in ("get", "set"):
        monkeypatch.setattr(redis, command, down)
    assert ask(FIRST, "a1") == "fast"
    assert rate("a1", -1) == {"unknown": 1}


# ── The sidecar in the Open WebUI pod ─────────────────────────────────────────

POD = yaml.safe_load((REPO / "k8s/open-webui/open-webui-deployment.yaml").read_text())["spec"]["template"]["spec"]
SIDECAR = next(c for c in POD["containers"] if c["name"] == "send-ratings")


class OpenWebUI:
    """Open WebUI's database, with its feedback table, and the sidecar reading it."""

    def __init__(self, folder, gateway_url, database=True):
        self.db = folder / "webui.db"
        if database and not self.db.exists():
            self.create()
        script = SIDECAR["command"][3].replace("/app/backend/data/", f"{folder}/")
        self.sidecar = subprocess.Popen(
            [sys.executable, "-u", "-c", script], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            env={**os.environ, "PEAG_GATEWAY": gateway_url, "PEAG_WEBUI_KEY": "test-key", "PEAG_RATINGS_EVERY": "0.05"},
        )

    def create(self):
        with sqlite3.connect(self.db) as db:
            db.execute("PRAGMA journal_mode=wal")
            db.execute("CREATE TABLE feedback (id TEXT PRIMARY KEY, user_id TEXT, version INT, type TEXT, "
                       "data JSON, meta JSON, snapshot JSON, created_at INT, updated_at INT)")

    def rate(self, feedback, answer, rating, at=None, chat="c1", user="u1"):
        """As Open WebUI's page does it: the rating, which answer, and the chat as it was."""
        at = at or int(time.time())
        messages = {"q1": {"id": "q1", "parentId": None, "role": "user", "content": QUESTION},
                    answer: {"id": answer, "parentId": "q1", "role": "assistant", "content": "Lagos."}}
        snapshot = {"chat": {"id": chat, "chat": {"history": {"messages": messages, "currentId": answer}}}}
        with sqlite3.connect(self.db) as db:
            db.execute("REPLACE INTO feedback VALUES (?, ?, 0, 'rating', ?, ?, ?, ?, ?)", (
                feedback, user, json.dumps({"rating": rating, "model_id": "peag-auto:latest"}),
                json.dumps({"chat_id": chat, "message_id": answer, "message_index": 2}),
                json.dumps(snapshot), at, at,
            ))

    def stop(self):
        self.sidecar.terminate()
        return self.sidecar.communicate(timeout=5)[0]


@pytest.fixture
def open_webui(tmp_path, served):
    started = []

    def start(database=True):
        started.append(OpenWebUI(tmp_path, served, database))
        return started[-1]
    yield start
    for one in started:
        one.stop()


def wait_for(check):
    for _ in range(200):
        if check():
            return
        time.sleep(0.05)
    raise AssertionError("it didn't happen")


def test_the_sidecar_passes_ratings_on(open_webui, ask, redis):
    ask(FIRST, "a1")
    webui = open_webui()
    webui.rate("f1", "a1", -1)
    wait_for(lambda: counted("fast")["escalated"] == 1)
    assert kept(redis)[0]["prompt"] == QUESTION      # from the chat as it was
    webui.rate("f1", "a1", 1, at=int(time.time()) + 1)
    wait_for(lambda: counted("fast")["escalated"] == 0)


def test_the_sidecar_waits_for_open_webui_and_the_gateway(open_webui, ask, served, monkeypatch):
    import main
    ask(FIRST, "a1")
    real = ratings.rate
    monkeypatch.setattr(ratings, "rate", lambda *args: (_ for _ in ()).throw(RuntimeError("restarting")))
    webui = open_webui(database=False)       # Open WebUI hasn't made it yet
    time.sleep(0.2)
    webui.create()
    webui.rate("f1", "a1", -1)
    time.sleep(0.3)                          # the gateway fails meanwhile
    assert counted("fast")["escalated"] == 0
    monkeypatch.setattr(ratings, "rate", real)
    wait_for(lambda: counted("fast")["escalated"] == 1)
    said = webui.stop()
    assert "Can't send ratings yet" in said and "Sending ratings again" in said


def test_a_restarted_sidecar_counts_nothing_twice(open_webui, ask):
    ask(FIRST, "a1")
    webui = open_webui()
    webui.rate("f1", "a1", -1)
    wait_for(lambda: counted("fast")["escalated"] == 1)
    webui.stop()
    again = open_webui()
    time.sleep(0.3)
    assert counted("fast")["escalated"] == 1
    again.stop()


def test_old_ratings_and_others_arent_sent(open_webui, ask):
    ask(FIRST, "a1")
    webui = open_webui()
    webui.rate("f1", "a1", -1, at=int(time.time()) - 15 * 86400)
    with sqlite3.connect(webui.db) as db:   # an arena comparison: no chat
        db.execute("INSERT INTO feedback VALUES ('f2', 'u1', 0, 'rating', '{\"rating\": -1}', '{}', '{}', 1, ?)",
                   (int(time.time()),))
    time.sleep(0.3)
    assert counted("fast")["escalated"] == 0
    assert "Can't send" not in webui.stop()


def test_the_sidecar_is_small_and_uses_the_open_webui_image():
    open_webui = next(c for c in POD["containers"] if c["name"] == "open-webui")
    assert SIDECAR["image"] == open_webui["image"]
    assert SIDECAR["resources"]["limits"]["memory"] == "128Mi"
    env = {e["name"]: e for e in SIDECAR["env"]}
    assert env["PEAG_WEBUI_KEY"]["valueFrom"] == {"secretKeyRef": {"name": "peag-auth", "key": "webui-key"}}
    assert env["PEAG_GATEWAY"]["value"] == "http://peag-gateway.ai.svc.cluster.local:8000"
