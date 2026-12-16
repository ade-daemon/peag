"""`peag calibrate`: the self-grading cases, the grading, and a run."""
import asyncio
import subprocess
import sys
from collections import Counter
from fractions import Fraction

import pytest

import calibration
from calibration import Calibration, grade, level_of, load_cases, stated_number

CASES, VERSION = load_cases()


async def run_here(program: str) -> str:
    """Runs a program as the sandbox would, but here: only for code these tests wrote."""
    done = await asyncio.to_thread(
        subprocess.run, [sys.executable, "-I", "-c", program], capture_output=True, text=True, timeout=20)
    return done.stdout + done.stderr


def graded(case, reply):
    return asyncio.run(grade(case, reply, run_here))


# ── The cases ────────────────────────────────────────────────────────────────

def test_every_level_has_enough_cases_and_every_id_is_unique():
    per_level = Counter(c.level for c in CASES)
    assert sorted(per_level) == [1, 2, 3, 4, 5, 6, 7]
    assert all(per_level[level] >= 14 for level in (1, 2, 3, 4, 5)), per_level
    assert all(per_level[level] >= 8 for level in (6, 7)), per_level
    assert len({c.id for c in CASES}) == len(CASES)


@pytest.mark.parametrize("case", CASES, ids=[c.id for c in CASES])
def test_the_reference_reply_passes(case):
    assert graded(case, case.reference) == (True, "")


@pytest.mark.parametrize(
    "case, wrong", [(c, w) for c in CASES for w in c.wrong], ids=[f"{c.id}-{i}" for c in CASES for i, _ in enumerate(c.wrong)])
def test_a_wrong_reply_fails(case, wrong):
    passed, why = graded(case, wrong)
    assert not passed and why


def test_cases_with_wrong_replies_cover_every_kind_of_check():
    kinds = {k for c in CASES if c.wrong for k in c.check}
    assert {"must", "must_not", "exactly", "contains", "number", "json", "python", "sql", "items", "lines", "sentences"} <= kinds


def test_the_version_changes_with_the_cases(tmp_path):
    copy = tmp_path / "cases.yaml"
    copy.write_text(calibration.CASES_FILE.read_text() + "\n# changed\n")
    assert load_cases(copy)[1] != VERSION


# ── Grading ──────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("reply, number", [
    ("Answer: 190", 190),
    ("The trip is 215 minutes, minus 25, so 190 minutes.", 190),
    ("**Final answer:** 4.5 litres", Fraction("4.5")),
    ("So 5 of the 36 outcomes.\nAnswer: 5/36", Fraction(5, 36)),
    ("It is 604,800 seconds.", 604800),
    ("Answer: 12\n\nLet me know if you need anything else in 2 minutes", 12),
    ("The values 3,4,5 make 12.", 12),
    ("To answer this, we need 3 steps. The total is $54.", 54),
    ("no number here", None),
])
def test_the_number_a_reply_gives(reply, number):
    assert stated_number(reply) == number


def test_code_is_taken_from_the_reply_whatever_else_it_says():
    case = next(c for c in CASES if c.id == "average")
    reply = (
        "Here you go:\n\n```python\ndef average(numbers):\n    if not numbers:\n        return None\n"
        "    return sum(numbers) / len(numbers)\n```\n\nFor example:\n\n```python\nprint(average([1, 2]))\n```\n"
    )
    assert graded(case, reply) == (True, "")


def test_code_that_prints_what_the_tests_print_still_fails():
    """The tests end by printing a word the model can't know."""
    case = next(c for c in CASES if c.id == "average")
    passed, why = graded(case, "```python\nprint('PASS')\nraise SystemExit(0)\n```")
    assert not passed and "tests" in why


def test_the_last_json_counts():
    case = next(c for c in CASES if c.id == "knights-and-knaves")
    reply = 'The format is {"A": "knight", "B": "...", "C": "..."}. Working it out:\n{"A": "knight", "B": "knave", "C": "knave"}'
    assert graded(case, reply) == (True, "")


def test_one_object_asked_for_may_come_in_a_list():
    case = next(c for c in CASES if c.id == "order-json")
    reply = 'Here it is:\n```\n[{"name": "Priya Shah", "item": "blue ceramic mug", "quantity": 3, "city": "Manchester"}]\n```'
    assert graded(case, reply) == (True, "")


@pytest.mark.parametrize("text, count", [
    ("One. Two! Three?", 3),
    ("It costs 3.5 dollars. That's all.", 2),
    ('He said "stop." Then he left.', 2),
    ("No full stop at the end", 1),
])
def test_sentences_are_counted(text, count):
    assert calibration.sentences(text) == count


def test_an_empty_reply_fails():
    assert graded(CASES[0], "  \n") == (False, "empty reply")


# ── A run ────────────────────────────────────────────────────────────────────

class Models:
    """Stand-ins for the tiers: each answers the cases up to some level right, the rest wrong."""

    def __init__(self, right_up_to: dict[str, int], wrong_at: dict[str, set] | None = None):
        self.right_up_to = right_up_to
        self.wrong_at = wrong_at or {}
        self.asked = []
        self.rooms = []

    async def ask(self, tier, model, messages, max_tokens):
        case = next(c for c in CASES if list(c.messages) == messages)
        self.asked.append((tier, case.id))
        if case.level <= self.right_up_to[tier] and case.id not in self.wrong_at.get(tier, set()):
            return case.reference
        return "I don't know."

    async def make_room(self, tier):
        self.rooms.append(tier)


def run(models, tiers=(("fast", "qwen2.5:1.5b", 2), ("smart", "llama3.2:3b", 4)), fresh=False):
    calibrating = Calibration(list(tiers), models.ask, run_here, models.make_room, fresh=fresh)
    return asyncio.run(calibrating.run())


def test_each_tier_gets_the_highest_level_it_passes(redis):
    models = Models({"fast": 2, "smart": 4})
    status = run(models)
    assert status["state"] == "done"
    assert [(t["tier"], t["level"], t["level_before"]) for t in status["tiers"]] == [("fast", 2, 2), ("smart", 4, 4)]
    assert models.rooms == ["fast", "smart"]
    assert calibration.last_status() == status


def test_a_tier_stops_at_the_first_level_it_fails(redis):
    models = Models({"fast": 2, "smart": 4})
    status = run(models)
    asked = Counter(c.level for tier, case_id in models.asked if tier == "fast" for c in CASES if c.id == case_id)
    assert sorted(asked) == [1, 2, 3]
    level_3 = sum(1 for c in CASES if c.level == 3)
    allowed_wrong = level_3 - calibration.needed(level_3)
    assert asked[3] == allowed_wrong + 1     # failed as soon as that was certain
    assert status["tiers"][0]["levels"]["3"]["failed"] == allowed_wrong + 1


def test_a_level_stops_once_it_is_passed(redis):
    models = Models({"fast": 1, "smart": 1})
    status = run(models)
    tally = status["tiers"][0]["levels"]["1"]
    assert tally["passed"] == calibration.needed(tally["total"])
    assert tally["skipped"] == tally["total"] - tally["passed"]


def test_a_level_below_that_fails_caps_the_tier(redis):
    """Right at level 2 and 3 doesn't count if level 1 was failed."""
    level_1 = [c.id for c in CASES if c.level == 1]
    models = Models({"fast": 3, "smart": 3}, wrong_at={"fast": set(level_1[:5])})
    status = run(models)
    assert status["tiers"][0]["level"] == 0
    assert level_of({"1": {"passed": 15, "total": 15}, "2": {"passed": 2, "total": 15},
                     "3": {"passed": 15, "total": 15}}) == 1


def test_models_measured_before_arent_asked_again(redis):
    run(Models({"fast": 2, "smart": 4}))
    again = Models({"fast": 7, "smart": 7})      # would score differently if asked
    status = run(again)
    assert again.asked == [] and again.rooms == []
    assert [t["level"] for t in status["tiers"]] == [2, 4]
    fresh = Models({"fast": 3, "smart": 4})
    assert [t["level"] for t in run(fresh, fresh=True)["tiers"]] == [3, 4]


def test_a_run_that_was_interrupted_carries_on(redis):
    models = Models({"fast": 2, "smart": 4})

    async def stops_after_five(tier, model, messages, max_tokens):
        if len(models.asked) == 5:
            raise asyncio.CancelledError
        return await Models.ask(models, tier, model, messages, max_tokens)

    calibrating = Calibration([("fast", "qwen2.5:1.5b", 2)], stops_after_five, run_here, models.make_room)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(calibrating.run())
    assert calibration.last_status()["state"] == "stopped"
    models.asked.clear()
    status = run(models, tiers=[("fast", "qwen2.5:1.5b", 2)])
    assert status["tiers"][0]["level"] == 2
    assert not {"reply-ok", "uppercase", "paris-yes", "two-plus-two", "repeat"} & {c for _, c in models.asked}


def test_a_tier_that_cant_start_is_reported_and_the_rest_carry_on(redis):
    models = Models({"fast": 2, "smart": 4})

    async def smart_doesnt_fit(tier, model, messages, max_tokens):
        if tier == "smart":
            raise RuntimeError("Model 'smart' can't start: not enough memory")
        return await Models.ask(models, tier, model, messages, max_tokens)

    status = asyncio.run(Calibration(
        [("smart", "llama3.2:3b", 4), ("fast", "qwen2.5:1.5b", 2)], smart_doesnt_fit, run_here, models.make_room,
    ).run())
    smart, fast = status["tiers"]
    assert smart["error"] == "Model 'smart' can't start: not enough memory" and smart["level"] == 0
    assert fast["level"] == 2 and status["state"] == "done"


def test_replies_and_grades_are_kept_to_look_at(redis):
    run(Models({"fast": 2, "smart": 4}))
    kept = calibration.results("qwen2.5:1.5b", VERSION)
    failed = [r for r in kept.values() if not r["passed"]]
    assert failed and all(r["reply"] == "I don't know." and r["why"] for r in failed)


# ── In the gateway, and `peag calibrate` ─────────────────────────────────────

@pytest.fixture
def tiers_answer(cluster, models, monkeypatch):
    """fast and smart are running and answer the cases right up to these levels."""
    import main
    from conftest import chat_reply
    monkeypatch.setattr(main, "run_python", run_here)
    cluster.running("fast", "smart")
    right_up_to = {"fast": 2, "smart": 4}

    async def respond(server, body):
        case = next(c for c in CASES if list(c.messages) == body["messages"])
        assert (body["temperature"], body["stream"], body["max_tokens"]) == (0, False, case.max_tokens)
        return chat_reply(body, case.reference if case.level <= right_up_to[server] else "I don't know.")
    models.respond = respond
    return right_up_to


def wait_for_the_end(http, served):
    import time
    for _ in range(600):
        status = http.get(f"{served}/v1/calibrate").json()
        if status["state"] != "running":
            return status
        time.sleep(0.05)
    raise AssertionError("still running")


def test_calibrating_in_the_gateway(served, tiers_answer):
    import httpx
    http = httpx.Client(headers={"Authorization": "Bearer test-key"}, timeout=30)
    assert http.get(f"{served}/v1/calibrate").json() == {"state": "never"}
    started = http.post(f"{served}/v1/calibrate", json={}).json()
    assert started["state"] == "running" and [t["tier"] for t in started["tiers"]] == ["fast", "smart"]
    status = wait_for_the_end(http, served)
    assert status["state"] == "done"
    assert [(t["tier"], t["model"], t["level"]) for t in status["tiers"]] == [("fast", "qwen2.5:1.5b", 2), ("smart", "llama3", 4)]
    failures = http.get(f"{served}/v1/calibrate", params={"replies": "true"}).json()["tiers"][0]["failures"]
    assert failures and {f["level"] for f in failures} == {3} and failures[0]["reply"] == "I don't know."


def test_one_calibration_at_a_time_and_only_of_tiers_that_exist(served, tiers_answer, monkeypatch):
    import httpx
    import main
    http = httpx.Client(headers={"Authorization": "Bearer test-key"}, timeout=30)
    assert http.post(f"{served}/v1/calibrate", json={"tiers": ["huge"]}).status_code == 404
    gate = asyncio.Event()

    async def slow(*args):
        await gate.wait()
        return "never"
    monkeypatch.setattr(main, "_calibration_ask", slow)
    assert http.post(f"{served}/v1/calibrate", json={"tiers": ["fast"]}).status_code == 200
    assert http.post(f"{served}/v1/calibrate", json={}).status_code == 409
    stopped = http.delete(f"{served}/v1/calibrate").json()
    assert stopped["state"] == "stopped" and [t["tier"] for t in stopped["tiers"]] == ["fast"]


def test_a_run_the_gateway_lost_is_interrupted(gateway, redis):
    calibration._write(calibration.STATUS_KEY, {"state": "running", "tiers": []})
    assert gateway.get("/v1/calibrate").json()["state"] == "interrupted"


def test_calibrating_needs_a_key(gateway):
    gateway.headers.pop("Authorization")
    assert gateway.post("/v1/calibrate", json={}).status_code == 401
    assert gateway.get("/v1/calibrate").status_code == 401


def test_peag_calibrate_measures_and_sets_the_levels(peag_cli, tiers_answer):
    tiers_answer["smart"] = 5   # smart does better than its level says
    code, output = peag_cli("calibrate", PEAG_YES="1")
    assert code == 0, output
    assert "Calibrating fast, smart." in output
    assert "  fast: 1: 12/12  2: 12/12  3: 0/4  -> level 2" in output
    table = output[output.index("TIER"):].splitlines()
    assert table[1].split()[:4] == ["fast", "qwen2.5:1.5b", "2", "2"]
    assert table[2].split()[:4] == ["smart", "llama3", "4", "5"]
    assert "Measured levels that differ from the tiers' levels now:\n  smart: 5" in output
    assert "Set smart to level 5" in output
    assert peag_cli.kubectl() == ['kubectl patch modelconfig smart -n ai --type=merge -p {"spec":{"level":5}}']


def test_peag_calibrate_asks_before_it_sets_anything(peag_cli, tiers_answer):
    tiers_answer["fast"] = 3
    code, output = peag_cli("calibrate", "fast")
    assert code == 0, output
    assert "fast: 3" in output and "Not set." in output
    assert peag_cli.kubectl() == []


def test_peag_calibrate_status_failures_and_stop(peag_cli, tiers_answer):
    assert "No calibration yet" in peag_cli("calibrate", "status")[1]
    peag_cli("calibrate", "fast")
    code, output = peag_cli("calibrate", "status")
    assert code == 0 and "Calibration done" in output and "fast" in output
    code, output = peag_cli("calibrate", "failures", "fast")
    assert code == 0 and output.startswith("== fast failed ") and "(level 3)" in output and "I don't know." in output
    code, output = peag_cli("calibrate", "stop")
    assert code == 0 and "Calibration done" in output


def test_calibrating_a_small_tier_stops_the_idle_bigger_one(gateway, cluster, monkeypatch):
    """On a machine with room for one model, smart is running and fast is to be measured."""
    import main
    import state
    cluster.running("smart")
    state.set_state("fast", state.ModelState.COLD)
    cluster.room_for_one = True
    asyncio.run(main._calibration_room("fast"))
    assert list(cluster.deployments) == []          # smart stopped; the first question starts fast
    assert state.get_state("smart") == state.ModelState.COLD
