"""
Measuring the level each tier really answers at, on this machine: `peag calibrate`.

calibration/cases.yaml holds prompts at every level (see tests/routing_cases.yaml for
what each level means), each with a check that grades a reply without a person:
words or numbers it must contain, JSON it must hold, limits on its length, Python
tests its code must pass, or rows its SQL query must return. Code runs in a sandbox
pod (sandbox.py), never in the gateway.

Each tier answers the cases level by level, from 1 up, at temperature 0. A level is
passed with at least PASS_SHARE of its cases right, and a tier's level is the highest
level it passes along with every level below it. A level stops as soon as its result
is certain, and a tier stops at the first level it fails, so small models finish quickly.

Replies and grades are kept in Redis by model and case, so a run that was stopped or
interrupted carries on where it was, and models measured before aren't asked again
unless the run is fresh.
"""
import asyncio
import hashlib
import json
import logging
import math
import pathlib
import re
import secrets
import time
from dataclasses import dataclass, field
from fractions import Fraction

import yaml

import state

logger = logging.getLogger(__name__)

CASES_FILE = pathlib.Path(__file__).parent / "calibration" / "cases.yaml"
PASS_SHARE = 0.8              # of a level's cases, to pass it: 4 in 5
STATUS_KEY = "peag:calibration"
RESULTS_KEY = "peag:calibration:"   # + model: case → result
REPLY_KEPT = 3000             # characters of each reply kept, to see why it failed


# ── The cases ────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Case:
    id: str
    level: int
    messages: tuple
    check: dict
    max_tokens: int
    reference: str
    wrong: tuple = field(default=())


def load_cases(path: pathlib.Path = CASES_FILE) -> tuple[list[Case], str]:
    """The cases, from level 1 up, and a version that changes whenever they do."""
    text = path.read_text()
    cases = []
    for c in yaml.safe_load(text)["cases"]:
        messages = c.get("messages") or [{"role": "user", "content": c["prompt"]}]
        cases.append(Case(
            id=c["id"], level=int(c["level"]), messages=tuple(messages), check=c["check"],
            max_tokens=int(c.get("max_tokens") or (300 if c["level"] <= 2 else 700)),
            reference=c["reference"], wrong=tuple(c.get("wrong") or ()),
        ))
    cases.sort(key=lambda c: c.level)
    return cases, hashlib.sha256(text.encode()).hexdigest()[:12]


# ── Grading ──────────────────────────────────────────────────────────────────

NUMBER = re.compile(r"-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:/\d+)?|-?\.\d+")
# "Answer: 42", "**Final answer:** 42", "The answer is 42": at the start of a line
ANSWER_LINE = re.compile(r"^\W*(?:the\s+)?(?:final\s+)?answer\W*(?:is)?\s*[:=]?\s*(.*)$", re.I | re.M)
FENCE = re.compile(r"```[ \t]*([\w+-]*)[^\n]*\n(.*?)```", re.S)
LIST_ITEM = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+\S", re.M)


def _number(text: str) -> Fraction | None:
    text = text.replace(",", "")
    try:
        return Fraction(text)
    except (ValueError, ZeroDivisionError):
        return None


def stated_number(reply: str) -> Fraction | None:
    """The number a reply gives as its answer: on its last "Answer:" line, else its last number."""
    plain = reply.replace("**", "").replace("$", "").replace("\\", "")
    lines = [m.group(1) for m in ANSWER_LINE.finditer(plain) if NUMBER.search(m.group(1))]
    where = lines[-1] if lines else plain
    numbers = NUMBER.findall(where)
    if not numbers:
        return None
    return _number(numbers[0] if lines else numbers[-1])


def code_in(reply: str, languages: tuple[str, ...]) -> str:
    """The code in a reply: its fenced blocks in these languages (or unlabelled), else all of it."""
    blocks = [(lang.lower(), body) for lang, body in FENCE.findall(reply)]
    chosen = [body for lang, body in blocks if lang in languages or not lang]
    if not chosen:
        return reply.strip()
    # A block that only shows how to call the code would fail on its own: keep definitions
    defining = [b for b in chosen if re.search(r"^\s*(?:def|class|import|from|select|with|create)\b", b, re.I | re.M)]
    return "\n\n".join(defining or chosen[:1])


def _json_in(reply: str):
    """The last JSON object or list in a reply: models often show the format before the answer."""
    decoder, found, i = json.JSONDecoder(), None, 0
    while True:
        starts = [j for j in (reply.find("{", i), reply.find("[", i)) if j >= 0]
        if not starts:
            return found
        start = min(starts)
        try:
            found, end = decoder.raw_decode(reply, start)
            i = end
        except ValueError:
            i = start + 1


def _holds(found, expected) -> bool:
    """found has everything expected: the same keys and values, strings compared loosely."""
    if isinstance(expected, dict):
        return isinstance(found, dict) and all(
            any(_holds(v, value) for k, v in found.items() if str(k).lower() == str(key).lower())
            for key, value in expected.items()
        )
    if isinstance(expected, list):
        return isinstance(found, list) and len(found) == len(expected) and all(
            _holds(f, e) for f, e in zip(found, expected))
    if isinstance(expected, str):
        return isinstance(found, str) and found.strip().lower() == expected.strip().lower()
    if isinstance(expected, bool) or expected is None:
        return found is expected
    if isinstance(expected, (int, float)):
        return isinstance(found, (int, float)) and not isinstance(found, bool) and math.isclose(found, expected, rel_tol=1e-6)
    return found == expected


def sentences(text: str) -> int:
    """Roughly: text ending in . ! or ?, then a space or the end."""
    parts = re.split(r"(?<=[.!?])[\"'”’)\]]*\s+", text.strip())
    return sum(1 for p in parts if re.search(r"\w", p))


def _words(text: str) -> int:
    return len(re.findall(r"[\w'’-]+", text))


async def grade(case: Case, reply: str, run_code) -> tuple[bool, str]:
    """
    Whether a reply passes the case's check, and why not. run_code(program) runs Python
    in a sandbox and returns what it printed.
    """
    check = case.check
    if not reply.strip():
        return False, "empty reply"
    text = reply.strip()
    for pattern in check.get("must", []):
        if not re.search(pattern, text, re.I | re.M):
            return False, f"doesn't have /{pattern}/"
    for pattern in check.get("must_not", []):
        if re.search(pattern, text, re.I | re.M):
            return False, f"has /{pattern}/"
    for part in check.get("contains", []):
        if part not in text:
            return False, f"doesn't contain {part!r}"
    if "exactly" in check:
        if text.strip(" .!\"'`\n").lower() != str(check["exactly"]).lower():
            return False, f"isn't exactly {check['exactly']!r}"
    if "words" in check:
        low, high = check["words"]
        if not low <= _words(text) <= high:
            return False, f"{_words(text)} words, not {low}-{high}"
    if "sentences" in check:
        want = check["sentences"]
        low, high = (want, want) if isinstance(want, int) else want
        if not low <= sentences(text) <= high:
            return False, f"{sentences(text)} sentences, not {want}"
    if "lines" in check:
        lines = [l for l in text.splitlines() if l.strip()]
        if len(lines) != check["lines"]:
            return False, f"{len(lines)} lines, not {check['lines']}"
    if "items" in check:
        items = len(LIST_ITEM.findall(text))
        if items != check["items"]:
            return False, f"{items} list items, not {check['items']}"
    if "number" in check:
        expected, found = Fraction(str(check["number"])), stated_number(text)
        tolerance = Fraction(str(check.get("tolerance", 0)))
        if found is None or abs(found - expected) > tolerance:
            return False, f"answer {float(found) if found is not None else None}, not {check['number']}"
    if "json" in check:
        found = _json_in(text)
        if isinstance(check["json"], dict) and isinstance(found, list) and len(found) == 1:
            found = found[0]  # the one object asked for, in a list
        if not _holds(found, check["json"]):
            return False, "its JSON doesn't hold what was asked"
    if "python" in check or "sql" in check:
        nonce = secrets.token_hex(8)
        if "python" in check:
            program = f"{code_in(text, ('python', 'py', 'python3'))}\n\n{check['python']}\nprint({nonce!r})\n"
        else:
            query = code_in(text, ("sql", "sqlite"))
            program = (
                "import json, sqlite3\ndb = sqlite3.connect(':memory:')\n"
                f"db.executescript({check['sql']['setup']!r})\n"
                f"rows = [list(r) for r in db.execute({query!r})]\n"
                f"expected = {json.dumps(check['sql']['rows'])}\n"
                + ("rows, expected = sorted(map(json.dumps, rows)), sorted(map(json.dumps, expected))\n"
                   if not check["sql"].get("ordered") else "")
                + "assert rows == expected, rows\n"
                f"print({nonce!r})\n"
            )
        output = await run_code(program)
        if nonce not in output:
            return False, "its code fails the tests: " + " ".join(output.split())[-300:]
    return True, ""


# ── Running ──────────────────────────────────────────────────────────────────

def needed(total: int) -> int:
    return math.ceil(PASS_SHARE * total)


def level_of(levels: dict) -> int:
    """The highest level passed along with every level below it; 0 if none."""
    reached = 0
    for level in sorted(levels, key=int):
        if levels[level]["passed"] < needed(levels[level]["total"]):
            break
        reached = int(level)
    return reached


def _read(key: str, default=None):
    try:
        found = state.redis_client.get(key)
        return json.loads(found) if found else default
    except Exception as e:
        logger.warning(f"Couldn't read {key}: {e}")
        return default


def _write(key: str, value) -> None:
    try:
        state.redis_client.set(key, json.dumps(value))
    except Exception as e:
        logger.warning(f"Couldn't save {key}: {e}")


def _kept(model: str, version: str, case_id: str) -> dict | None:
    try:
        found = state.redis_client.hget(RESULTS_KEY + model, f"{version}:{case_id}")
        return json.loads(found) if found else None
    except Exception:
        return None


def _keep(model: str, version: str, case_id: str, result: dict) -> None:
    try:
        state.redis_client.hset(RESULTS_KEY + model, f"{version}:{case_id}", json.dumps(result))
    except Exception as e:
        logger.warning(f"Couldn't keep a calibration result: {e}")


def results(model: str, version: str) -> dict[str, dict]:
    """The kept replies and grades of a model for this version of the cases, by case."""
    try:
        found = state.redis_client.hgetall(RESULTS_KEY + model) or {}
    except Exception:
        return {}
    prefix = f"{version}:"
    return {k[len(prefix):]: json.loads(v) for k, v in found.items() if k.startswith(prefix)}


class Calibration:
    """One run: every tier asked, level by level. Its progress is kept in Redis."""

    def __init__(self, tiers: list, ask, run_code, make_room, fresh: bool = False):
        self.tiers = tiers          # (name, model, level now), from the lowest tier up
        self.ask = ask              # async (tier, model, messages, max_tokens) -> reply
        self.run_code = run_code    # async (program) -> output
        self.make_room = make_room  # async (tier) -> None: stop idle tiers so it can start
        self.fresh = fresh
        self.cases, self.version = load_cases()
        self.status = {
            "state": "running", "started": int(time.time()), "finished": None,
            "version": self.version, "pass_share": PASS_SHARE,
            "tiers": [
                {"tier": name, "model": model, "level_before": level, "level": None, "error": None,
                 "now": None, "levels": {}}
                for name, model, level in tiers
            ],
        }

    def save(self) -> None:
        _write(STATUS_KEY, self.status)

    async def run(self) -> dict:
        self.save()
        try:
            for entry in self.status["tiers"]:
                await self._tier(entry)
            self.status["state"] = "done"
        except asyncio.CancelledError:
            self.status["state"] = "stopped"
            raise
        except Exception as e:
            logger.exception("Calibration failed")
            self.status["state"], self.status["error"] = "failed", str(e)
        finally:
            self.status["finished"] = int(time.time())
            for entry in self.status["tiers"]:
                entry["now"] = None
            self.save()
        return self.status

    async def _tier(self, entry: dict) -> None:
        tier, model = entry["tier"], entry["model"]
        by_level: dict[int, list[Case]] = {}
        for case in self.cases:
            by_level.setdefault(case.level, []).append(case)
        made_room = False
        for level, cases in sorted(by_level.items()):
            tally = entry["levels"][str(level)] = {"passed": 0, "failed": 0, "skipped": 0, "total": len(cases)}
            for case in cases:
                if tally["passed"] >= needed(len(cases)):
                    tally["skipped"] += 1  # passed already, whatever the rest do
                    continue
                result = None if self.fresh else _kept(model, self.version, case.id)
                if result is None:
                    entry["now"] = case.id
                    self.save()
                    try:
                        if not made_room:
                            await self.make_room(tier)
                            made_room = True
                        result = await self._ask(tier, model, case)
                    except Exception as e:  # e.g. the model can't start here
                        entry["error"] = str(e) or type(e).__name__
                        logger.warning(f"Calibrating {tier}: {entry['error']}")
                        entry["level"] = level_of({k: v for k, v in entry["levels"].items() if int(k) < level})
                        return
                    _keep(model, self.version, case.id, result)
                tally["passed" if result["passed"] else "failed"] += 1
                self.save()
                if tally["failed"] > len(cases) - needed(len(cases)):
                    break  # failed, whatever the rest do
            if tally["passed"] < needed(len(cases)):
                break  # higher levels can't count
        entry["level"] = level_of(entry["levels"])
        logger.info(f"Calibrated {tier} ({model}): level {entry['level']}")

    async def _ask(self, tier: str, model: str, case: Case) -> dict:
        started = time.monotonic()
        reply = await self.ask(tier, model, list(case.messages), case.max_tokens)
        seconds = round(time.monotonic() - started, 1)
        passed, why = await grade(case, reply, self.run_code)
        logger.info(f"Calibrating {tier}: {case.id} {'passed' if passed else 'failed: ' + why} ({seconds}s)")
        return {"passed": passed, "why": why, "seconds": seconds, "reply": reply[:REPLY_KEPT]}


def last_status() -> dict | None:
    return _read(STATUS_KEY)
