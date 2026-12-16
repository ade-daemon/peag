"""
Moving a peag-auto request up the ladder when the model that answered got it wrong.

peag-auto picks the smallest model it judges able to answer (task_intelligence.py),
and sometimes judges wrong. These are the signs, and what follows:

  - The same conversation comes again soon after, as Open WebUI's Regenerate sends it:
    the tier above the one that answered it last time answers it.
  - The next message complains about the answer ("that's wrong", "try again"): the
    tier above the one that gave that answer answers the complaint.
  - A reply that isn't streamed is empty or goes round in a loop: the tier above
    answers again before the client sees it. A streamed reply has gone to the client
    by then; Regenerate is the way up for those.

To recognise a conversation the gateway remembers, for a day, which tier answered
it: a hash of its messages, not the text. Open WebUI sends the chat and user ids
(the X-PEAG-Chat and X-PEAG-User headers, set by the installer), so one person's
Regenerate never moves anyone else's chats up; other clients are told apart by
their API key. Each escalation is logged and kept in Redis (the newest
ESCALATIONS_KEPT), for learning which prompts the router judges too low.
"""
import hashlib
import json
import logging
import re
import time

from prometheus_client import Counter

import state
from task_intelligence import extract_prompt

logger = logging.getLogger(__name__)

# How long the gateway remembers which tier answered a conversation, for complaints
REMEMBER_SECONDS = 24 * 3600
# The same conversation sent again within this is a Regenerate, not a new question
AGAIN_SECONDS = 30 * 60
ESCALATIONS_KEY = "peag:escalations"
ESCALATIONS_KEPT = 1000

ESCALATIONS = Counter(
    "peag_escalations_total",
    "peag-auto requests moved up a tier because the answer looked wrong",
    ["from_tier", "to_tier", "reason"],
)

# Phrases that say the last answer was wrong, in a short message that follows it
COMPLAINT = re.compile(
    r"\b(?:"
    r"(?:that|this|it|that answer|the answer|your answer|you)(?:'s|’s| is| are|'re|’re| was)\s+"
    r"(?:(?:still|just|completely|totally|all|clearly|simply)\s+)?"
    r"(?:wrong|incorrect|not (?:right|correct|true|it|what i (?:asked|wanted|meant))|nonsense|rubbish)"
    r"|wrong answer|not correct|incorrect|nope|wrong again"
    r"|(?:does|did|do|is|was)(?:n[’']?t| not) (?:work|working|compile|run)|won[’']?t (?:work|compile|run)"
    r"|(?:that|this|it) (?:makes|made) no sense|try again|are you sure"
    r"|you made (?:a|an) (?:mistake|error)|not what i (?:asked|wanted|meant)"
    r"|is (?:that|this|it) (?:right|correct|true)|double[- ]check|check (?:it |that )?again"
    r")\b",
    re.IGNORECASE,
)
COMPLAINT_MOST_WORDS = 40


def who_asks(api_key: str | None, chat: str | None, user: str | None) -> str:
    """Who a conversation belongs to: the Open WebUI user and chat, else the API key."""
    if chat:
        return f"chat:{user or ''}:{chat}"
    return "key:" + hashlib.sha256((api_key or "").encode()).hexdigest()[:16]


def _text(content) -> str:
    if isinstance(content, list):  # content given in parts
        return json.dumps(content, sort_keys=True)
    return str(content or "").strip()


def _conversation_key(who: str, messages: list) -> str:
    # System messages are left out: clients can put the date and time in them
    said = [
        [m.get("role"), _text(m.get("content"))]
        for m in messages
        if isinstance(m, dict) and m.get("role") in ("user", "assistant")
    ]
    digest = hashlib.sha256(json.dumps([who, said]).encode()).hexdigest()
    return f"peag:answered:{digest}"


def remember(who: str, messages: list, tier: str) -> None:
    """Note that this tier answered this conversation."""
    if not extract_prompt(messages):
        return
    try:
        state.redis_client.set(
            _conversation_key(who, messages),
            json.dumps({"tier": tier, "at": time.time()}),
            ex=REMEMBER_SECONDS,
        )
    except Exception as e:
        logger.warning(f"Couldn't note which tier answered: {e}")


def _answered_by(who: str, messages: list) -> tuple[str, float] | None:
    """The tier that answered this conversation, and how many seconds ago."""
    try:
        found = state.redis_client.get(_conversation_key(who, messages))
    except Exception as e:
        logger.warning(f"Couldn't look up which tier answered: {e}")
        return None
    if not found:
        return None
    try:
        record = json.loads(found)
        return record["tier"], time.time() - float(record["at"])
    except (ValueError, KeyError, TypeError):
        return None


def is_complaint(text: str) -> bool:
    return len(text.split()) <= COMPLAINT_MOST_WORDS and bool(COMPLAINT.search(text))


def answered_wrong(who: str, messages: list) -> tuple[str, str] | None:
    """
    The tier whose answer this request says was wrong, and why: "asked again" or
    "complaint". None if it doesn't say so, or the gateway doesn't know the tier.
    """
    if not messages or not isinstance(messages[-1], dict) or messages[-1].get("role") != "user":
        return None
    before = _answered_by(who, messages)
    if before and before[1] < AGAIN_SECONDS:
        return before[0], "asked again"
    if (
        len(messages) >= 3
        and isinstance(messages[-2], dict)
        and messages[-2].get("role") == "assistant"
        and is_complaint(_text(messages[-1].get("content")))
    ):
        before = _answered_by(who, messages[:-2])
        if before:
            return before[0], "complaint"
    return None


def record_escalation(messages: list, level: int, from_tier: str, to_tier: str, reason: str) -> None:
    logger.info(f"Escalating: {from_tier} → {to_tier} ({reason}, judged level {level})")
    ESCALATIONS.labels(from_tier=from_tier, to_tier=to_tier, reason=reason).inc()
    entry = {
        "at": int(time.time()), "level": level, "from": from_tier, "to": to_tier,
        "reason": reason, "prompt": (extract_prompt(messages) or "")[:1000],
    }
    try:
        state.redis_client.lpush(ESCALATIONS_KEY, json.dumps(entry))
        state.redis_client.ltrim(ESCALATIONS_KEY, 0, ESCALATIONS_KEPT - 1)
    except Exception as e:
        logger.warning(f"Couldn't keep the escalation: {e}")


# ── Replies that are plainly no good ───────────────────────────────────────────
LOOP_SHORTEST = 20    # characters in the repeated part
LOOP_LONGEST = 1500
LOOP_TIMES = 3        # it ends with the same part this many times in a row,
LOOP_LEAST = 200      # over at least this many characters


def is_looping(text: str) -> bool:
    """Whether the text ends by repeating the same stretch of it, over and over."""
    text = " ".join(text.split())
    for period in range(LOOP_SHORTEST, min(LOOP_LONGEST, len(text) // LOOP_TIMES) + 1):
        tail = text[-max(period * LOOP_TIMES, LOOP_LEAST):]
        if len(tail) < LOOP_LEAST:
            return False
        if tail[period:] == tail[:-period]:
            return True
    return False


def reply_problem(body: bytes) -> str | None:
    """
    "empty" or "loop" for a whole reply, OpenAI's or Ollama's, that is no good;
    None if it looks like an answer, or isn't a chat reply at all.
    """
    try:
        data = json.loads(body)
        if "choices" in data:
            message = data["choices"][0].get("message") or {}
        else:
            message = data.get("message")
        if not isinstance(message, dict):
            return None
    except (ValueError, AttributeError, IndexError, KeyError, TypeError):
        return None
    if message.get("tool_calls"):
        return None
    content = message.get("content")
    if not isinstance(content, str):
        return None
    if not content.strip():
        return "empty"
    if is_looping(content):
        return "loop"
    return None
