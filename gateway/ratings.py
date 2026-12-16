"""
Thumbs up and down from Open WebUI, as a sign of which answers were wrong.

Regenerate and complaints show that an answer was wrong only when someone asks again
(escalation.py). Rating an answer down in Open WebUI says so too, and more often:
people rate an answer down and move on. A rating down counts for learning
(learning.py) as an escalation of the tier that wrote the answer, so that kinds of
request a tier keeps getting rated down for go to the tier above.

Open WebUI sends the id of each answer it asks for (the X-PEAG-Message header, set by
the installer), and the gateway remembers which tier wrote it, for LEARN_DAYS days.
A sidecar in the Open WebUI pod passes the ratings people give on to the gateway
(k8s/open-webui/open-webui-deployment.yaml), and may pass the same one again:

  - Rated down: counted, once. Not if the answer was already counted wrong because
    it was regenerated or complained about, and the other way round.
  - Rated up after being rated down: what the rating down counted is taken back.
  - An answer the gateway doesn't know (not by peag-auto, or too long ago): ignored.
"""
import hashlib
import json
import logging
import time

from prometheus_client import Counter

import escalation
import learning
import state
from task_intelligence import judge
from tiers import ladder, tier_above

logger = logging.getLogger(__name__)

REPLY_KEY = "peag:reply:"
REMEMBER_SECONDS = learning.LEARN_DAYS * 86400

RATINGS = Counter(
    "peag_ratings_total",
    "Answers by peag-auto that people rated in Open WebUI, by the tier that wrote them",
    ["tier", "rating"],
)


def _key(who: str, message: str) -> str:
    return REPLY_KEY + hashlib.sha256(json.dumps([who, message]).encode()).hexdigest()


def remember_reply(who: str, message: str, tier: str, model: str, kind: str) -> None:
    """Note that this tier, running this model, wrote the answer with this id in Open WebUI."""
    record = {"tier": tier, "model": model, "kind": kind, "at": time.time()}
    _save(who, message, record)


def _load(who: str, message: str) -> dict | None:
    try:
        found = state.redis_client.get(_key(who, message))
        return json.loads(found) if found else None
    except Exception as e:
        logger.warning(f"Couldn't look up an answer: {e}")
        return None


def _save(who: str, message: str, record: dict) -> None:
    left = int(REMEMBER_SECONDS - (time.time() - record["at"]))
    if left <= 0:
        return
    try:
        state.redis_client.set(_key(who, message), json.dumps(record), ex=left)
    except Exception as e:
        logger.warning(f"Couldn't note an answer: {e}")


def counted_wrong(who: str, message: str | None) -> bool:
    """
    Note that the answer with this id was found wrong by Regenerate or a complaint.
    Returns whether to count it for learning: not if it was rated down already.
    """
    record = _load(who, message) if message else None
    if not record:
        return True
    if record.get("wrong"):
        return False
    record["wrong"] = "asked again"
    _save(who, message, record)
    return True


def rate(who: str, message: str, rating: int, prompt: str | None = None) -> str:
    """
    Take a rating of the answer with this id: -1 down, 1 up, 0 none. Returns what came
    of it: "counted", "taken back", "counted already", "nothing to do" or "unknown".
    """
    record = _load(who, message)
    if not record:
        return "unknown"
    tier, model, kind = record["tier"], record["model"], record["kind"]
    if rating < 0:
        if record.get("rated_down"):
            return "counted already"
        record["rated_down"] = True
        RATINGS.labels(tier=tier, rating="down").inc()
        if record.get("wrong"):
            _save(who, message, record)
            return "counted already"  # regenerated or complained about
        record["wrong"] = "rated down"
        record["counted_on"] = learning.count(kind, tier, model, "escalated")
        first = not record.get("kept")
        record["kept"] = True
        _save(who, message, record)
        if first:  # not again for a change of mind
            _keep(tier, kind, prompt)
        logger.info(f"Rated down: an answer by {tier} ({kind})")
        return "counted"
    if not record.get("rated_down"):
        if rating > 0 and not record.get("rated_up"):
            record["rated_up"] = True
            RATINGS.labels(tier=tier, rating="up").inc()
            _save(who, message, record)
        return "nothing to do"
    record["rated_down"] = False
    if rating > 0:
        record["rated_up"] = True
        RATINGS.labels(tier=tier, rating="up").inc()
    if record.get("wrong") != "rated down":
        _save(who, message, record)
        return "nothing to do"
    learning.count(kind, tier, model, "escalated", n=-1, day=record.pop("counted_on", None))
    record.pop("wrong")
    _save(who, message, record)
    logger.info(f"Rating down taken back: an answer by {tier} ({kind})")
    return "taken back"


def _keep(tier: str, kind: str, prompt: str | None) -> None:
    """Keep it with the escalations, as if it had gone to the tier above."""
    from scheduler import list_model_configs
    try:
        tiers = ladder(list_model_configs())
    except Exception:
        tiers = []
    up = tier_above(tier, tiers)
    messages = [{"role": "user", "content": prompt}] if prompt else []
    level = judge(messages)[0] if messages else 0
    escalation.keep(level, kind, tier, up.name if up else tier, "rated down", prompt)
