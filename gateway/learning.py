"""
Learning, from escalations, which kinds of request a tier answers badly.

The router (task_intelligence.py) names the kind of each request: "a fact, or a small
change to a short text", "simple code", "an explanation", ... For each kind and tier
the gateway counts the answers the tier gave and how many of them were escalated
(escalation.py) or rated down in Open WebUI (ratings.py), over the last LEARN_DAYS
days. Once a tier has answered a kind at
least SKIP_AFTER times and at least SKIP_RATE of those answers were escalated,
peag-auto sends that kind straight to the tier above. It only ever moves a kind up,
never below what the router judged.

A skip lasts only while the counts behind it are recent. The skipped tier no longer
answers that kind, so its counts age out; after at most LEARN_DAYS it gets the kind
again and is judged afresh. Counts are kept by the tier's model, so a tier switched to
another model (`peag set-model`) starts afresh too.

`peag learned` shows the counts; `peag learned forget` forgets them.
"""
import logging
import re
import time

import state

logger = logging.getLogger(__name__)

LEARN_DAYS = 14
SKIP_AFTER = 20      # answers of one kind by one tier, before it can be skipped
SKIP_RATE = 0.25     # of those answers escalated
DAY_KEY = "peag:learn:"
CACHE_SECONDS = 60   # how long counts read from Redis are used before reading again

_cache: tuple[float, dict] = (0.0, {})


def kind_of(why: str) -> str:
    """The kind of request, from the router's reason: "450 words" → "N words"."""
    return re.sub(r"\d+", "N", why or "a general request")


def _day(offset: int = 0) -> str:
    return time.strftime("%Y%m%d", time.gmtime(time.time() - offset * 86400))


def count(kind: str, tier: str, model: str, what: str, n: int = 1, day: str | None = None) -> str:
    """
    Add one (or n) to the answers ("answered") or escalations ("escalated") of a kind by
    a tier, today or on the day given. Returns the day, to take it back on (n=-1).
    """
    day = day or _day()
    key = DAY_KEY + day
    try:
        state.redis_client.hincrby(key, "\t".join((kind, tier, model, what)), n)
        state.redis_client.expire(key, (LEARN_DAYS + 1) * 86400)
    except Exception as e:
        logger.warning(f"Couldn't count for learning: {e}")
    return day


def counts(fresh: bool = False) -> dict[tuple[str, str, str], dict[str, int]]:
    """(kind, tier, model) → {"answered": n, "escalated": n} over the last LEARN_DAYS days."""
    global _cache
    read_at, cached = _cache
    if not fresh and time.monotonic() - read_at < CACHE_SECONDS:
        return cached
    totals: dict[tuple[str, str, str], dict[str, int]] = {}
    try:
        for offset in range(LEARN_DAYS):
            for field, n in (state.redis_client.hgetall(DAY_KEY + _day(offset)) or {}).items():
                parts = field.split("\t")
                if len(parts) != 4:
                    continue
                kind, tier, model, what = parts
                entry = totals.setdefault((kind, tier, model), {"answered": 0, "escalated": 0})
                if what in entry:
                    entry[what] += int(n)
    except Exception as e:
        logger.warning(f"Couldn't read what was learned: {e}")
        return cached  # what was read last, or nothing
    _cache = (time.monotonic(), totals)
    return totals


def skips(kind: str, tier: str, model: str) -> bool:
    """Whether peag-auto has learned to send this kind past this tier."""
    seen = counts().get((kind, tier, model))
    return bool(seen) and seen["answered"] >= SKIP_AFTER and seen["escalated"] >= SKIP_RATE * seen["answered"]


def learned_tier(kind: str, chosen, tiers: list):
    """The tier for a kind of request, given the router's choice: higher if it learned so."""
    from tiers import tier_above
    tier = chosen
    while skips(kind, tier.name, tier.model):
        up = tier_above(tier.name, tiers)
        if not up:
            break
        tier = up
    return tier


def summary() -> list[dict]:
    """What was counted, by kind and tier, with whether the tier is skipped for it."""
    return [
        {"kind": kind, "tier": tier, "model": model, **seen, "skipped": skips(kind, tier, model)}
        for (kind, tier, model), seen in sorted(counts(fresh=True).items())
    ]


def forget() -> None:
    """Forget every count, so that the router's judgment alone decides again."""
    global _cache
    state.redis_client.delete(*(DAY_KEY + _day(offset) for offset in range(LEARN_DAYS + 1)))
    _cache = (0.0, {})
