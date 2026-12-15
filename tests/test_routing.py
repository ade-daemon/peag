"""How well peag-auto picks a model: scored against the cases in routing_cases.yaml."""
import pathlib
from collections import Counter

import pytest
import yaml

from task_intelligence import level_for

CASES = yaml.safe_load((pathlib.Path(__file__).parent / "routing_cases.yaml").read_text())["cases"]

# Ladders of tiers, by level: every level, and the two tiers the installer sets up
LADDERS = {"seven tiers": [1, 2, 3, 4, 5, 6, 7], "fast and smart": [2, 4]}


def messages(case):
    if "prompt" in case:
        return [{"role": "user", "content": case["prompt"]}]
    return [{"role": role, "content": text} for turn in case["conversation"] for role, text in turn.items()]


def tier(level, ladder):
    """The tier that answers a prompt of this level: the lowest one at the level or above."""
    return next((t for t in ladder if t >= level), ladder[-1])


def score(ladder):
    """How many cases got the right tier, one too small (a poor answer) or one too big (slower)."""
    counts, misses = Counter(), []
    for case in CASES:
        chosen, needed = tier(level_for(messages(case)), ladder), tier(case["level"], ladder)
        verdict = "right" if chosen == needed else "too small" if chosen < needed else "too big"
        counts[verdict] += 1
        if verdict != "right":
            misses.append(f"{verdict:9} chose {chosen}, needs {needed}: {messages(case)[-1]['content'][:70]!r}")
    return counts, misses


def report():
    lines = []
    for name, ladder in LADDERS.items():
        counts, misses = score(ladder)
        lines.append(f"{name}: {counts['right']} right, {counts['too small']} too small, "
                     f"{counts['too big']} too big, of {len(CASES)}")
    return "\n".join(lines)


def test_every_case_has_one_level_and_a_message_to_answer():
    for case in CASES:
        assert set(case) in ({"level", "prompt"}, {"level", "conversation"}), case
        assert case["level"] in range(1, 8), case
        assert messages(case)[-1]["role"] == "user" and messages(case)[-1]["content"].strip(), case


def test_every_level_has_enough_cases_to_count():
    assert min(Counter(case["level"] for case in CASES).values()) >= 15


# The router may not get worse than this. Raise the bar whenever it gets better.
# Measured on 2026-12-16 with the router of before the tier ladder (keywords, two tiers).
FEWEST_RIGHT = {"seven tiers": 58, "fast and smart": 147}
MOST_TOO_SMALL = {"seven tiers": 109, "fast and smart": 68}


@pytest.mark.parametrize("ladder", LADDERS)
def test_the_router_doesnt_get_worse(ladder):
    counts, misses = score(LADDERS[ladder])
    assert counts["right"] >= FEWEST_RIGHT[ladder] and counts["too small"] <= MOST_TOO_SMALL[ladder], (
        report() + "\n\n" + "\n".join(misses))
