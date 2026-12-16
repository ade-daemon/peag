"""How well peag-auto picks a model: scored against the cases in routing_cases.yaml."""
import pathlib
from collections import Counter

import pytest
import yaml

from task_intelligence import level_for

HERE = pathlib.Path(__file__).parent
# Tune the router on these; the held-out cases say how it does on prompts it wasn't tuned on
SETS = {name: yaml.safe_load((HERE / file).read_text())["cases"]
        for name, file in (("cases", "routing_cases.yaml"), ("held out", "routing_holdout.yaml"))}
CASES = SETS["cases"]

# Ladders of tiers, by level: every level, and the two tiers the installer sets up
LADDERS = {"seven tiers": [1, 2, 3, 4, 5, 6, 7], "fast and smart": [2, 4]}


def messages(case):
    if "prompt" in case:
        return [{"role": "user", "content": case["prompt"]}]
    return [{"role": role, "content": text} for turn in case["conversation"] for role, text in turn.items()]


def tier(level, ladder):
    """The tier that answers a prompt of this level: the lowest one at the level or above."""
    return next((t for t in ladder if t >= level), ladder[-1])


def score(ladder, cases=CASES):
    """How many cases got the right tier, one too small (a poor answer) or one too big (slower)."""
    counts, misses = Counter(), []
    for case in cases:
        chosen, needed = tier(level_for(messages(case)), ladder), tier(case["level"], ladder)
        verdict = "right" if chosen == needed else "too small" if chosen < needed else "too big"
        counts[verdict] += 1
        if verdict != "right":
            misses.append(f"{verdict:9} chose {chosen}, needs {needed}: {messages(case)[-1]['content'][:70]!r}")
    return counts, misses


def report():
    lines = []
    for set_name, cases in SETS.items():
        for name, ladder in LADDERS.items():
            counts, misses = score(ladder, cases)
            lines.append(f"{set_name}, {name}: {counts['right']} right, {counts['too small']} too small, "
                         f"{counts['too big']} too big, of {len(cases)}")
    return "\n".join(lines)


@pytest.mark.parametrize("cases", SETS.values(), ids=SETS)
def test_every_case_has_one_level_and_a_message_to_answer(cases):
    for case in cases:
        assert set(case) in ({"level", "prompt"}, {"level", "conversation"}), case
        assert case["level"] in range(1, 8), case
        assert messages(case)[-1]["role"] == "user" and messages(case)[-1]["content"].strip(), case


@pytest.mark.parametrize("cases", SETS.values(), ids=SETS)
def test_every_level_has_enough_cases_to_count(cases):
    assert min(Counter(case["level"] for case in cases).values()) >= 15


def test_no_case_is_in_both_sets():
    prompts = [{messages(case)[-1]["content"] for case in cases} for cases in SETS.values()]
    assert not prompts[0] & prompts[1]


# The router may not get worse than this. Raise the bar whenever it gets better.
# Measured on 2026-12-16 with the router that judges levels (the one before, which chose
# between fast and smart by keywords: cases 58 and 147 right, held out 27 and 88).
FEWEST_RIGHT = {("cases", "seven tiers"): 207, ("cases", "fast and smart"): 213,
                ("held out", "seven tiers"): 106, ("held out", "fast and smart"): 117}
MOST_TOO_SMALL = {("cases", "seven tiers"): 7, ("cases", "fast and smart"): 2,
                  ("held out", "seven tiers"): 10, ("held out", "fast and smart"): 0}


@pytest.mark.parametrize("cases, ladder", FEWEST_RIGHT, ids=[" ".join(key) for key in FEWEST_RIGHT])
def test_the_router_doesnt_get_worse(cases, ladder):
    counts, misses = score(LADDERS[ladder], SETS[cases])
    assert (counts["right"] >= FEWEST_RIGHT[cases, ladder]
            and counts["too small"] <= MOST_TOO_SMALL[cases, ladder]), report() + "\n\n" + "\n".join(misses)
