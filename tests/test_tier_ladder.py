"""The ladder of model tiers: which tier answers, and which stands in when one can't start."""
import pytest

import main
import scheduler
import tiers
from conftest import CPU_MODEL
from state import ModelState, set_state
from test_starting_and_stopping import NO_MEMORY

# Five tiers; fast and smart have no level, as before there were levels
LADDER = {
    "tiny":  {**CPU_MODEL, "modelName": "qwen2.5:0.5b", "level": 1},
    "fast":  {**CPU_MODEL, "modelName": "qwen2.5:1.5b"},
    "mid":   {**CPU_MODEL, "modelName": "llama3.2:3b", "level": 3},
    "smart": {**CPU_MODEL, "modelName": "llama3.1:8b"},
    "large": {**CPU_MODEL, "modelName": "qwen2.5:32b", "level": 6},
}


@pytest.fixture
def ladder(cluster):
    cluster.configs = {name: dict(spec) for name, spec in LADDER.items()}
    return cluster


def configs(specs):
    return [{"metadata": {"name": name}, "spec": spec} for name, spec in specs.items()]


def test_tiers_are_ordered_by_level():
    assert [(t.name, t.level, t.model) for t in tiers.ladder(configs(LADDER))] == [
        ("tiny", 1, "qwen2.5:0.5b"), ("fast", 2, "qwen2.5:1.5b"), ("mid", 3, "llama3.2:3b"),
        ("smart", 4, "llama3.1:8b"), ("large", 6, "qwen2.5:32b"),
    ]


@pytest.mark.parametrize("level", [0, -1, "3", True, None, 2.5])
def test_a_tier_without_a_proper_level_gets_the_default(level):
    assert tiers.level_of({"metadata": {"name": "other"}, "spec": {"level": level}}) == tiers.OTHER_LEVEL


@pytest.mark.parametrize("level, tier", [(1, "tiny"), (2, "fast"), (3, "mid"), (4, "smart"), (5, "large"), (6, "large"), (9, "large")])
def test_a_level_goes_to_the_lowest_tier_at_or_above_it(level, tier):
    assert tiers.tier_for(level, tiers.ladder(configs(LADDER))).name == tier


@pytest.mark.parametrize("running, instead_of_smart", [
    (["mid", "large"], "large"),     # above first: a bigger model can answer anything smaller can
    (["tiny", "mid"], "mid"),        # else the nearest below
    (["fast", "tiny"], "fast"),
    ([], None),
])
def test_the_nearest_running_tier_stands_in(redis, running, instead_of_smart):
    for name in running:
        set_state(name, ModelState.WARM)
    assert tiers.stand_in("smart", tiers.ladder(configs(LADDER))) == instead_of_smart


def ask_auto(gateway, prompt="Hello"):
    return gateway.post("/v1/chat/completions", json={
        "model": "peag-auto", "messages": [{"role": "user", "content": prompt}],
    })


@pytest.mark.parametrize("level, tier", [(1, "tiny"), (2, "fast"), (3, "mid"), (4, "smart"), (5, "large"), (7, "large")])
def test_auto_sends_a_prompt_to_the_lowest_tier_that_can_answer_it(gateway, ladder, models, monkeypatch, level, tier):
    monkeypatch.setattr(main, "judge", lambda messages: (level, "a test"))
    ladder.running(tier)
    assert ask_auto(gateway).status_code == 200
    assert models.requests[-1][0] == tier


def test_auto_uses_the_nearest_running_tier_above_when_its_own_has_no_room(gateway, ladder, models, monkeypatch):
    monkeypatch.setattr(main, "judge", lambda messages: (4, "a test"))
    ladder.running("mid", "large")
    ladder.unschedulable = NO_MEMORY
    for _ in range(2):    # the second time without trying smart again
        assert ask_auto(gateway).status_code == 200
        assert models.requests[-1][0] == "large"
    assert ladder.created == ["peag-smart"]


@pytest.mark.parametrize("running, tier", [([], "tiny"), (["mid", "large"], "mid"), (["large"], "large")])
def test_chats_are_named_by_the_smallest_running_tier(gateway, ladder, models, running, tier):
    from test_choosing_a_model import NAME_THIS_CHAT
    ladder.running(*running)
    assert ask_auto(gateway, NAME_THIS_CHAT).status_code == 200
    assert models.requests[-1][0] == tier


def test_the_tiers_are_listed_in_order_with_their_state(gateway, ladder):
    ladder.running("mid")
    listed = gateway.get("/v1/tiers").json()["tiers"]
    assert [(t["name"], t["level"], t["model"], t["state"]) for t in listed] == [
        ("tiny", 1, "qwen2.5:0.5b", "cold"), ("fast", 2, "qwen2.5:1.5b", "cold"), ("mid", 3, "llama3.2:3b", "warm"),
        ("smart", 4, "llama3.1:8b", "cold"), ("large", 6, "qwen2.5:32b", "cold"),
    ]
    assert {t["hardware"] for t in listed} == {"cpu"}


def run_agent(gateway, ladder, model, tools=()):
    ladder.agents["helper"] = {"name": "Helper", "model": model, "tools": list(tools)}
    return gateway.post("/v1/agents/helper/run", json={"message": "Say hi"}).json()


def test_an_agent_can_name_any_tier(gateway, ladder, models):
    ladder.running("large")
    assert run_agent(gateway, ladder, "large")["model_used"] == "large"


def test_an_agent_naming_a_tier_that_isnt_there_gets_one_picked(gateway, ladder, models):
    ladder.running("fast")
    assert run_agent(gateway, ladder, "gone")["model_used"] == "fast"     # "Say hi" is trivial


def test_an_agent_that_must_call_tools_gets_the_lowest_tier_that_calls_them(gateway, ladder, models):
    ladder.running("mid")
    assert tiers.TOOL_LEVEL == 3
    assert run_agent(gateway, ladder, "tiny", tools=["code_runner"])["model_used"] == "mid"


def test_a_tier_can_have_its_own_volume():
    spec = {**CPU_MODEL, "volume": "ollama-models-large"}
    pod = scheduler._build_deployment("large", spec).spec.template.spec
    assert pod.volumes[0].persistent_volume_claim.claim_name == "ollama-models-large"


def test_the_agent_builder_leaves_the_model_to_the_router():
    import agent_builder
    spec = {"name": "Coder", "slug": "coder", "model": "smart", "systemPrompt": "Write code."}
    assert agent_builder._validate_and_sanitize(spec, "Writes python code")[1]["model"] == "auto"
    assert '"model"' not in agent_builder.BUILDER_SYSTEM_PROMPT
