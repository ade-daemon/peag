"""
The model tiers, as a ladder from the smallest model to the largest.

Each ModelConfig is a tier with a level: 1 for the smallest models, 7 or more for the
largest (tests/routing_cases.yaml says what each level is trusted with). A request
that needs some level goes to the lowest tier at that level or above.
"""
from dataclasses import dataclass

from state import ModelState, get_state

# The levels of the installer's tiers from before ModelConfigs had one, and of any
# other ModelConfig without one
DEFAULT_LEVELS = {"fast": 2, "smart": 4}
OTHER_LEVEL = 3

# Agents whose model must call tools need at least this: llama3.2:3b called the
# web search tool 9 times in 9, qwen2.5:1.5b (level 2) 0 times in 27
TOOL_LEVEL = 3


@dataclass(frozen=True)
class Tier:
    name: str    # the ModelConfig's name, e.g. "fast"
    level: int
    model: str   # the Ollama model it runs, e.g. "qwen2.5:1.5b"


def backend_model(mc: dict) -> str:
    """The Ollama model a ModelConfig runs, e.g. "qwen2.5:1.5b"."""
    return mc.get("spec", {}).get("modelName") or mc["metadata"]["name"]


def level_of(mc: dict) -> int:
    level = mc.get("spec", {}).get("level")
    if isinstance(level, int) and not isinstance(level, bool) and level >= 1:
        return level
    return DEFAULT_LEVELS.get(mc["metadata"]["name"], OTHER_LEVEL)


def ladder(configs: list[dict]) -> list[Tier]:
    """The tiers, from the lowest level to the highest (by name within a level)."""
    tiers = [Tier(mc["metadata"]["name"], level_of(mc), backend_model(mc)) for mc in configs]
    return sorted(tiers, key=lambda t: (t.level, t.name))


def tier_for(level: int, tiers: list[Tier]) -> Tier | None:
    """The lowest tier at this level or above; the highest tier if none is that high."""
    return next((t for t in tiers if t.level >= level), tiers[-1] if tiers else None)


def stand_in(name: str, tiers: list[Tier]) -> str | None:
    """
    A tier that is running or starting and can answer instead of `name`, which has
    no room to start: the nearest one above it, or else the nearest one below.
    """
    me = next((t for t in tiers if t.name == name), None)
    if not me:
        return None
    running = [t for t in tiers if t.name != name and get_state(t.name) != ModelState.COLD]
    above = [t for t in running if t.level >= me.level]
    if above:
        return above[0].name
    below = [t for t in running if t.level < me.level]
    return below[-1].name if below else None


def smallest_running(tiers: list[Tier]) -> Tier | None:
    """The lowest tier that is warm, or None."""
    return next((t for t in tiers if get_state(t.name) == ModelState.WARM), None)


def tier_above(name: str, tiers: list[Tier]) -> Tier | None:
    """The lowest tier at a higher level than `name`; None for the highest or an unknown tier."""
    me = next((t for t in tiers if t.name == name), None)
    if not me:
        return None
    return next((t for t in tiers if t.level > me.level), None)
