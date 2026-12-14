"""Agents only send results where the user asked."""
import pytest

from agent_builder import _validate_and_sanitize


def build(description, kind="email", target="", tools=()):
    return _validate_and_sanitize({
        "name": "Reporter", "slug": "Daily Reporter!", "systemPrompt": "Report.",
        "tools": list(tools), "outputChannel": {"type": kind, "target": target},
    }, description)


@pytest.mark.parametrize("description, target, kept", [
    ("Email a report to bob@example.com", "bob@example.com", "bob@example.com"),
    ("Email me a report every day", "you@example.com", ""),               # made up
    ("Email a report to jim.bob@example.com", "bob@example.com", ""),      # someone else
    ("Email a report to bob@example.com.ng", "bob@example.com", ""),       # someone else
])
def test_addresses_come_from_the_user(description, target, kept):
    assert build(description, target=target)[1]["outputChannel"] == {"type": "email", "target": kept}


def test_no_channel_unless_asked():
    spec = build("Summarise the news every day", target="a@b.com", tools=["email", "web_search"])[1]
    assert spec["outputChannel"] == {"type": "none", "target": ""}
    assert "email" not in spec["tools"]


def test_slug():
    assert build("Report")[0] == "daily-reporter"
