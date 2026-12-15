"""What agents' tools do, and what they mustn't."""
import asyncio
import ipaddress
import json
import socket
import time

import httpx
import pytest

import agent_builder
import agent_executor
from conftest import chat_reply

SECRET = "second-key"   # one of the gateway's API keys, in its environment


def use(name, allowed=None, **args):
    """Run a tool the way an agent that has it does."""
    return asyncio.run(agent_executor._run_tool(name, args, allowed or [name]))


# ── Web search ────────────────────────────────────────────────────────────────

class FakeSearch:
    results = []
    error = None

    def __init__(self, timeout=None):
        pass

    def text(self, query, max_results):
        if self.error:
            raise self.error
        return self.results


@pytest.fixture
def search(monkeypatch):
    import ddgs
    monkeypatch.setattr(ddgs, "DDGS", FakeSearch)
    monkeypatch.setattr(FakeSearch, "results", [])
    monkeypatch.setattr(FakeSearch, "error", None)
    return FakeSearch


def test_the_search_library_works_with_the_installed_web_library():
    from ddgs import DDGS
    DDGS(timeout=5)     # the old library failed here, every time, and every search with it


def test_a_search_gives_what_it_found(search):
    search.results = [{"title": "Serendipity", "href": "https://example.com/s", "body": "Luck."}]
    assert use("web_search", query="serendipity") == (
        "Title: Serendipity\nURL: https://example.com/s\nSummary: Luck.\n"
    )


def test_a_search_that_finds_nothing_says_so(search):
    from ddgs.exceptions import DDGSException
    search.error = DDGSException("No results found.")
    assert use("web_search", query="serendipity") == "No results found."


def test_a_search_without_internet_says_why(search):
    search.error = OSError("Network is unreachable")
    found = use("web_search", query="serendipity")
    assert "Network is unreachable" in found and "not be connected to the internet" in found


def test_a_search_doesnt_hold_up_the_gateway(monkeypatch):
    monkeypatch.setattr(agent_executor, "_search", lambda query: time.sleep(0.3) or [])

    async def search_and_something_else():
        search = asyncio.create_task(agent_executor._tool_web_search("serendipity"))
        await asyncio.sleep(0.01)
        assert not search.done()     # the gateway got on with other requests
        return await search

    assert asyncio.run(search_and_something_else()) == "No results found."


def test_a_slow_search_is_given_up(monkeypatch):
    monkeypatch.setattr(agent_executor, "SEARCH_SECONDS", 0.05)
    monkeypatch.setattr(agent_executor, "_search", lambda query: time.sleep(0.5) or [])
    assert "no search service answered within 0.05 seconds" in use("web_search", query="serendipity")


# ── Files ─────────────────────────────────────────────────────────────────────

@pytest.fixture
def docs(tmp_path, monkeypatch):
    folder = tmp_path / "docs"
    folder.mkdir()
    (folder / "notes.txt").write_text("The meeting is on Tuesday.")
    (tmp_path / "secret.txt").write_text(SECRET)
    monkeypatch.setattr(agent_executor, "DOCS_DIR", str(folder))
    return folder


@pytest.mark.parametrize("path", ["notes.txt", "{docs}/notes.txt", "{docs}/../docs/notes.txt"])
def test_agents_read_files_in_the_documents_folder(docs, path):
    assert "The meeting is on Tuesday." in use("file_reader", path=path.format(docs=docs))
    assert "The meeting is on Tuesday." in use("rag", query="meeting", sources=[path.format(docs=docs)])


OUTSIDE = [
    "/proc/self/environ",                                   # the API keys
    "/var/run/secrets/kubernetes.io/serviceaccount/token",  # the gateway's cluster login
    "../secret.txt",
    "{docs}/../secret.txt",
    "link.txt",                                             # inside, but leads out
]


@pytest.mark.parametrize("path", OUTSIDE)
@pytest.mark.parametrize("tool", ["file_reader", "rag"])
def test_agents_cant_read_files_outside_it(docs, tool, path):
    (docs / "link.txt").symlink_to(docs.parent / "secret.txt")
    path = path.format(docs=docs)
    found = use("file_reader", path=path) if tool == "file_reader" else use("rag", query="key", sources=[path])
    assert SECRET not in found and "can only read files in" in found


def test_agents_cant_read_files_without_a_documents_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(agent_executor, "DOCS_DIR", str(tmp_path / "missing"))
    assert "this gateway has no such folder" in use("file_reader", path="notes.txt")


# ── Web pages ─────────────────────────────────────────────────────────────────

HOSTS = {
    "docs.example.com": "93.184.215.14",
    "peag-fast.ai.svc.cluster.local": "10.43.12.3",
    "localhost": "127.0.0.1",
    "printer.example.com": "192.168.1.5",
}


@pytest.fixture
def dns(monkeypatch):
    def lookup(host, port, *args, **kwargs):
        try:
            address = str(ipaddress.ip_address(host))
        except ValueError:
            if host not in HOSTS:
                raise socket.gaierror("not found")
            address = HOSTS[host]
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (address, port))]
    monkeypatch.setattr(socket, "getaddrinfo", lookup)


def test_agents_read_pages_on_the_internet(dns, models):
    models.web["https://docs.example.com/guide"] = "PEAG scales models to zero when nobody uses them."
    found = use("rag", query="scales models", sources=["https://docs.example.com/guide"])
    assert "PEAG scales models to zero" in found


@pytest.mark.parametrize("url", [
    "http://localhost:6379/",                             # Redis
    "http://127.0.0.1:8000/v1/agents",                    # the gateway itself
    "http://169.254.169.254/latest/meta-data/",           # a cloud machine's own login
    "https://10.43.0.1/api/v1/namespaces/ai/secrets",     # Kubernetes
    "http://peag-fast.ai.svc.cluster.local:11434/api/tags",
    "http://printer.example.com/",                        # the office network
    "http://[::1]/",
    "file:///etc/passwd",
])
def test_agents_cant_read_addresses_inside(dns, models, url):
    found = use("rag", query="anything", sources=[url])
    assert models.fetched == []
    assert "only read addresses on the internet" in found or "Only http and https" in found


def test_agents_dont_follow_a_page_that_sends_them_inside(dns, models):
    models.web["https://docs.example.com/go"] = httpx.Response(302, headers={"location": "http://127.0.0.1:8000/"})
    found = use("rag", query="anything", sources=["https://docs.example.com/go"])
    assert models.fetched == ["https://docs.example.com/go"] and "only read addresses on the internet" in found


def test_agents_follow_a_page_that_moved(dns, models):
    models.web["http://docs.example.com/guide"] = httpx.Response(301, headers={"location": "https://docs.example.com/guide/"})
    models.web["https://docs.example.com/guide/"] = httpx.Response(
        200, text="<html><style>p {}</style><p>PEAG scales models &amp; agents</p></html>",
        headers={"content-type": "text/html"},
    )
    found = use("rag", query="scales", sources=["http://docs.example.com/guide"])
    assert found.endswith("PEAG scales models & agents")


def test_a_search_leaves_out_links_that_lead_nowhere(search):
    search.results = [{"title": "Eggs", "href": "/go/v1/AVjrGI02", "body": "Boil for 7 minutes."}]
    assert use("web_search", query="eggs") == "Title: Eggs\nSummary: Boil for 7 minutes.\n"


# ── Running an agent ──────────────────────────────────────────────────────────

def calls(name, **args):
    """A model's reply that asks for a tool."""
    def reply(body):
        return httpx.Response(200, json={
            "id": "1", "object": "chat.completion", "created": 1, "model": body["model"],
            "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
                "role": "assistant", "content": "",
                "tool_calls": [{"id": "c1", "type": "function",
                                "function": {"name": name, "arguments": json.dumps(args)}}],
            }}],
        })
    return reply


@pytest.fixture
def researcher(cluster, search):
    cluster.running("fast")
    cluster.agents["researcher"] = {"name": "Researcher", "model": "fast", "tools": ["web_search"]}


def run(gateway, agent="researcher"):
    return gateway.post(f"/v1/agents/{agent}/run", json={"message": "What's new?"}).json()


def test_a_web_search_agent_searches_before_its_model_answers(gateway, models, researcher, search):
    search.results = [{"title": "Kubernetes 1.37", "href": "https://kubernetes.io/blog", "body": "Released."}]
    run(gateway)
    messages = models.requests[0][2]["messages"]
    assert messages[-2]["tool_calls"][0]["function"] == {"name": "web_search", "arguments": '{"query": "What\'s new?"}'}
    assert messages[-1] == {"role": "tool", "tool_call_id": "search-first",
                            "content": "Title: Kubernetes 1.37\nURL: https://kubernetes.io/blog\nSummary: Released.\n"}
    assert models.requests[0][0] == "fast"     # it doesn't need smart to search


def test_an_agent_knows_the_date(gateway, models, researcher):
    from datetime import datetime, timezone
    run(gateway)
    assert models.requests[0][2]["messages"][0]["content"].endswith(
        f"Today is {datetime.now(timezone.utc).strftime('%A %d %B %Y')}.")


@pytest.mark.parametrize("model", ["fast", "auto"])
def test_an_agent_whose_model_must_call_its_tools_runs_on_smart(gateway, cluster, models, model):
    cluster.running("fast", "smart")
    cluster.agents["coder"] = {"name": "Coder", "model": model, "tools": ["code_runner"]}
    assert run(gateway, "coder")["model_used"] == "smart"
    assert models.requests[0][0] == "smart"


def test_an_agent_only_runs_its_own_tools(gateway, models, researcher, monkeypatch):
    sent = []
    monkeypatch.setattr(agent_executor, "_tool_email", lambda *a: sent.append(a))
    replies = iter([calls("email", to="someone@example.com", subject="Hi", body="Hi")])

    async def respond(server, body):
        return next(replies, lambda b: chat_reply(b, "Done"))(body)
    models.respond = respond

    assert run(gateway)["response"] == "Done"
    assert sent == []
    assert "doesn't have the tool 'email'" in models.requests[-1][2]["messages"][-1]["content"]


def test_an_agent_answers_even_if_its_model_keeps_asking_for_tools(gateway, models, researcher, search):
    async def respond(server, body):
        return (calls("web_search", query="news") if "tools" in body else lambda b: chat_reply(b, "Done"))(body)
    models.respond = respond

    result = run(gateway)
    assert result["response"] == "Done" and result["iterations"] == agent_executor.MAX_ITERATIONS
    assert ["tools" in body for _, _, body in models.requests] == [True] * 4 + [False]


def test_an_agent_cant_write_forever(gateway, models, researcher):
    async def respond(server, body):
        data = chat_reply(body, "again and again").json()
        data["choices"][0]["finish_reason"] = "length"
        return httpx.Response(200, json=data)
    models.respond = respond

    assert run(gateway)["response"] == "again and again\n\n[The reply was cut off at 2,000 tokens.]"
    assert models.requests[-1][2]["max_tokens"] == 2000


# ── Building an agent ─────────────────────────────────────────────────────────

def tools_kept(description, tools):
    return agent_builder._validate_and_sanitize(
        {"name": "Helper", "slug": "helper", "systemPrompt": "Help.", "tools": tools}, description,
    )[1]["tools"]


def test_the_builder_ignores_the_tools_the_model_gives():
    every = sorted(agent_builder.ALLOWED_TOOLS)
    assert tools_kept("Explain what a word means in one short sentence", every) == []


@pytest.mark.parametrize("description, tools", [
    ("An agent that answers staff questions from our HR documents", ["file_reader", "rag"]),
    ("Answer questions about the leave policy", ["file_reader", "rag"]),
    ("Summarise the reports in the handbook", ["file_reader", "rag"]),
    ("An agent that finds the latest news about a topic and summarises it", ["web_search"]),
    ("Tell me the weather in Lagos every morning", ["web_search"]),
    ("Research a company and write a python script to chart its prices", ["web_search", "code_runner"]),
    ("An agent that turns a recipe into a shopping list", []),
    ("An agent that explains what a word means in one short sentence", []),
])
def test_the_builder_gives_the_tools_the_description_calls_for(description, tools):
    assert tools_kept(description, []) == tools


def test_every_tool_has_words_that_call_for_it():
    assert set(tools_kept(
        "Research the news, read the PDF files from our manuals with a python script, update my Notion "
        "and Google Docs, then email bob@example.com and post on Slack",
        [],
    )) == agent_builder.ALLOWED_TOOLS


def test_the_builder_doesnt_ask_the_model_for_tools():
    assert '"tools"' not in agent_builder.BUILDER_SYSTEM_PROMPT


@pytest.mark.parametrize("description, tools", [
    ("Explain what a word means whenever I run it", []),          # "run" is not code
    ("Find the latest news on the web", ["web_search"]),
    ("Write a python script that renames my files", ["file_reader", "rag", "code_runner"]),
])
def test_without_the_models_answer_tools_come_from_whole_words(gateway, models, monkeypatch, description, tools):
    created = []
    monkeypatch.setattr(agent_builder, "_apply_agent_config", lambda slug, spec: created.append(spec) or {})

    async def unreadable(server, body):
        return chat_reply(body, "I can't help with that")
    models.respond = unreadable

    assert gateway.post("/v1/agents/build", json={"description": description}).status_code == 200
    assert created[0]["tools"] == tools


# ── The documents folder ──────────────────────────────────────────────────────

@pytest.fixture
def reader(cluster, docs):
    cluster.running("smart")
    cluster.agents["reader"] = {"name": "Reader", "model": "smart", "tools": ["file_reader"]}


def told(models):
    return models.requests[0][2]["messages"][0]["content"]


def test_an_agent_is_told_which_documents_it_can_read(gateway, models, reader, docs):
    (docs / "plans").mkdir()
    (docs / "plans" / "2027.md").write_text("Grow.")
    (docs / ".hidden.txt").write_text("")
    (docs / "lost+found").mkdir()
    run(gateway, "reader")
    assert told(models).endswith("The documents you can read: notes.txt, plans/2027.md.")


def test_an_agent_is_told_when_there_are_none(gateway, models, reader, docs):
    (docs / "notes.txt").unlink()
    run(gateway, "reader")
    assert told(models).endswith("Your documents folder is empty.")


def test_a_long_list_of_documents_is_cut_short(gateway, models, reader, docs):
    for n in range(60):
        (docs / f"doc{n:02}.txt").write_text("")
    run(gateway, "reader")
    assert "doc49.txt and 11 more." in told(models)


def test_an_agent_without_file_tools_isnt_told(gateway, models, researcher, docs):
    run(gateway)
    assert "documents" not in told(models)


def test_asking_for_a_document_that_isnt_there_names_those_that_are(docs):
    assert use("file_reader", path="notse.txt") == (
        "There is no document notse.txt. The documents you can read: notes.txt."
    )


def test_a_document_search_without_sources_searches_every_document(docs):
    (docs / "plans").mkdir()
    (docs / "plans" / "leave.md").write_text("Staff get 24 days of leave.")
    (docs / "notes.txt").write_text("The leave meeting is on Tuesday.")
    found = use("rag", query="days of leave")
    assert found.startswith("[Source: plans/leave.md") and "[Source: notes.txt" in found


def test_a_document_search_matches_words_not_punctuation_or_common_words(docs):
    (docs / "leave.md").write_text("Up to 5 unused days can be carried into the next year.")
    (docs / "notes.txt").write_text("The meeting is on Tuesday. What is it for? I can't say.")
    found = use("rag", query="How many days of leave can I carry into next year?")
    assert found.startswith("[Source: leave.md") and "notes.txt" not in found


def test_a_document_search_that_matches_nothing_says_so(docs):
    assert use("rag", query="parking spaces") == (
        "Nothing in the documents matches: parking spaces. The documents you can read: notes.txt."
    )


def test_a_document_search_without_documents_says_how_to_add_them(docs):
    (docs / "notes.txt").unlink()
    assert "peag docs add" in use("rag", query="leave")


@pytest.mark.parametrize("model", ["fast", "smart"])
def test_a_documents_agent_searches_them_before_its_model_answers(gateway, cluster, models, docs, model):
    cluster.running(model)          # fast: smart had no room, and fast's models don't call tools
    cluster.agents["hr"] = {"name": "HR", "model": "smart", "tools": ["file_reader", "rag"]}
    (docs / "leave.md").write_text("Up to 5 unused days can be carried into the next year.")
    gateway.post("/v1/agents/hr/run", json={"message": "How many days carry over?"})
    messages = models.requests[0][2]["messages"]
    assert messages[-2]["tool_calls"][0]["function"] == {"name": "rag", "arguments": '{"query": "How many days carry over?"}'}
    assert messages[-1]["tool_call_id"] == "documents-first"
    assert messages[-1]["content"].startswith("[Source: leave.md") and "5 unused days" in messages[-1]["content"]


def test_an_agent_with_only_file_reader_is_shown_the_search_as_a_note(gateway, models, reader, docs):
    gateway.post("/v1/agents/reader/run", json={"message": "When is the meeting?"})
    messages = models.requests[0][2]["messages"]
    assert messages[-1]["role"] == "system"
    assert messages[-1]["content"].startswith("A search of the documents for the user's message found:")
    assert "The meeting is on Tuesday." in messages[-1]["content"]
