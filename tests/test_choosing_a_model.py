"""Which model answers a request."""
import pytest
from openai import NotFoundError, OpenAI

from task_intelligence import level_for

# The layout of the prompts Open WebUI sends to name a chat, shortened
NAME_THIS_CHAT = """### Task:
Generate a concise title summarizing the chat history.
### Guidelines:
- The title should clearly represent the main theme. Prioritize accuracy over creativity.
- Your entire response must consist solely of the JSON object, without markdown code fences.
### Output:
JSON format: { "title": "your concise title here" }
### Chat History:
<chat_history>
USER: Say hi
ASSISTANT: Hi!
</chat_history>"""


@pytest.fixture
def openai(gateway):
    """The real OpenAI library, talking to the gateway."""
    gateway.base_url = "http://testserver/v1/"
    return OpenAI(api_key="test-key", base_url="http://testserver/v1", http_client=gateway, max_retries=0)


def hello(text="Say hi"):
    return [{"role": "user", "content": text}]


@pytest.mark.parametrize("name, tier, runs", [
    ("fast", "fast", "qwen2.5:1.5b"),
    ("smart", "smart", "llama3"),
    ("qwen2.5:1.5b", "fast", "qwen2.5:1.5b"),
    ("llama3", "smart", "llama3"),
    ("llama3:latest", "smart", "llama3"),
    ("peag-auto", "fast", "qwen2.5:1.5b"),
    ("peag-auto:latest", "fast", "qwen2.5:1.5b"),
])
def test_every_name_for_a_model_works(ask, cluster, models, name, tier, runs):
    cluster.running("fast", "smart")
    assert ask(name).status_code == 200
    server, path, body = models.requests[-1]
    assert (server, path, body["model"]) == (tier, "/v1/chat/completions", runs)


def test_the_rest_of_the_request_reaches_the_model_unchanged(ask, cluster, models):
    cluster.running("fast")
    ask("fast", "Hello", temperature=0.3, max_tokens=7)
    assert models.requests[-1][2] == {
        "model": "qwen2.5:1.5b", "messages": hello("Hello"), "temperature": 0.3, "max_tokens": 7,
    }


@pytest.mark.parametrize("prompt, tier", [
    ("What is the capital of Nigeria?", "fast"),
    ("Write a python function that adds two numbers", "smart"),
    ("### Task: fix the bug in my code", "smart"),  # a person's, not Open WebUI's
])
def test_auto_picks_by_prompt(ask, cluster, models, prompt, tier):
    cluster.running("fast", "smart")
    ask("peag-auto", prompt)
    assert models.requests[-1][0] == tier


@pytest.mark.parametrize("running, tier", [
    ([], "fast"), (["fast"], "fast"), (["smart"], "smart"), (["fast", "smart"], "fast"),
])
def test_chats_are_named_by_a_model_that_is_running(gateway, cluster, models, running, tier):
    assert level_for(hello(NAME_THIS_CHAT)) > 2  # as an ordinary prompt it would get more than fast
    cluster.running(*running)
    reply = gateway.post("/api/chat", json={"model": "peag-auto:latest", "messages": hello(NAME_THIS_CHAT)})
    assert reply.status_code == 200
    assert models.requests[-1][0] == tier


@pytest.mark.parametrize("asked, allowed", [(None, 1000), (-1, 1000), (5000, 1000), (50, 50)])
@pytest.mark.parametrize("model", ["peag-auto", "fast", "qwen2.5:1.5b"])
def test_naming_a_chat_cant_take_forever(gateway, cluster, models, model, asked, allowed):
    cluster.running("fast")
    gateway.post("/api/chat", json={
        "model": model, "messages": hello(NAME_THIS_CHAT),
        "options": {"temperature": 0.1, **({"num_predict": asked} if asked else {})},
    })
    assert models.requests[-1][2]["options"] == {"temperature": 0.1, "num_predict": allowed}
    gateway.post("/v1/chat/completions", json={
        "model": model, "messages": hello(NAME_THIS_CHAT), **({"max_tokens": asked} if asked else {}),
    })
    assert models.requests[-1][2]["max_tokens"] == allowed


def test_ordinary_replies_arent_limited(gateway, cluster, models):
    cluster.running("fast")
    gateway.post("/api/chat", json={"model": "fast", "messages": hello("Write a long story")})
    assert not models.requests[-1][2].get("options")
    gateway.post("/v1/chat/completions", json={"model": "fast", "messages": hello("Write a long story")})
    assert "max_tokens" not in models.requests[-1][2]


def test_openai_library_lists_models(openai):
    names = [m.id for m in openai.models.list()]
    assert names == ["peag-auto", "fast", "smart", "qwen2.5:1.5b", "llama3"]
    assert openai.models.retrieve("qwen2.5:1.5b").id == "qwen2.5:1.5b"


def test_two_tiers_with_one_model_are_listed_once(openai, cluster):
    cluster.configs["smart"]["modelName"] = "qwen2.5:1.5b"
    assert [m.id for m in openai.models.list()].count("qwen2.5:1.5b") == 1


def test_openai_library_reads_replies(openai, cluster):
    cluster.running("fast")
    reply = openai.chat.completions.create(model="peag-auto", messages=hello())
    assert reply.choices[0].message.content == "Hi!"
    stream = openai.chat.completions.create(model="peag-auto", messages=hello(), stream=True)
    assert "".join(c.choices[0].delta.content for c in stream) == "Hi!"


def test_unknown_model_is_refused_with_the_list(openai, models):
    with pytest.raises(NotFoundError) as e:
        openai.chat.completions.create(model="gpt-4", messages=hello())
    assert "no model 'gpt-4'" in e.value.body["message"]
    assert "peag-auto, fast, smart, qwen2.5:1.5b, llama3" in e.value.body["message"]
    assert models.requests == []


@pytest.mark.parametrize("body", [{}, {"model": None}, {"model": ""}, {"model": 5}])
def test_missing_or_invalid_model_name(gateway, body):
    reply = gateway.post("/v1/chat/completions", json={**body, "messages": hello()})
    assert reply.status_code == 400


def test_auto_endpoint(gateway, cluster, models):
    cluster.running("fast")
    assert gateway.post("/v1/chat/completions/auto", json={"messages": hello()}).status_code == 200
    assert models.requests[-1][0] == "fast"
    assert gateway.post("/v1/chat/completions/auto", json={"messages": []}).status_code == 400


def test_open_webui_sees_the_models(gateway):
    names = [m["name"] for m in gateway.get("/api/tags").json()["models"]]
    assert names == ["peag-auto:latest", "qwen2.5:1.5b", "llama3:latest"]


def test_unknown_model_in_the_ollama_api_gets_ollamas_answer(gateway, models):
    reply = gateway.post("/api/chat", json={"model": "nosuch", "messages": hello()})
    assert (reply.status_code, reply.json()) == (404, {"error": "model not found"})
    assert models.requests[-1][0] == "ollama"
