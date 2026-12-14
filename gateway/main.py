import asyncio
import logging
import json
import time
from contextlib import AsyncExitStack
import httpx
from fastapi import FastAPI, Request, HTTPException
from fastapi.exception_handlers import http_exception_handler
from fastapi.responses import Response, StreamingResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from state import (
    ModelState, get_state, set_state,
    update_last_request, increment_pending, decrement_pending
)
from model_client import REPLY_TIMEOUT_SECONDS, model_client
from scheduler import (
    UNSCHEDULABLE_GRACE_SECONDS, ModelUnavailable, check_startup, ensure_warm, spin_up,
    wait_until_warm, _get_model_config
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="PEAG Gateway",
    description="Dynamic GPU/CPU orchestrator for local LLMs",
    version="0.1.0",
)

# Auth is registered before CORS so CORS ends up outermost: preflights are
# answered without a key, and 401 responses still carry CORS headers.
from auth import require_api_key
app.middleware("http")(require_api_key)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _openai_error(message: str, status_code: int) -> dict:
    """The "error" object OpenAI clients read the reason for a failure from."""
    kind = "server_error" if status_code >= 500 else "invalid_request_error"
    return {"message": message, "type": kind, "param": None, "code": status_code}


@app.exception_handler(ModelUnavailable)
async def model_unavailable(request: Request, exc: ModelUnavailable):
    if request.url.path.startswith("/v1/chat/"):
        error = _openai_error(str(exc), 503)
    else:
        error = str(exc)  # what Ollama clients such as Open WebUI show to the user
    return JSONResponse({"detail": str(exc), "error": error}, status_code=503)


@app.exception_handler(HTTPException)
async def http_error(request: Request, exc: HTTPException):
    if not request.url.path.startswith("/v1/chat/"):
        return await http_exception_handler(request, exc)
    return JSONResponse(
        {"detail": exc.detail, "error": _openai_error(str(exc.detail), exc.status_code)},
        status_code=exc.status_code,
        headers=exc.headers,
    )


# Where the model pods are reachable inside the cluster
# peag-{model_name}.ai.svc.cluster.local is the DNS pattern we use
OLLAMA_PORT = 11434


def model_url(model_name: str) -> str:
    return f"http://peag-{model_name}.ai.svc.cluster.local:{OLLAMA_PORT}"


# ── Health check ──────────────────────────────────────────────────────────────
@app.get("/health")
async def health():
    return {"status": "ok", "service": "peag-gateway"}


# ── Model state endpoint — used by dashboards and the idle watcher ────────────
@app.get("/models/{model_name}/state")
async def model_state(model_name: str):
    state = get_state(model_name)
    return {"model": model_name, "state": state.value}


# ── Main inference endpoint — OpenAI-compatible ───────────────────────────────
@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    body = await request.json()
    model_name = body.get("model")

    if not model_name:
        raise HTTPException(status_code=400, detail="model field is required")

    logger.info(f"Request for model: {model_name}")

    state = get_state(model_name)
    increment_pending(model_name)
    update_last_request(model_name)

    try:
        # ── WARM: proxy straight through ─────────────────────────────────────
        if state == ModelState.WARM:
            return await _proxy_request(model_name, body, request)

        mc_spec = _get_model_config(model_name) or {}
        cold_start_behaviour = mc_spec.get("coldStartBehaviour", "queue")

        # ── COLD: spin it up ─────────────────────────────────────────────────
        if state == ModelState.COLD:
            logger.info(f"{model_name} is cold — triggering spin-up")
            triggered = await spin_up(model_name)
            if not triggered:
                raise HTTPException(
                    status_code=404,
                    detail=f"No ModelConfig found for model: {model_name}",
                )

            if cold_start_behaviour == "503":
                # Return immediately — client should retry
                raise HTTPException(
                    status_code=503,
                    headers={"Retry-After": "30"},
                    detail=f"Model {model_name} is cold. Spin-up triggered — retry in ~30s.",
                )

        # ── WARMING: another request already triggered spin-up, just wait ────
        else:
            logger.info(f"{model_name} is warming — waiting for readiness")

        if cold_start_behaviour == "sse" and body.get("stream"):
            return await _stream_when_ready(model_name, body, request)

        # "queue", and every request that didn't ask for a stream: hold it until warm
        warm = await wait_until_warm(
            model_name, timeout=300 if state == ModelState.COLD else 900
        )
        if not warm:
            raise HTTPException(
                status_code=503,
                detail=f"Model {model_name} did not become ready in time. Try again shortly.",
            )
        return await _proxy_request(model_name, body, request)

    finally:
        decrement_pending(model_name)


# ── /api/tags — return all available models across all ModelConfigs ────────────
@app.get("/api/tags")
async def api_tags():
    """
    Open WebUI calls this to list available models.
    We return all models defined in ModelConfigs so the UI shows them.
    """
    from scheduler import _get_model_config
    from kubernetes import client, config as kube_config

    try:
        kube_config.load_incluster_config()
    except Exception:
        kube_config.load_kube_config()

    custom = client.CustomObjectsApi()
    configs = custom.list_namespaced_custom_object(
        group="peag.io",
        version="v1alpha1",
        namespace="ai",
        plural="modelconfigs",
    )

    models = [
        {
            "name": "peag-auto:latest",
            "model": "peag-auto:latest",
            "modified_at": "2026-01-01T00:00:00Z",
            "size": 0,
            "digest": "",
            "details": {
                "family": "peag",
                "parameter_size": "auto",
                "quantization_level": "auto",
            }
        }
    ]

    for mc in configs.get("items", []):
        spec = mc.get("spec", {})
        name = mc["metadata"]["name"]
        model_id = spec.get("modelName", name)
        # Ollama names are "name:tag"; only default the tag when there isn't one
        # (otherwise "qwen2.5:1.5b" would be listed as "qwen2.5:1.5b:latest").
        tagged = model_id if ":" in model_id else f"{model_id}:latest"
        models.append({
            "name": tagged,
            "model": tagged,
            "modified_at": "2026-01-01T00:00:00Z",
            "size": 0,
            "digest": "",
            "details": {
                "family": "llama",
                "parameter_size": "unknown",
                "quantization_level": "unknown",
            }
        })

    return {"models": models}


@app.get("/api/version")
async def api_version():
    """Open WebUI calls this to check Ollama version."""
    return {"version": "0.1.0"}


# ── Ollama native API passthrough (for Open WebUI compatibility) ───────────────
@app.api_route("/api/{path:path}", methods=["GET", "POST", "DELETE"])
async def ollama_passthrough(path: str, request: Request):
    """
    Open WebUI calls Ollama's native /api/* endpoints.
    This passthrough lets Open WebUI work through the PEAG gateway
    without any changes to Open WebUI's config.
    """
    body = await request.body()

    # Try to extract model name from body
    model_name = None
    config_name = None
    try:
        import json
        parsed = json.loads(body)
        model_name = parsed.get("model")
    except Exception:
        pass

    if model_name:
        # Strip :latest suffix
        model_name = model_name.replace(":latest", "")
        
        # peag-auto — route through task intelligence
        if model_name == "peag-auto":
            body_json = json.loads(body)
            messages = body_json.get("messages", [])
            from task_intelligence import route, extract_prompt
            prompt = extract_prompt(messages)
            task_type, config_name, complexity = route(prompt, is_agent=False)
            mc_spec = _get_model_config(config_name)
            actual_model = mc_spec.get("modelName", config_name) if mc_spec else config_name
            body_json["model"] = actual_model
            logger.info(f"peag-auto: task={task_type} complexity={complexity} → {config_name} ({actual_model})")
            await ensure_warm(config_name)
            update_last_request(config_name)
            body = json.dumps(body_json).encode()
            target_url = f"{model_url(config_name)}/api/{path}"
            return await _relay(
                request, config_name, request.method, target_url,
                content=body, headers={"Content-Type": "application/json"},
            )
        
        # Find the ModelConfig that owns this model
        from scheduler import find_config_by_model_name
        config_name = find_config_by_model_name(model_name)
        if config_name:
            await ensure_warm(config_name)
            update_last_request(config_name)
            target_url = f"{model_url(config_name)}/api/{path}"
        else:
            target_url = f"http://ollama.ai.svc.cluster.local:{OLLAMA_PORT}/api/{path}"
    else:
        # No model specified — route to the static Ollama deployment
        target_url = f"http://ollama.ai.svc.cluster.local:{OLLAMA_PORT}/api/{path}"

    return await _relay(
        request, config_name, request.method, target_url,
        content=body, headers={"Content-Type": "application/json"},
    )


# ── Internal proxy helpers ────────────────────────────────────────────────────
class _RelayResponse(StreamingResponse):
    """Streams a model's reply, and always closes the connection to the model after it."""

    def __init__(self, reply: httpx.Response, connection: AsyncExitStack):
        super().__init__(
            reply.aiter_bytes(),
            status_code=reply.status_code,
            media_type=reply.headers.get("content-type"),
        )
        self._connection = connection

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            await self._connection.aclose()


async def _relay(request: Request, model_name: str | None, method: str, url: str, **content):
    """
    Forward a request and stream the reply back as it arrives, with the status and
    content type the model gave it. model_name is None for the plain Ollama server.
    """
    name = f"model '{model_name}'" if model_name else "Ollama"
    connection = AsyncExitStack()

    async def open_reply() -> httpx.Response:
        http = await connection.enter_async_context(model_client(model_name))
        return await connection.enter_async_context(http.stream(method, url, **content))

    # A reply that isn't streamed only starts once the model has written all of it,
    # so watch for clients that give up before that
    opening = asyncio.create_task(open_reply())
    disconnect = asyncio.create_task(_wait_for_disconnect(request))
    reply = None
    try:
        await asyncio.wait({opening, disconnect}, return_when=asyncio.FIRST_COMPLETED)
        if not opening.done():
            # Nobody is waiting any more; closing the connection stops the model
            logger.info(f"Client disconnected — cancelling the request to {name}")
            return Response(status_code=499)
        reply = opening.result()
    except httpx.ReadTimeout:
        raise HTTPException(
            status_code=504,
            detail=f"{name[0].upper()}{name[1:]} didn't finish its reply within {REPLY_TIMEOUT_SECONDS}s.",
        )
    except httpx.HTTPError as e:
        logger.error(f"Request to {name} failed: {e!r}")
        raise ModelUnavailable(f"Lost the connection to {name}. Try again.")
    finally:
        disconnect.cancel()
        if reply is None:
            opening.cancel()
            await asyncio.wait({opening})
            await connection.aclose()
    return _RelayResponse(reply, connection)


def _with_backend_model(model_name: str, body: dict) -> dict:
    """
    Clients address models by ModelConfig name ("fast"); the backend only
    knows the underlying model ("tinyllama"), so translate before forwarding.
    """
    if body.get("model") == model_name:
        mc_spec = _get_model_config(model_name)
        if mc_spec and mc_spec.get("modelName"):
            return {**body, "model": mc_spec["modelName"]}
    return body


async def _wait_for_disconnect(request: Request) -> None:
    # Not request.is_disconnected(): behind an HTTP middleware it never sees it
    while (await request.receive())["type"] != "http.disconnect":
        pass


async def _proxy_request(model_name: str, body: dict, request: Request):
    """Forward a chat completion request to the model's pod."""
    return await _relay(
        request, model_name, "POST", f"{model_url(model_name)}/v1/chat/completions",
        json=_with_backend_model(model_name, body),
    )


# How long a streaming request waits for a starting model before its response begins.
# Once it has begun the status code is fixed at 200, so this leaves time to find out
# that the model can't start and answer 503 instead.
STREAM_HOLD_SECONDS = min(UNSCHEDULABLE_GRACE_SECONDS + 5, 15)


async def _stream_when_ready(model_name: str, body: dict, request: Request, timeout: int = 300):
    """
    Answer a streaming request for a model that is still starting.

    The response is a normal chat completion stream. If the model takes long to
    start, SSE comments (lines starting with ":") keep the connection open;
    clients ignore those. Raises ModelUnavailable if the model can't start.
    """
    start = time.monotonic()
    while time.monotonic() - start < STREAM_HOLD_SECONDS:
        if await check_startup(model_name):
            return await _proxy_request(model_name, body, request)
        await asyncio.sleep(2)

    target = f"{model_url(model_name)}/v1/chat/completions"
    payload = _with_backend_model(model_name, body)

    async def stream_response():
        try:
            while not await check_startup(model_name):
                if time.monotonic() - start > timeout:
                    raise ModelUnavailable(
                        f"Model '{model_name}' did not become ready in time. Try again shortly."
                    )
                yield f": {model_name} is starting\n\n"
                await asyncio.sleep(3)

            async with model_client(model_name) as http:
                async with http.stream("POST", target, json=payload) as resp:
                    if resp.status_code != 200:
                        reason = (await resp.aread()).decode(errors="replace")[:500]
                        raise ModelUnavailable(f"Model '{model_name}' returned an error: {reason}")
                    async for chunk in resp.aiter_bytes():
                        yield chunk
        except (ModelUnavailable, httpx.HTTPError) as e:
            # Too late for a status code; this is how OpenAI reports errors mid-stream
            message = str(e) or f"Lost the connection to model '{model_name}'."
            logger.error(f"Streaming request for {model_name} failed: {message}")
            yield f"data: {json.dumps({'error': _openai_error(message, 503)})}\n\n"

    return StreamingResponse(
        stream_response(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",  # disable nginx buffering
        },
    )


# ── Start idle watcher and agent scheduler as background tasks on startup ───
@app.on_event("startup")
async def start_watcher():
    from watcher import run_watcher
    from agent_scheduler import run_agent_scheduler
    asyncio.create_task(run_watcher())
    asyncio.create_task(run_agent_scheduler())
    logger.info("Idle watcher and agent scheduler started")


# ── PEAG custom Prometheus metrics ───────────────────────────────────────────
from prometheus_client import Counter, Histogram, Gauge, make_asgi_app
import time as time_module

# Track every request by model and whether it was a cold or warm hit
REQUEST_COUNTER = Counter(
    "peag_requests_total",
    "Total requests handled by PEAG",
    ["model", "start_type"]  # start_type: cold | warm | warming
)

# Track cold-start latency — the key metric for the demo
COLD_START_HISTOGRAM = Histogram(
    "peag_cold_start_seconds",
    "Time taken to warm a model from cold",
    ["model"],
    buckets=[5, 10, 20, 30, 45, 60, 90, 120]
)

# Track how many models are currently warm
WARM_MODELS_GAUGE = Gauge(
    "peag_warm_models_total",
    "Number of models currently warm"
)

# Expose /metrics endpoint for Prometheus to scrape
metrics_app = make_asgi_app()
app.mount("/metrics", metrics_app)


# ── Auto-routing: classify prompt and select model automatically ──────────────
@app.post("/v1/chat/completions/auto")
async def auto_chat_completions(request: Request):
    """
    OpenAI-compatible endpoint that automatically selects the right model
    based on the prompt content. Clients don't need to specify a model.
    """
    from task_intelligence import route, extract_prompt

    body = await request.json()
    messages = body.get("messages", [])
    prompt = extract_prompt(messages)

    if not prompt:
        raise HTTPException(status_code=400, detail="No user message found")

    task_type, model_name, complexity = route(prompt, is_agent=False)
    logger.info(f"Task intelligence: type={task_type} complexity={complexity} model={model_name}")

    # Resolve actual model identifier from ModelConfig
    mc_spec = _get_model_config(model_name)
    actual_model = mc_spec.get("modelName", model_name) if mc_spec else model_name
    body["model"] = actual_model
    logger.info(f"Resolved model: {model_name} → {actual_model}")
    logger.info(f"Auto-routing: task={task_type} → model={actual_model}")

    # Add classification metadata to the request for metrics
    REQUEST_COUNTER.labels(model=actual_model, start_type="auto").inc()
    update_last_request(model_name)
    increment_pending(model_name)

    try:
        state = get_state(model_name)

        if state == ModelState.COLD:
            await spin_up(model_name)
            warm = await wait_until_warm(model_name, timeout=300)
            if not warm:
                raise HTTPException(
                    status_code=503,
                    detail=f"Model {model_name} timed out during cold start"
                )
        elif state == ModelState.WARMING:
            warm = await wait_until_warm(model_name)
            if not warm:
                raise HTTPException(status_code=503, detail="Model not ready")

        return await _proxy_request(model_name, body, request)

    finally:
        decrement_pending(model_name)




@app.get("/")
async def root():
    return {
        "service": "PEAG Gateway",
        "version": "0.1.0",
        "status": "running",
        "endpoints": {
            "health": "/health",
            "models": "/api/tags",
            "chat": "/v1/chat/completions",
            "auto_chat": "/v1/chat/completions/auto",
            "docs": "/docs"
        }
    }


# ── Agent endpoints ───────────────────────────────────────────────────────────

@app.get("/v1/agents")
async def list_agents():
    """List all configured agents."""
    from agent_executor import _get_all_agent_configs
    configs = _get_all_agent_configs()
    agents = []
    for ac in configs:
        spec = ac.get("spec", {})
        agents.append({
            "id": ac["metadata"]["name"],
            "name": spec.get("name", ac["metadata"]["name"]),
            "model": spec.get("model", "auto"),
            "tools": spec.get("tools", []),
            "schedule": spec.get("schedule"),
        })
    return {"agents": agents}


@app.post("/v1/agents/{agent_name}/run")
async def run_agent_endpoint(agent_name: str, request: Request):
    """Run an agent with a user message."""
    from agent_executor import run_agent
    body = await request.json()
    user_message = body.get("message", "")
    history = body.get("history", [])

    if not user_message:
        raise HTTPException(status_code=400, detail="message field is required")

    logger.info(f"Running agent: {agent_name}")
    result = await run_agent(agent_name, user_message, history)
    return result


@app.get("/v1/agents/{agent_name}")
async def get_agent(agent_name: str):
    """Get details of a specific agent."""
    from agent_executor import _get_agent_config
    spec = _get_agent_config(agent_name)
    if not spec:
        raise HTTPException(status_code=404, detail=f"Agent '{agent_name}' not found")
    return {"agent": agent_name, "spec": spec}


@app.delete("/v1/agents/{agent_name}")
async def delete_agent(agent_name: str):
    """Delete an AgentConfig CRD from Kubernetes."""
    from kubernetes import client, config as kube_config
    from kubernetes.client.rest import ApiException

    try:
        kube_config.load_incluster_config()
    except Exception:
        kube_config.load_kube_config()

    custom = client.CustomObjectsApi()
    try:
        custom.delete_namespaced_custom_object(
            group="peag.io",
            version="v1alpha1",
            namespace="ai",
            plural="agentconfigs",
            name=agent_name,
        )
        logger.info(f"Agent '{agent_name}' deleted")
        return {"deleted": agent_name, "status": "ok"}
    except ApiException as e:
        if e.status == 404:
            raise HTTPException(status_code=404, detail=f"Agent '{agent_name}' not found")
        raise HTTPException(status_code=500, detail=str(e))


# ── Agent Builder — natural language → AgentConfig CRD ───────────────────────

class BuildAgentRequest(BaseModel):
    description: str


@app.post("/v1/agents/build")
async def build_agent(request: BuildAgentRequest):
    """
    Create an agent from a plain-English description.

    The gateway sends the description to the smart model, which returns
    a structured AgentConfig spec. PEAG validates it and applies it to
    Kubernetes as an AgentConfig CRD.

    Example body:
      {
        "description": "Search the web every morning and post a summary to Slack"
      }
    """
    from agent_builder import build_agent_from_description

    description = request.description.strip()
    if not description:
        raise HTTPException(status_code=400, detail="description field is required")

    logger.info(f"Building agent from description: {description[:80]}...")

    try:
        result = await build_agent_from_description(description)
        return result
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        logger.error(f"Agent build failed: {e}")
        raise HTTPException(status_code=500, detail=f"Agent build failed: {e}")


# ── Tool Registry endpoints ───────────────────────────────────────────────────

class ToolAssignment(BaseModel):
    tool: str
    model: str


class BulkAssignRequest(BaseModel):
    assignments: list[ToolAssignment]


class RegisterToolRequest(BaseModel):
    name: str
    label: str
    description: str
    category: str = "general"
    default_model: str = "auto"
    parameters: dict = {}


@app.get("/v1/tools")
async def list_tools():
    """
    List all available tools with their current model assignments.

    Returns built-in tools (web_search, code_runner, file_reader, etc.)
    plus any custom tools registered via POST /v1/tools.
    Each tool includes its 'assigned_model' field showing which ModelConfig
    it's currently mapped to.
    """
    from tool_registry import list_tools as _list_tools
    return {"tools": _list_tools()}


@app.get("/v1/tools/{tool_name}")
async def get_tool(tool_name: str):
    """Get details of a single tool including its current model assignment."""
    from tool_registry import get_tool as _get_tool
    tool = _get_tool(tool_name)
    if not tool:
        raise HTTPException(status_code=404, detail=f"Tool '{tool_name}' not found")
    return tool


@app.put("/v1/tools/{tool_name}/assign")
async def assign_tool(tool_name: str, body: ToolAssignment):
    """
    Assign a tool to a specific model config.

    Example body:
      { "tool": "code_runner", "model": "smart" }

    After this, any agent using code_runner will route that tool's
    model selection to the "smart" ModelConfig.
    """
    from tool_registry import assign_tool_to_model

    if body.tool != tool_name:
        raise HTTPException(
            status_code=400,
            detail="tool name in URL and body must match"
        )

    try:
        result = assign_tool_to_model(tool_name, body.model)
        return {"status": "ok", "tool": result}
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/v1/tools/assign-bulk")
async def assign_tools_bulk(body: BulkAssignRequest):
    """
    Assign multiple tools to models in one call.
    Useful for saving the whole Agent Studio tool board at once.

    Example body:
      {
        "assignments": [
          { "tool": "code_runner", "model": "smart" },
          { "tool": "web_search", "model": "fast" },
          { "tool": "file_reader", "model": "fast" }
        ]
      }
    """
    from tool_registry import assign_tools_bulk as _bulk

    raw = [{"tool": a.tool, "model": a.model} for a in body.assignments]

    try:
        results = _bulk(raw)
        return {"status": "ok", "updated": len(results), "tools": results}
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/v1/tools")
async def register_tool(body: RegisterToolRequest):
    """
    Register a custom tool in the tool registry.

    This lets you add new tool types visible in the Agent Studio.
    For example, you could add a "jira_ticket" tool and map it to
    a specific model config.

    The name must be lowercase letters, numbers, or underscores (2-50 chars).
    Built-in tool names cannot be used.
    """
    from tool_registry import register_custom_tool

    try:
        result = register_custom_tool(
            name=body.name,
            label=body.label,
            description=body.description,
            category=body.category,
            default_model=body.default_model,
            parameters=body.parameters,
        )
        return {"status": "created", "tool": result}
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/v1/tools/{tool_name}")
async def delete_tool(tool_name: str):
    """Delete a custom tool. Built-in tools cannot be deleted."""
    from tool_registry import delete_custom_tool

    try:
        delete_custom_tool(tool_name)
        return {"deleted": tool_name, "status": "ok"}
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=500, detail=str(e))

# ── PUT /v1/agents/{name} — update an existing agent ─────────────────────────
@app.put("/v1/agents/{agent_name}")
async def update_agent(agent_name: str, request: Request):
    """Update an existing AgentConfig CRD."""
    from kubernetes import client, config as kube_config
    try:
        kube_config.load_incluster_config()
    except Exception:
        kube_config.load_kube_config()

    body = await request.json()
    spec = body.get("spec", {})

    if not spec:
        raise HTTPException(status_code=400, detail="spec is required")

    try:
        custom = client.CustomObjectsApi()
        existing = custom.get_namespaced_custom_object(
            group="peag.io", version="v1alpha1",
            namespace="ai", plural="agentconfigs", name=agent_name
        )
        existing["spec"].update(spec)
        custom.replace_namespaced_custom_object(
            group="peag.io", version="v1alpha1",
            namespace="ai", plural="agentconfigs",
            name=agent_name, body=existing
        )
        return {"updated": agent_name, "spec": existing["spec"]}
    except Exception as e:
        raise HTTPException(status_code=404, detail=str(e))
