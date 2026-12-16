import asyncio
import logging
import json
import time
from contextlib import AsyncExitStack
from dataclasses import dataclass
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
    UNSCHEDULABLE_GRACE_SECONDS, ModelDoesntFit, ModelUnavailable, backend_model, check_startup,
    didnt_fit_recently, ensure_warm, find_model, list_model_configs, make_room_for, room_in_vain,
    running_instead, spin_up, using, wait_until_warm, _get_model_config
)
from task_intelligence import extract_prompt, is_chat_housekeeping, judge
from learning import count, kind_of, learned_tier
from tiers import ladder, smallest_running, stand_in, tier_above, tier_for
from escalation import answered_wrong, recent, record_escalation, remember, reply_problem, who_asks
import learning
import ratings
import calibration
from sandbox import run_python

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
from auth import _extract_key, require_api_key
app.middleware("http")(require_api_key)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# Paths whose clients expect errors in OpenAI's format
OPENAI_PATHS = ("/v1/chat/", "/v1/models")


def _openai_error(message: str, status_code: int) -> dict:
    """The "error" object OpenAI clients read the reason for a failure from."""
    kind = "server_error" if status_code >= 500 else "invalid_request_error"
    return {"message": message, "type": kind, "param": None, "code": status_code}


@app.exception_handler(ModelUnavailable)
async def model_unavailable(request: Request, exc: ModelUnavailable):
    if request.url.path.startswith(OPENAI_PATHS):
        error = _openai_error(str(exc), 503)
    else:
        error = str(exc)  # what Ollama clients such as Open WebUI show to the user
    return JSONResponse({"detail": str(exc), "error": error}, status_code=503)


@app.exception_handler(HTTPException)
async def http_error(request: Request, exc: HTTPException):
    if not request.url.path.startswith(OPENAI_PATHS):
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


# ── Finding the model a client asked for ──────────────────────────────────────
AUTO_MODEL = "peag-auto"  # lets PEAG pick the model that suits the prompt


def _is_auto(name: str) -> bool:
    return name.removesuffix(":latest") == AUTO_MODEL


def _who(request: Request) -> str:
    """Whose conversation a request continues (see escalation.py)."""
    return who_asks(
        _extract_key(request),
        request.headers.get("x-peag-chat"),
        request.headers.get("x-peag-user"),
    )


def _answer_id(request: Request) -> str | None:
    """The id Open WebUI gives the answer it asks for, to match ratings to it (ratings.py)."""
    if not request.headers.get("x-peag-chat"):
        return None
    return request.headers.get("x-peag-message") or None


@dataclass(frozen=True)
class Escalated:
    """A request moved up because an answer was wrong. It may stop smaller models to make room."""
    fallback: str  # the tier that answers if even that leaves no room


def _escalate(name: str, level: int, tiers: list, who: str, messages: list) -> tuple[str, Escalated | None]:
    """
    The tier above the one that answered before, or name if that is higher, when this
    request says that answer was wrong. Otherwise (name, None).
    """
    wrong = answered_wrong(who, messages)
    if not wrong:
        return name, None
    failed, reason, kind, answer = wrong
    if reason == "asked again" and level <= 1:
        return name, None  # small talk; any model will do
    chosen = next(t for t in tiers if t.name == name)
    up = tier_above(failed, tiers)
    if not up:
        # Still the highest tier, not back down to the router's choice
        top = next((t for t in tiers if t.name == failed), chosen)
        logger.info(f"{AUTO_MODEL}: {reason}, but {failed} is the highest tier")
        if tiers.index(top) <= tiers.index(chosen):
            return name, None
        return top.name, Escalated(fallback=name)
    # Above the tier that answered wrong; higher still if the router or learning says so
    to = chosen if tiers.index(up) < tiers.index(chosen) else up
    failed_model = next(t.model for t in tiers if t.name == failed)
    counted = ratings.counted_wrong(who, answer)  # not again if it was rated down
    record_escalation(messages, failed, to.name, reason, kind, failed_model, counted=counted)
    return to.name, Escalated(fallback=failed)


def _choose_model(
    name: str, messages: list, who: str | None = None,
) -> tuple[tuple[str, str] | None, Escalated | None]:
    """
    The ModelConfig for a requested model and the Ollama model it runs, or None; and
    whether peag-auto moved the request up because an answer was wrong.
    who, for a chat, lets peag-auto move up a tier when an answer was wrong.
    """
    escalated = None
    if _is_auto(name):
        tiers = ladder(list_model_configs())
        if not tiers:
            return None, None
        if is_chat_housekeeping(extract_prompt(messages) or ""):
            # Any model can do these, so don't start a second one just for them
            name = (smallest_running(tiers) or tiers[0]).name
            logger.info(f"{AUTO_MODEL}: chat housekeeping → {name}")
        else:
            level, why = judge(messages)
            chosen = tier_for(level, tiers)
            logger.info(f"{AUTO_MODEL}: level {level} ({why}) → {chosen.name}")
            learned = learned_tier(kind_of(why), chosen, tiers)
            if learned != chosen:
                logger.info(f"{AUTO_MODEL}: learned that {chosen.name} often gets {kind_of(why)!r} wrong → {learned.name}")
            name = learned.name
            if who is not None:
                name, escalated = _escalate(name, level, tiers, who, messages)
            # Finding out again that it doesn't fit would take 10 seconds for every
            # prompt. A request moved up makes room instead (_send).
            if not escalated and get_state(name) == ModelState.COLD and didnt_fit_recently(name):
                other = stand_in(name, tiers)
                if other:
                    logger.info(f"{AUTO_MODEL}: no room for {name} → {other}")
                    name = other
    return find_model(name), escalated


async def _send(requested: str, found: tuple[str, str], send, escalated: Escalated | None = None):
    """
    Return send(*found), the reply of the model that _choose_model found, and the
    (tier, model) that gave it. If there is no room for a model that PEAG picked itself, the one that
    is already running answers instead. Someone who asked for a model by name gets
    the error.

    For a request moved up because an answer was wrong, the smaller tiers that no
    request is using are stopped to make room, and if even that isn't enough, the
    escalation's fallback answers.
    """
    tier = found[0]
    if escalated and get_state(tier) == ModelState.COLD and didnt_fit_recently(tier):
        await make_room_for(tier)  # no need to find out again that it doesn't fit
    try:
        with using(tier):
            return await send(*found), found
    except ModelDoesntFit:
        if not _is_auto(requested):
            raise
        other = None
        if escalated and await make_room_for(tier):
            try:
                with using(tier):
                    return await send(*found), found
            except ModelDoesntFit:
                room_in_vain(tier)
                other = escalated.fallback
        other = other or await asyncio.to_thread(running_instead, tier)
        found_other = await asyncio.to_thread(find_model, other) if other else None
        if not found_other:
            raise
        logger.info(f"{AUTO_MODEL}: no room for {tier} → {other}")
        with using(other):
            return await send(*found_other), found_other


async def _answer(
    requested: str, found: tuple[str, str], send,
    messages: list | None = None, who: str | None = None, check: bool = False,
    escalated: Escalated | None = None, answer_id: str | None = None,
):
    """
    Return the reply of the model that _choose_model found (see _send).

    For peag-auto with who, a chat: notes which tier answered it (and, for answer_id,
    Open WebUI's id for the answer, which tier wrote that), and with check, when the
    whole reply comes at once, has the tier above answer again if the reply is no good.
    """
    auto = _is_auto(requested)
    response, used = await _send(requested, found, send, escalated)

    if not auto or who is None or not messages or response.status_code != 200:
        return response
    if is_chat_housekeeping(extract_prompt(messages) or ""):
        return response
    kind = kind_of(judge(messages)[1])
    if check and isinstance(response, _RelayResponse):
        response, answered = await _answer_again_if_no_good(response, used, send, messages, kind)
        if answered != used:
            await asyncio.to_thread(count, kind, *used, "answered")  # the reply that was no good
        used = answered
    await asyncio.to_thread(remember, who, messages, used[0], kind, answer_id)
    if answer_id:
        await asyncio.to_thread(ratings.remember_reply, who, answer_id, used[0], used[1], kind)
    await asyncio.to_thread(count, kind, *used, "answered")
    return response


async def _answer_again_if_no_good(
    response: "_RelayResponse", used: tuple[str, str], send, messages: list, kind: str,
):
    """
    Read a whole reply, which used, a (tier, model), gave. If it is empty or goes round
    in a loop, the tier above answers instead, if it can. Returns the reply to give
    and the (tier, model) that gave it.
    """
    body = await response.read_all()
    kept = Response(content=body, status_code=response.status_code, media_type=response.media_type)
    problem = reply_problem(body)
    if not problem:
        return kept, used

    try:
        tiers = await asyncio.to_thread(lambda: ladder(list_model_configs()))
    except ModelUnavailable:
        return kept, used  # Kubernetes isn't answering; the reply is better than none
    up = tier_above(used[0], tiers)
    if not up:
        logger.info(f"{AUTO_MODEL}: the reply of {used[0]} is no good ({problem}), and it is the highest tier")
        return kept, used
    found_up = await asyncio.to_thread(find_model, up.name)
    if not found_up:
        return kept, used

    record_escalation(messages, used[0], up.name, problem, kind, used[1])
    try:
        again, answered = await _send(AUTO_MODEL, found_up, send, Escalated(fallback=used[0]))
    except ModelUnavailable as e:
        logger.info(f"{AUTO_MODEL}: {up.name} can't answer instead ({e}); giving the reply of {used[0]}")
        return kept, used
    if answered[0] != up.name or not isinstance(again, _RelayResponse) or again.status_code != 200:
        if isinstance(again, _RelayResponse):
            await again.read_all()  # closes the connection
        return kept, used
    body = await again.read_all()
    return Response(content=body, status_code=200, media_type=again.media_type), answered


# The longest reply, in tokens, to a request Open WebUI makes by itself. Small models
# can ramble on for minutes instead of naming a chat, while other chats wait for them.
# Leaves room for models that think before they answer.
HOUSEKEEPING_REPLY_TOKENS = 1000


def _limit_housekeeping(messages: list, options: dict, key: str) -> dict:
    """The options with options[key], the maximum reply length, lowered if needed."""
    if not is_chat_housekeeping(extract_prompt(messages) or ""):
        return options
    asked = options.get(key)
    if isinstance(asked, int) and 0 < asked <= HOUSEKEEPING_REPLY_TOKENS:
        return options
    return {**options, key: HOUSEKEEPING_REPLY_TOKENS}


def _openai_model_ids() -> list[str]:
    """Every name /v1/chat/completions accepts: peag-auto, the tiers, and what they run."""
    configs = list_model_configs()
    names = [AUTO_MODEL, *(mc["metadata"]["name"] for mc in configs), *map(backend_model, configs)]
    return list(dict.fromkeys(names))  # two tiers can run the same model


def _openai_model(model_id: str) -> dict:
    return {"id": model_id, "object": "model", "created": 0, "owned_by": "peag"}


@app.get("/v1/tiers")
async def tiers_list():
    """The model tiers, from the lowest level to the highest, and whether each is running."""
    configs = await asyncio.to_thread(list_model_configs)
    by_name = {mc["metadata"]["name"]: mc.get("spec", {}) for mc in configs}
    return {"tiers": [
        {"name": t.name, "level": t.level, "model": t.model,
         "hardware": by_name[t.name].get("hardware", "cpu"), "state": get_state(t.name).value}
        for t in ladder(configs)
    ]}


@app.get("/v1/learned")
async def learned(escalations: int = 100):
    """
    What peag-auto learned from escalations: answers and escalations by kind of request
    and tier, whether it now skips that tier for that kind, and the latest escalations.
    """
    kinds = await asyncio.to_thread(learning.summary)
    latest = await asyncio.to_thread(recent, max(0, min(escalations, 1000)))
    return {
        "days": learning.LEARN_DAYS, "skip_after": learning.SKIP_AFTER, "skip_rate": learning.SKIP_RATE,
        "kinds": kinds, "escalations": latest,
    }


@app.delete("/v1/learned")
async def forget_learned():
    """Forget the counts, so that the router's judgment alone decides again. Escalations are kept."""
    try:
        await asyncio.to_thread(learning.forget)
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Couldn't forget: Redis isn't answering ({e})")
    return {"forgotten": True}


# ── Ratings from Open WebUI (ratings.py) ─────────────────────────────────────
class Rating(BaseModel):
    user: str = ""
    chat: str
    message: str      # Open WebUI's id for the answer rated
    rating: int       # -1 down, 1 up, 0 taken away
    prompt: str | None = None   # the request answered, kept if it counts


class RatingsRequest(BaseModel):
    ratings: list[Rating]


@app.post("/v1/ratings")
async def take_ratings(body: RatingsRequest):
    """Ratings of peag-auto's answers in Open WebUI, sent by the sidecar in its pod.
    A rating down counts as an escalation of the tier that wrote the answer."""
    def take():
        outcomes: dict[str, int] = {}
        for r in body.ratings:
            who = who_asks(None, r.chat, r.user)
            outcome = ratings.rate(who, r.message, r.rating, r.prompt)
            outcomes[outcome] = outcomes.get(outcome, 0) + 1
        return outcomes
    return await asyncio.to_thread(take)


# ── Calibration: the level each tier really answers at (calibration.py) ───────
_calibrating: asyncio.Task | None = None


async def _calibration_ask(tier: str, model: str, messages: list, max_tokens: int) -> str:
    await ensure_warm(tier)
    async with model_client(tier) as http:
        reply = await http.post(f"{model_url(tier)}/v1/chat/completions", json={
            "model": model, "messages": messages, "max_tokens": max_tokens,
            "temperature": 0, "seed": 0, "stream": False,
        })
    if reply.status_code != 200:
        raise ModelUnavailable(f"Model '{tier}' answered {reply.status_code}: {reply.text[:300]}")
    return reply.json()["choices"][0]["message"].get("content") or ""


async def _calibration_room(tier: str) -> None:
    """Start the tier; if it doesn't fit, stop the other tiers that nobody is using."""
    try:
        await ensure_warm(tier)
    except ModelDoesntFit:
        if not await make_room_for(tier, only_below=False):
            raise


class CalibrateRequest(BaseModel):
    tiers: list[str] = []   # all of them if empty
    fresh: bool = False     # ask again, even models measured before


def _calibration_status(replies: bool = False) -> dict:
    status = calibration.last_status() or {"state": "never"}
    if status["state"] == "running" and (_calibrating is None or _calibrating.done()):
        status["state"] = "interrupted"  # the gateway restarted; starting again carries on
    if replies and status.get("version"):
        cases = {c.id: c for c in calibration.load_cases()[0]}
        for entry in status.get("tiers", []):
            kept = calibration.results(entry["model"], status["version"])
            entry["failures"] = [
                {"id": case_id, "level": cases[case_id].level, "why": r["why"], "reply": r["reply"]}
                for case_id, r in kept.items() if not r["passed"] and case_id in cases
            ]
    return status


@app.post("/v1/calibrate")
async def start_calibration(body: CalibrateRequest = CalibrateRequest()):
    """Measure the level of each tier (or the ones named) on this machine. Takes a while: see GET."""
    global _calibrating
    if _calibrating and not _calibrating.done():
        raise HTTPException(status_code=409, detail="A calibration is already running. See GET /v1/calibrate.")
    tiers = ladder(await asyncio.to_thread(list_model_configs))
    unknown = set(body.tiers) - {t.name for t in tiers}
    if unknown:
        raise HTTPException(status_code=404, detail=f"There is no tier {', '.join(sorted(unknown))}.")
    chosen = [(t.name, t.model, t.level) for t in tiers if not body.tiers or t.name in body.tiers]
    run = calibration.Calibration(chosen, _calibration_ask, run_python, _calibration_room, fresh=body.fresh)
    run.save()
    _calibrating = asyncio.create_task(run.run())
    logger.info(f"Calibrating {', '.join(t[0] for t in chosen)}")
    return run.status


@app.get("/v1/calibrate")
async def calibration_status(replies: bool = False):
    """The last calibration: its state, and each tier's level and results by level.
    With replies=true, also the cases each tier failed, with its replies."""
    return await asyncio.to_thread(_calibration_status, replies)


@app.delete("/v1/calibrate")
async def stop_calibration():
    """Stop the calibration that is running. What it measured is kept: starting again carries on."""
    if _calibrating and not _calibrating.done():
        _calibrating.cancel()
        await asyncio.wait({_calibrating})
    return await asyncio.to_thread(_calibration_status)


@app.get("/v1/models")
async def openai_models():
    """OpenAI clients call this to list the available models."""
    ids = await asyncio.to_thread(_openai_model_ids)
    return {"object": "list", "data": [_openai_model(i) for i in ids]}


@app.get("/v1/models/{model_id:path}")
async def openai_model(model_id: str):
    ids = await asyncio.to_thread(_openai_model_ids)
    if model_id.removesuffix(":latest") not in [i.removesuffix(":latest") for i in ids]:
        raise HTTPException(status_code=404, detail=f"There is no model '{model_id}'.")
    return _openai_model(model_id)


# ── Main inference endpoint — OpenAI-compatible ───────────────────────────────
@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    body = await request.json()
    requested = body.get("model")

    if not requested or not isinstance(requested, str):
        raise HTTPException(status_code=400, detail="model field is required")

    return await _chat(requested, body, request)


async def _chat(requested: str, body: dict, request: Request):
    messages = body.get("messages") or []
    who = _who(request)
    found, escalated = await asyncio.to_thread(_choose_model, requested, messages, who)
    if not found:
        available = ", ".join(await asyncio.to_thread(_openai_model_ids))
        raise HTTPException(
            status_code=404,
            detail=f"There is no model '{requested}'. Available models: {available}",
        )
    return await _answer(
        requested, found, lambda *model: _chat_with(*model, requested, body, request),
        messages, who, check=not body.get("stream"), escalated=escalated, answer_id=_answer_id(request),
    )


async def _chat_with(model_name: str, actual_model: str, requested: str, body: dict, request: Request):
    logger.info(f"Request for model: {requested} → {model_name} ({actual_model})")
    body = _limit_housekeeping(
        body.get("messages") or [], {**body, "model": actual_model}, "max_tokens"
    )

    state = get_state(model_name)
    start_type = "auto" if _is_auto(requested) else state.value
    REQUEST_COUNTER.labels(model=actual_model, start_type=start_type).inc()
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

    for mc in await asyncio.to_thread(list_model_configs):
        model_id = backend_model(mc)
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

    async def send(config_name: str | None, target: str, content: bytes):
        return await _relay(
            request, config_name, request.method, f"{target}/api/{path}",
            content=content, headers={"Content-Type": "application/json"},
        )

    async def send_to_tier(config_name: str, actual_model: str):
        await ensure_warm(config_name)
        update_last_request(config_name)
        options = _limit_housekeeping(
            parsed.get("messages") or [], parsed.get("options") or {}, "num_predict"
        )
        changes = {"model": actual_model, **({"options": options} if options else {})}
        return await send(config_name, model_url(config_name), json.dumps({**parsed, **changes}).encode())

    try:
        parsed = json.loads(body)
        requested = parsed.get("model")
    except (ValueError, AttributeError):
        requested = None  # no body, or not one that names a model

    if requested:
        messages = parsed.get("messages") or []
        who = _who(request) if path == "chat" else None
        found, escalated = await asyncio.to_thread(_choose_model, requested, messages, who)
        if found:
            return await _answer(
                requested, found, send_to_tier,
                messages, who, check=parsed.get("stream") is False, escalated=escalated,
                answer_id=_answer_id(request),
            )

    # No tier has the model, so it is up to the plain Ollama server
    return await send(None, f"http://ollama.ai.svc.cluster.local:{OLLAMA_PORT}", body)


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

    async def read_all(self) -> bytes:
        """The whole reply, for a reply that isn't streamed. Closes the connection."""
        try:
            return b"".join([chunk async for chunk in self.body_iterator])
        finally:
            await self._connection.aclose()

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


async def _wait_for_disconnect(request: Request) -> None:
    # Not request.is_disconnected(): behind an HTTP middleware it never sees it
    while (await request.receive())["type"] != "http.disconnect":
        pass


async def _proxy_request(model_name: str, body: dict, request: Request):
    """Forward a chat completion request, whose "model" is the Ollama model, to its pod."""
    return await _relay(
        request, model_name, "POST", f"{model_url(model_name)}/v1/chat/completions",
        json=body,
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

    async def stream_response():
        try:
            with using(model_name):  # waiting for it counts as using it
                while not await check_startup(model_name):
                    if time.monotonic() - start > timeout:
                        raise ModelUnavailable(
                            f"Model '{model_name}' did not become ready in time. Try again shortly."
                        )
                    yield f": {model_name} is starting\n\n"
                    await asyncio.sleep(3)

                async with model_client(model_name) as http:
                    async with http.stream("POST", target, json=body) as resp:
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
    from state import redis_client
    await asyncio.to_thread(redis_client.connect, wait=3)  # carries on without it after that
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
    ["model", "start_type"]  # start_type: cold | warm | warming, or auto for peag-auto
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
    body = await request.json()
    if not extract_prompt(body.get("messages") or []):
        raise HTTPException(status_code=400, detail="No user message found")
    return await _chat(AUTO_MODEL, body, request)


@app.get("/")
async def root():
    return {
        "service": "PEAG Gateway",
        "version": "0.1.0",
        "status": "running",
        "endpoints": {
            "health": "/health",
            "models": "/v1/models",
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
