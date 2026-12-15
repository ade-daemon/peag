"""
agent_builder.py
────────────────
Turns a plain-English description into a live AgentConfig CRD.

Flow:
  1. User types: "Search the web every morning and post a summary to Slack"
  2. We send that to the local LLM and ask it to return a JSON AgentConfig spec
  3. We validate the spec against known fields / allowed values
  4. We apply it to Kubernetes as an AgentConfig CRD
  5. We return the created agent's metadata to the caller

The LLM used is whichever model the "smart" ModelConfig points at — it needs
to follow instructions reliably.  If smart isn't warm yet PEAG spins it up
the normal way.
"""

import json
import logging
import re
from datetime import datetime, timezone
from kubernetes import client, config as kube_config
from kubernetes.client.rest import ApiException

from model_client import model_client
from scheduler import ensure_warm_or_running, _get_model_config

logger = logging.getLogger(__name__)

NAMESPACE = "ai"
OLLAMA_PORT = 11434

# ── Allowed values from the CRD ───────────────────────────────────────────────

ALLOWED_TOOLS = {
    "web_search", "file_reader", "code_runner",
    "rag", "slack", "email", "google_docs", "notion",
}
ALLOWED_MODELS = {"auto", "fast", "smart"}

# ── System prompt sent to the LLM ─────────────────────────────────────────────

BUILDER_SYSTEM_PROMPT = """You are an AI agent configuration assistant for the PEAG platform.
Your job is to read a user's description of what they want an agent to do, and return a
JSON object that represents the agent's configuration.

Return ONLY valid JSON — no markdown, no backticks, no explanation. Just the JSON object.

The JSON must follow this exact structure:
{
  "name": "short human-readable name for the agent",
  "slug": "lowercase-hyphenated-identifier (used as the Kubernetes resource name, max 40 chars, no spaces)",
  "model": "auto | fast | smart",
  "systemPrompt": "detailed system prompt for the agent",
  "tools": [],
  "schedule": "cron expression if the user wants scheduled runs, otherwise omit",
  "scheduledPrompt": "the prompt to run on schedule, if schedule is set",
  "outputChannel": {
    "type": "slack | email | webhook | none",
    "target": "channel name, email address, or webhook URL"
  },
  "memory": {
    "enabled": true,
    "maxMessages": 20
  }
}

Rules:
- tools lists only the tools the task can't be done without. Most agents need none: leave it empty
  unless the user's description calls for one. The tools:
  - web_search: current information from the internet (news, prices, recent events)
  - code_runner: running Python code
  - file_reader: reading a file the user names
  - rag: answering from documents or web pages the user names
  - slack, email: sending messages, only if the user asks for Slack or email
  - google_docs, notion: only if the user names Google Docs or Notion
- model must be one of: auto, fast, smart
  - Use "fast" for simple retrieval or summary tasks
  - Use "smart" for reasoning, code, or multi-step tasks
  - Use "auto" when unclear
- If the user mentions Slack, include "slack" in tools AND set outputChannel.type to "slack"
- If the user mentions email, include "email" in tools AND set outputChannel.type to "email"
- If the user does not ask for output to Slack, email or a webhook, omit outputChannel
- Never invent a channel name, email address or URL. If the user gives none, leave target empty
- If the user mentions "every morning" or similar, set schedule to "0 8 * * 1-5" (weekdays 8am)
- If the user mentions "every day", set schedule to "0 8 * * *"
- If the user mentions "every hour", set schedule to "0 * * * *"
- Make systemPrompt detailed and specific to what the user described
- slug must be a valid Kubernetes name: lowercase letters, numbers, hyphens only, max 40 chars
- Do not include fields that are not needed (e.g. omit schedule if no recurring task is mentioned)
"""


BUILDER_REPLY_TOKENS = 1000


# ── LLM call ──────────────────────────────────────────────────────────────────

async def _call_llm(description: str) -> str:
    """
    Call the smart model to parse the description into a JSON AgentConfig spec.
    Ensures the model is warm before calling.
    """
    # Raises ModelUnavailable, a RuntimeError, if neither model can answer
    config_name = await ensure_warm_or_running("fast")

    mc_spec = _get_model_config(config_name)
    actual_model = mc_spec.get("modelName", config_name) if mc_spec else config_name
    model_url = f"http://peag-{config_name}.ai.svc.cluster.local:{OLLAMA_PORT}"

    payload = {
        "model": actual_model,
        "messages": [
            {"role": "system", "content": BUILDER_SYSTEM_PROMPT},
            {"role": "user", "content": description},
        ],
        "stream": False,
        "temperature": 0.1,  # low temperature for deterministic structured output
        # The answer takes about 100. Small models can get stuck repeating themselves
        # and write for half an hour; cut short, the reply goes to the fallback below.
        "max_tokens": BUILDER_REPLY_TOKENS,
    }

    async with model_client(config_name) as http:
        resp = await http.post(f"{model_url}/v1/chat/completions", json=payload)
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"]


# ── JSON extraction ───────────────────────────────────────────────────────────

def _extract_json(raw: str) -> dict:
    """
    Pull JSON out of the LLM response.
    Models sometimes wrap JSON in markdown fences even when told not to.
    """
    # Strip markdown fences if present
    raw = raw.strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)
    raw = raw.strip()

    # Try direct parse first
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass

    # Try finding a JSON object anywhere in the response
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if match:
        return json.loads(match.group())

    raise ValueError(f"Could not extract JSON from LLM response: {raw[:300]}")


# ── Spec validation ───────────────────────────────────────────────────────────

# How a description has to mention a way of sending things out before an agent gets it
OUTPUT_MENTIONS = {
    "slack": r"\bslack\b",
    "email": r"\be-?mail|\bmail\b|@\w",
    "webhook": r"\bweb-?hook|https?://",
}


# Tools that need something only the user can name: a file, a document, an account
TOOL_MENTIONS = {
    "slack": OUTPUT_MENTIONS["slack"],
    "email": OUTPUT_MENTIONS["email"],
    "google_docs": r"\bgoogle\s*(docs?|documents?)\b|\bgdocs?\b",
    "notion": r"\bnotion\b",
    "file_reader": r"\b(files?|pdfs?|csvs?|spreadsheets?)\b|\.(txt|md|pdf|csv|json|ya?ml)\b",
    "rag": r"\b(documents?|docs|pdfs?|manuals?|pages?|articles?|sources?|knowledge base)\b|https?://",
}

# When the model's answer can't be used, the tools come from these words
FALLBACK_MENTIONS = {
    "web_search": r"\b(search|web|news|internet|online|latest|current)\b",
    "file_reader": TOOL_MENTIONS["file_reader"],
    "code_runner": r"\b(code|python|script|program)\b",
    "slack": TOOL_MENTIONS["slack"],
    "email": TOOL_MENTIONS["email"],
}


def _mentions(pattern: str, description: str) -> bool:
    return re.search(pattern, description, re.IGNORECASE) is not None


def _asked_for(output: str, description: str) -> bool:
    return _mentions(OUTPUT_MENTIONS[output], description)


def _output_channel(channel, description: str) -> dict:
    """
    Where a scheduled agent sends its results. Models make up addresses, so only
    keep a channel the user asked for and a target that the user wrote.
    """
    nothing = {"type": "none", "target": ""}
    if not isinstance(channel, dict):
        return nothing
    kind = channel.get("type")
    if kind not in OUTPUT_MENTIONS or not _asked_for(kind, description):
        return nothing

    target = str(channel.get("target") or "").strip()
    # The whole address, not part of a longer one: "bob@example.com" must not match
    # "jim.bob@example.com" or "bob@example.com.ng"
    written = re.search(
        rf"(?<![\w.+-]){re.escape(target.lstrip('#'))}(?![\w-]|[./?&=@]\w)",
        description, re.IGNORECASE,
    )
    if not target.lstrip("#") or not written:
        target = ""
    return {"type": kind, "target": target}


def _validate_and_sanitize(spec: dict, description: str) -> tuple[str, dict]:
    """
    Validate LLM output against CRD constraints and the user's description.
    Returns (slug, sanitized_spec).
    Raises ValueError if required fields are missing or invalid.
    """
    # Required fields
    if not spec.get("name"):
        raise ValueError("Agent spec missing 'name'")
    if not spec.get("slug"):
        raise ValueError("Agent spec missing 'slug'")
    if not spec.get("systemPrompt"):
        raise ValueError("Agent spec missing 'systemPrompt'")

    # Sanitize slug: lowercase, hyphens only, max 40 chars
    slug = re.sub(r"[^a-z0-9-]", "-", spec["slug"].lower())
    slug = re.sub(r"-+", "-", slug).strip("-")[:40]

    # Validate model
    model = spec.get("model", "auto")
    if model not in ALLOWED_MODELS:
        model = "auto"

    # Validate tools — drop unknown ones silently
    raw_tools = spec.get("tools", [])
    tools = [t for t in raw_tools if t in ALLOWED_TOOLS]
    # Tools that send messages or read the user's things: only if the user mentioned them
    tools = [t for t in dict.fromkeys(tools) if t not in TOOL_MENTIONS or _mentions(TOOL_MENTIONS[t], description)]

    # Build clean spec
    clean = {
        "name": spec["name"][:80],
        "model": model,
        "systemPrompt": spec["systemPrompt"],
        "tools": tools,
        "outputChannel": _output_channel(spec.get("outputChannel"), description),
        "memory": spec.get("memory", {"enabled": True, "maxMessages": 20}),
    }

    # Optional fields — only include if present and non-empty
    if spec.get("schedule"):
        clean["schedule"] = spec["schedule"]
    if spec.get("scheduledPrompt"):
        clean["scheduledPrompt"] = spec["scheduledPrompt"]
    if spec.get("ragSources"):
        clean["ragSources"] = spec["ragSources"]

    return slug, clean


# ── Kubernetes apply ──────────────────────────────────────────────────────────

def _apply_agent_config(slug: str, spec: dict) -> dict:
    """
    Create or update an AgentConfig CRD in Kubernetes.
    Returns the full CRD object that was created/patched.
    """
    try:
        kube_config.load_incluster_config()
    except Exception:
        kube_config.load_kube_config()

    custom = client.CustomObjectsApi()

    body = {
        "apiVersion": "peag.io/v1alpha1",
        "kind": "AgentConfig",
        "metadata": {
            "name": slug,
            "namespace": NAMESPACE,
            "labels": {
                "app": "peag",
                "managed-by": "agent-builder",
                "created-at": datetime.now(timezone.utc).strftime("%Y%m%d"),
            },
            "annotations": {
                "peag.io/created-by": "agent-builder",
                "peag.io/created-at": datetime.now(timezone.utc).isoformat(),
            },
        },
        "spec": spec,
    }

    try:
        # Try create first
        result = custom.create_namespaced_custom_object(
            group="peag.io",
            version="v1alpha1",
            namespace=NAMESPACE,
            plural="agentconfigs",
            body=body,
        )
        logger.info(f"AgentConfig '{slug}' created")
        return result
    except ApiException as e:
        if e.status == 409:
            # Already exists — patch it
            result = custom.patch_namespaced_custom_object(
                group="peag.io",
                version="v1alpha1",
                namespace=NAMESPACE,
                plural="agentconfigs",
                name=slug,
                body=body,
            )
            logger.info(f"AgentConfig '{slug}' updated (already existed)")
            return result
        raise


# ── Public entry point ────────────────────────────────────────────────────────

async def build_agent_from_description(description: str) -> dict:
    """
    Full pipeline: description → LLM → validated spec → Kubernetes CRD.

    Returns a summary dict with the created agent's details.
    Raises RuntimeError or ValueError on failure.
    """
    if not description or len(description.strip()) < 10:
        raise ValueError("Description is too short. Please describe what you want the agent to do.")

    logger.info(f"Building agent from description: {description[:100]}...")

    # Step 1: Ask the LLM to parse the description
    raw_llm_output = await _call_llm(description)
    logger.debug(f"LLM output: {raw_llm_output[:500]}")

    # Step 2: Extract and validate JSON
    try:
        spec_dict = _extract_json(raw_llm_output)
        slug, clean_spec = _validate_and_sanitize(spec_dict, description)
    except Exception:
        import re
        slug = re.sub(r'[^a-z0-9-]', '-', description[:30].lower()).strip('-')
        slug = re.sub(r'-+', '-', slug)
        tools = [t for t, pattern in FALLBACK_MENTIONS.items() if _mentions(pattern, description)]
        clean_spec = {
            "name": description[:50],
            "model": "fast",
            "systemPrompt": f"You are a helpful AI assistant. Your task: {description}. Be concise and accurate.",
            "tools": tools,
            "outputChannel": {"type": "none", "target": ""},
            "memory": {"enabled": True, "maxMessages": 20},
        }
        logger.warning(f"Using fallback config for: {description[:50]}")

    # Step 3: Apply to Kubernetes
    crd_result = _apply_agent_config(slug, clean_spec)

    logger.info(f"Agent '{slug}' is live")

    return {
        "id": slug,
        "name": clean_spec["name"],
        "model": clean_spec["model"],
        "tools": clean_spec["tools"],
        "schedule": clean_spec.get("schedule"),
        "outputChannel": clean_spec.get("outputChannel"),
        "systemPrompt": clean_spec["systemPrompt"],
        "created": crd_result.get("metadata", {}).get("creationTimestamp"),
        "status": "created",
    }
