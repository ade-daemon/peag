# PEAG — Private Enterprise AI Gateway

> Self-hosted AI infrastructure that treats local LLMs like serverless functions.

PEAG is a Kubernetes-native orchestrator for private AI. No model runs unless someone needs it. The right model spins up on the right hardware when a request arrives, and scales back to absolute zero when idle. Your data never leaves your building.

---

## The problem

Companies running internal AI tools pay for GPU and CPU compute around the clock — even at 2am when nobody is using it. Most enterprise AI deployments run at under 40% utilisation. The rest is waste.

PEAG fixes that.

---

## How it works

```
Request arrives
      ↓
Task intelligence reads the prompt
Scores complexity · classifies task type
      ↓
Routes to the right model automatically
  quick question → fast model (CPU)
  complex code   → smart model (GPU)
      ↓
Model spins up if cold (loads from local disk)
      ↓
Response delivered
      ↓
Model scales to zero after idle TTL
```

No idle compute. No wasted GPU hours. No paying for a model that's just sitting there.

---

## Install

On an Ubuntu or Debian machine:

```bash
curl -fsSL https://raw.githubusercontent.com/ade-daemon/peag/main/install.sh | sudo bash
```

The installer:
- Installs k3s (lightweight Kubernetes)
- Asks which model to use for the **fast** tier and the **smart** tier
- Deploys the gateway, Open WebUI, Agent Studio, Redis and the code sandbox
- Generates API keys
- Downloads both models, so the first request doesn't wait for them
- Installs the `peag` CLI and prints the URLs to share with your team

| Service | URL |
|---------|-----|
| Open WebUI (chat) | `http://<server-ip>:30000` |
| Agent Studio | `http://<server-ip>:30080` |
| Gateway API | `http://<server-ip>:30800` |

Re-running the installer is safe: it keeps your API keys, data and models, unless you pick other models.
It is also how you update PEAG: the gateway moves to the newest version if there is one.

### Options

Set these as environment variables before `bash` (e.g. `... | sudo PEAG_YES=1 bash`):

| Variable | Effect |
|----------|--------|
| `PEAG_FAST_MODEL`, `PEAG_SMART_MODEL` | Pick the models without being asked (any [Ollama model](https://ollama.com/library)) |
| `PEAG_YES=1` | Don't ask anything; use the defaults |
| `PEAG_K3S_DATA_DIR` | Where k3s stores images and volumes (default `/var/lib/rancher/k3s`) |
| `PEAG_USE_EXISTING_CLUSTER=1` | Skip k3s and install into the current `kubectl` context |
| `PEAG_GATEWAY_IMAGE` | Run a different gateway image, e.g. a pinned `sha-` tag |
| `PEAG_REF` | Install manifests from another branch or tag |

Run from a checkout (`sudo ./install.sh`), the installer uses the local manifests instead of GitHub's.

### Requirements

- Ubuntu 20.04+ or Debian 11+
- 8GB+ RAM (16GB recommended)
- 20GB+ free disk space
- Internet access to install and to download models. After that PEAG runs offline, but k3s needs a
  default network route to start. On an isolated network without a gateway, add a dummy one
  ([k3s docs](https://docs.k3s.io/installation/airgap))
- GPU optional. With an NVIDIA GPU whose driver works (`nvidia-smi` answers), the installer adds
  NVIDIA's container toolkit and [device plugin](https://github.com/NVIDIA/k8s-device-plugin) and runs
  the smart model on the GPU; the fast one stays on the CPU. If the driver is missing, install it
  (`sudo ubuntu-drivers install`), restart, and run the installer again. With
  `PEAG_USE_EXISTING_CLUSTER=1`, set up the GPU in the cluster first (for example with NVIDIA's GPU
  operator). Without a GPU, both models run on the CPU.

---

## Models

PEAG runs its models as a ladder of tiers. Each tier has a **level**, from 1 for the
smallest models (about 0.5B parameters) to 7 for the largest (about 70B). `peag-auto`
works out the level a request needs and sends it to the lowest tier at that level or
above, so small requests get a small, quick model. Each tier starts when a request
needs it and scales to zero when idle.

The installer sets up two tiers:

| Tier | Default | Other choices in the installer |
|------|---------|--------------------------------|
| fast | Qwen2.5 1.5B (level 2) | Gemma2 2B, Llama 3.2 3B, Phi-3 Mini, SmolLM2, TinyLlama |
| smart | Llama 3.1 8B (level 4; Llama 3.2 3B, also level 4, on CPU-only machines under 16GB) | Qwen2.5 7B, Mistral 7B, DeepSeek-R1 7B, Qwen2.5-Coder 7B, Gemma2 9B, Llama 3.1 70B |

Add more, as many as the machine has memory and disk for. Any model from the
[Ollama library](https://ollama.com/library) works:

```bash
peag add-tier tiny qwen2.5:0.5b 1     # greetings, yes/no, reformatting
peag add-tier medium qwen2.5:14b 5    # harder code, puzzles, expert review
peag add-tier large qwen2.5:32b 6     # system design, olympiad maths
peag set-model smart mistral:7b       # switch a tier to another model
peag remove-tier tiny
```

When a tier hasn't the memory to start, the nearest tier that is running answers
instead: the nearest above it, or else the nearest below.

A level given to a model is a guess until it is measured. `peag calibrate` measures it on
this machine: each tier answers a test set that grades itself (97 tasks in
`gateway/calibration/cases.yaml`, 8 to 18 at each level: instructions, facts, code that
is run against tests in the sandbox, SQL, word problems and puzzles with one right
answer), level by level from 1. A tier's level is the highest at which it gets 4 in 5
right, along with every level below. A level stops being asked once it is passed or
failed, and the run stops at the first level failed, so a small model takes minutes on
a CPU and a big one longer. The models answer at temperature 0, one tier at a time: a
tier that hasn't the memory to start gets it by stopping the other tiers no request is
using. Results are kept by model and test-set version, so a run that is stopped carries
on where it was, and only a new or changed model is asked again.

```bash
peag calibrate                  # measure every tier, then offer to set the levels
peag calibrate smart --fresh    # just smart, asking again what was asked before
peag calibrate status           # the last results, by tier and level
peag calibrate failures fast    # the tasks fast got wrong, with its answers
peag calibrate stop
```

The tasks grade only what can be checked: an answer, working code, a format. How well a
model writes isn't measured, so read `peag calibrate failures` before setting a level
that came out higher than expected, and run it when PEAG is quiet.
`peag-auto` judges the level from what a request asks for: small talk and copying text
need the smallest model; facts, explanations, code, proofs, analysis and designs need
more, and more again with more requirements, at scale or at length. A short follow-up
in a chat is judged by what it follows up, so "thanks" goes to the smallest model and
"are you sure?" to the one the question needed. `tests/routing_cases.yaml` describes
what each level is trusted with, and scores how well `peag-auto` chooses.

When it judges too low, the answer moves up the ladder. Press **Regenerate** in Open
WebUI, or say the answer was wrong ("that's wrong", "it doesn't work", "try again"),
and the tier above the one that answered takes over. A reply that isn't streamed and
comes back empty or stuck in a loop is answered again by the tier above before the
client sees it. If the tier above hasn't the memory to start, the smaller tiers that
no request is using are stopped to make room for it; one that is still answering
someone is left alone, and the running tier answers instead. Only a wrong answer stops
models this way: for a first answer, waiting for a bigger model to start isn't worth
it. Open WebUI sends the chat and user ids with each request, so one
person's Regenerate never affects anyone else's chats; other clients are told apart by
their API key. Each escalation is logged, counted in `peag_escalations_total` and kept
in Redis (`peag:escalations`, the newest 1000).

`peag-auto` also learns from escalations. The router names the kind of each request
("a fact", "simple code", "an explanation", ...), and for each kind and tier PEAG counts
the answers given and how many were escalated over the last 14 days. Once a tier has
answered a kind 20 times and a quarter of those answers were escalated, that kind goes
straight to the tier above. Learning only moves requests up, never below what the router
judged. A skip lasts only while the counts behind it are recent, so after two weeks at
most the tier gets that kind again and is judged afresh, and a tier switched to another
model starts afresh at once.

```bash
peag learned          # the counts by kind and tier, what is skipped, the latest escalations
peag learned cases    # escalated prompts, as cases for tests/routing_cases.yaml
peag learned forget   # forget the counts; the router alone decides again
```

`peag learned cases` is how the router itself gets better: check each level it suggests,
add the cases to `tests/routing_cases.yaml`, and change the rules until the tests pass.

A thumbs down in Open WebUI counts too, as an escalation of the tier that wrote the
answer: people often rate a wrong answer down and move on without asking again. Open
WebUI tells the gateway the id of each answer it asks for, so a rating is matched to the
tier that wrote that very answer, even after Regenerate. An answer rated down and
regenerated, or complained about, counts once. A thumbs down changed to a thumbs up is
taken back. A small sidecar in the Open WebUI pod reads the ratings from Open WebUI's
database every 10 seconds and passes them on (Open WebUI only sends its events to
public addresses); only the rating, the ids and the question answered leave Open WebUI.
Ratings are counted in `peag_ratings_total`.

---

## Architecture

```
┌─────────────────────────────────────────────────────┐
│                    Clients                          │
│        Open WebUI · Cursor · Continue.dev           │
│              Any OpenAI-compatible tool             │
└──────────────────────┬──────────────────────────────┘
                       │
┌──────────────────────▼──────────────────────────────┐
│              PEAG Gateway (FastAPI)                 │
│         OpenAI-compatible API · /v1/...             │
│                                                     │
│  Task Intelligence    │    Agent Runtime            │
│  ─────────────────    │    ─────────────            │
│  Complexity scorer    │    AgentConfig CRDs         │
│  Task classifier      │    Tool executor            │
│  Model router         │    Cron scheduler           │
└──────┬───────────────────────────┬──────────────────┘
       │                           │
┌──────▼──────┐           ┌────────▼───────┐
│    Redis    │           │   Kubernetes   │
│ State cache │           │  Dynamic pods  │
│  tool map   │           │  Scale to zero │
└─────────────┘           └────────────────┘
```

### Components

**PEAG Gateway** — FastAPI application that intercepts every request. Exposes an OpenAI-compatible API so any existing tool works without changes.

**Task Intelligence** — reads each prompt, scores complexity (1-10), classifies the task type (retrieval, code, reasoning, creative, summary), and routes to the appropriate model automatically.

**ModelConfig CRD** — custom Kubernetes resource that defines each model: backend (Ollama/vLLM), hardware class (GPU/CPU), idle TTL, cold-start behaviour, and resource limits.

**AgentConfig CRD** — custom Kubernetes resource that defines agents: system prompt, tools, schedule, and output channel.

**Idle Watcher** — background loop that checks every model against its idle TTL and scales pods and services to zero when the threshold is exceeded.

**Agent Scheduler** — background loop that fires scheduled agents based on cron expressions and delivers output to Slack, email, or webhook.

**KEDA ScaledObjects** (optional, not installed by default) — reactive scaling based on request queue depth. Without KEDA, the gateway still starts models on demand and scales them to zero when idle.

**Persistent Volume** — model weights are stored on a PVC so cold starts load from local disk in seconds rather than re-downloading from the internet.

---

## Agents

PEAG includes a full agent framework. Agents can:

- Search the web (no API key required; needs an internet connection)
- Execute Python code in an isolated sandbox pod (no secrets, no network, non-root, 10s limit)
- Read your documents (txt, md, csv, pdf, json, yaml, html) and pages on the internet. Nothing else: not the gateway's own files, and not addresses on your network
- Send Slack messages
- Send emails
- POST to webhooks
- Run on a cron schedule automatically

### Documents for agents

Agents with the `file_reader` or `rag` tool read the documents you add, and are told which there are.
Before the agent's model answers, PEAG searches the documents for the question and gives it the passages
that match, so even a model that never calls a tool answers from them:

```bash
peag docs add handbook.pdf prices.csv   # add or replace
peag docs                               # list them
peag docs remove prices.csv
```

They're kept in the `peag-docs` volume (5Gi), at `/data/docs` in the gateway.

### Create an agent

**Natural language (via Agent Studio):**
> "Search the web every morning and post AI news to #research on Slack"

PEAG generates the AgentConfig automatically.

**Manual (YAML):**

```yaml
apiVersion: peag.io/v1alpha1
kind: AgentConfig
metadata:
  name: researcher
  namespace: ai
spec:
  name: "Research Agent"
  model: smart
  systemPrompt: |
    You are a research assistant. Search the web for current information
    and summarise key findings with sources.
  tools:
    - web_search
    - file_reader
  memory:
    enabled: true
    maxMessages: 20
```

```bash
kubectl apply -f researcher-agent.yaml
```

### Run an agent

```bash
curl -X POST http://your-peag:30800/v1/agents/researcher/run \
  -H "Authorization: Bearer $PEAG_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"message": "What are the latest developments in private AI?"}'
```

---

## Authentication

Every gateway request needs an API key, except `/health`, `/metrics` and the API docs.
Send it as `Authorization: Bearer <key>` or `x-api-key: <key>`.

The installer generates two keys: an admin key and one Open WebUI uses internally.
Get the admin key:

```bash
export PEAG_API_KEY=$(peag key)
```

To add or rotate keys, edit the comma-separated `api-keys` field of the `peag-auth`
secret and restart the gateway (`kubectl rollout restart -n ai deploy/peag-gateway`).
Agent Studio asks for a key on first use and remembers it in the browser.

---

## OpenAI-compatible tools

PEAG works with any tool built for the OpenAI API. Use your PEAG API key wherever a key is asked for.
Tools that only speak Anthropic's API, such as Claude Code, don't work with it: PEAG has no `/v1/messages`.

For the model, use any of these (`GET /v1/models` lists them):

| Model | What answers |
|-------|--------------|
| `peag-auto` | PEAG picks the lowest tier that can answer the request well. If that one hasn't the memory to start, the nearest running tier answers |
| A tier's name, e.g. `fast` or `smart` | That tier, whichever model it runs at the moment |
| A model's own name, e.g. `qwen2.5:1.5b` | The tier that runs that model |

**Cursor:**
- Settings → Models → Override OpenAI Base URL → `http://your-peag:30800/v1`, and set the OpenAI API key to your PEAG key

**Continue.dev:**
```json
{
  "models": [{
    "provider": "openai",
    "model": "peag-auto",
    "apiBase": "http://your-peag:30800/v1",
    "apiKey": "<your PEAG API key>"
  }]
}
```

**Python SDK:**
```python
import os
from openai import OpenAI

client = OpenAI(
    base_url="http://your-peag:30800/v1",
    api_key=os.environ["PEAG_API_KEY"]
)

response = client.chat.completions.create(
    model="peag-auto",
    messages=[{"role": "user", "content": "Hello"}]
)
```

---

## PEAG CLI

```bash
peag status                         # Show running services and model tiers
peag models                         # Show the tiers by level, and the model each uses
peag add-tier large qwen2.5:32b 6   # Add a tier: name, model, level (downloads it)
peag remove-tier large              # Remove a tier and its downloaded model
peag set-model smart mistral:7b     # Switch a tier to another model (downloads it)
peag download fast                  # Re-download a tier's model
peag calibrate                      # Measure each tier's level on this machine, and set it
peag learned                        # What peag-auto learned from answers that were wrong
peag key                            # Print the admin API key
peag urls                           # Print the web addresses
peag start                          # Start PEAG
peag stop                           # Stop PEAG
```

---

## API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Health check |
| GET | `/v1/models` | List available models (OpenAI format) |
| GET | `/v1/tiers` | List the model tiers by level, with each one's model, hardware and state |
| GET | `/v1/learned` | What `peag-auto` learned: answers and escalations by kind and tier, and the latest escalations |
| DELETE | `/v1/learned` | Forget what `peag-auto` learned (the escalations are kept) |
| POST | `/v1/ratings` | Ratings of `peag-auto`'s answers in Open WebUI (sent by its sidecar): a thumbs down counts as an escalation |
| POST | `/v1/calibrate` | Measure the level of the tiers (`{"tiers": [...], "fresh": false}`), in the background |
| GET | `/v1/calibrate` | The calibration running or last run: each tier's level, right and asked by level (`?replies=true`: and the tasks failed, with the answers) |
| DELETE | `/v1/calibrate` | Stop the calibration (what it measured is kept) |
| GET | `/api/tags` | List available models (Ollama format) |
| GET | `/api/version` | Ollama-compatible version info |
| POST | `/v1/chat/completions` | OpenAI-compatible chat |
| POST | `/v1/chat/completions/auto` | Auto-routed chat |
| GET | `/v1/agents` | List all agents |
| POST | `/v1/agents/build` | Create agent from description |
| GET | `/v1/agents/{name}` | Get agent details |
| PUT | `/v1/agents/{name}` | Update an agent's spec |
| POST | `/v1/agents/{name}/run` | Run an agent |
| DELETE | `/v1/agents/{name}` | Delete an agent |
| GET | `/v1/tools` | List available tools |
| POST | `/v1/tools` | Register a custom tool |
| GET | `/v1/tools/{name}` | Get tool details and model assignment |
| DELETE | `/v1/tools/{name}` | Delete a custom tool (built-ins are protected) |
| PUT | `/v1/tools/{name}/assign` | Assign tool to model |
| POST | `/v1/tools/assign-bulk` | Assign multiple tools at once |
| GET | `/models/{name}/state` | Get model state |

---

## Stack

- **Kubernetes** — k3s for on-premises, EKS/AKS for cloud
- **FastAPI** — gateway and agent API
- **Ollama** — model serving backend
- **Redis** — model state cache and tool assignments
- **KEDA** — queue-depth based autoscaling
- **Prometheus + Grafana** — metrics and dashboards
- **Open WebUI** — chat interface

---

## Who this is for

**Law firms** — client communications cannot leave the building.

**Healthcare** — patient data and clinical notes are subject to strict compliance rules.

**Financial services** — trading strategies and client portfolios deserve privacy.

**Government** — classified information cannot be processed on third-party servers.

**Any company** — if your team uses AI daily, PEAG costs less than per-seat subscriptions within months.

---

## Roadmap: PEAG Connect

> Planned, not built yet. Work starts once core PEAG is solid.

PEAG Connect will be a separate product in the PEAG family. It will connect the systems a company already runs (SOAP services, databases, core banking) to PEAG's private models and agents as [MCP](https://modelcontextprotocol.io) tools, without replacing or rewriting those systems.

- **Connectors as Kubernetes resources** — a `ConnectorConfig` alongside `ModelConfig` and `AgentConfig`
- **Task-shaped tools** — a small, curated set per system, not every operation it exposes
- **Guardrails outside the model** — read-only by default, approval for writes, per-user permissions, rate limits, and an audit log
- **Built-in MCP server** — for use from MCP clients such as Claude Code and Cursor

With PEAG's own models, data stays on your premises. An external MCP client may send tool results to its own cloud provider, so that access will need to be a deliberate choice.

---

## Development

```bash
tests/run.sh   # needs only Docker
```

Builds the gateway image and tests it against a simulated cluster and simulated models. GitHub does the same for every branch and pull request, and publishes the image from main if it passes. The installer reads `install.sh` and `k8s/` straight from main, so test changes on a branch first.

---

## License

MIT — free to use, modify, and distribute.

---

## Links

- Website: [peag.io](https://peag.io)
- GitHub: [github.com/ade-daemon/peag](https://github.com/ade-daemon/peag)
