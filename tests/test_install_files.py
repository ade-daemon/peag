"""What install.sh applies to the cluster."""
import json
import pathlib
import re
import sqlite3
import subprocess
import sys

import pytest
import yaml

REPO = pathlib.Path(__file__).parent.parent
OPEN_WEBUI = yaml.safe_load((REPO / "k8s/open-webui/open-webui-deployment.yaml").read_text())
POD = OPEN_WEBUI["spec"]["template"]["spec"]


def test_install_script_has_no_syntax_errors():
    subprocess.run(["bash", "-n", REPO / "install.sh"], check=True)


def test_every_file_the_installer_applies_exists():
    files = re.findall(r"\b(?:apply|fetch) (k8s/[\w./-]+\.yaml)", (REPO / "install.sh").read_text())
    assert len(files) > 10
    assert [f for f in files if not (REPO / f).exists()] == []


def test_the_image_contains_every_gateway_module():
    copied = (REPO / "gateway/Dockerfile").read_text()
    assert [f.name for f in (REPO / "gateway").glob("*.py") if f.name not in copied] == []


def test_open_webui_is_one_version():
    assert len({c["image"] for c in POD["initContainers"] + POD["containers"]}) == 1


# ── Which models an update installs ─────────────────────────────────────────

KUBECTL = """#!/bin/bash
[ -z "$KUBE_ERROR" ] || { echo "$KUBE_ERROR" >&2; exit 1; }
case "$*" in
  "get modelconfigs "*) [ -z "$FAST$SMART" ] || printf "fast=%s\\nsmart=%s\\n" "$FAST" "$SMART";;
  "get modelconfig fast "*) [ -z "$FAST" ] || echo "$FAST|cpu||${FAST_LEVEL-2}";;
  "get modelconfig smart "*) [ -z "$SMART" ] || echo "$SMART|${SMART_NOW:-cpu|}|${SMART_LEVEL-4}";;
  "get runtimeclass nvidia") [ -n "$NVIDIA_RUNTIME" ];;
  "get nodes "*allocatable.nvidia*) echo "${GPUS:-}";;
  "apply -f -") grep -E "modelName|level|hardware|runtimeClassName";;
  *) echo "kubectl $*" >&2;;  # install.sh hides the normal output of some
esac"""


@pytest.fixture
def choose(tmp_path):
    """Answer the installer's questions; returns everything it prints while choosing and applying."""
    kubectl = tmp_path / "kubectl"
    kubectl.write_text(KUBECTL)
    kubectl.chmod(0o755)
    functions, run_installer = (REPO / "install.sh").read_text().split("# ── Run installer")
    # What the installer runs up to and including the questions
    choosing = run_installer.split("check_requirements\n")[1].split("if [")[0]

    def run(*answers, hardware="cpu", **env):
        script = tmp_path / "choose.sh"
        script.write_text(functions + f"""
ANSWERS=({" ".join(f"'{a}'" for a in (*answers, "y"))})
ask() {{ [ "${{PEAG_YES:-}}" = 1 ] || {{ printf -v "$1" '%s' "${{ANSWERS[0]}}"; ANSWERS=("${{ANSWERS[@]:1}}"); echo "$2"; }}; }}
HAS_GPU=false
{choosing}
echo "CHOSEN $FAST_MODEL $SMART_MODEL"
apply_modelconfig fast "$FAST_MODEL" "$FAST_SIZE" cpu
apply_modelconfig smart "$SMART_MODEL" "$SMART_SIZE" {hardware}
""")
        result = subprocess.run(["bash", script], capture_output=True, text=True, env={
            "PATH": f"{tmp_path}:/usr/bin:/bin", "PEAG_USE_EXISTING_CLUSTER": "1", **env,
        })
        return result.stdout + result.stderr
    return run


DEFAULTS = "CHOSEN qwen2.5:1.5b llama3.1:8b"
IN_USE = {"FAST": "my-model:1b", "SMART": "mistral:7b"}


def test_a_new_install_gets_the_defaults(choose):
    for output in (choose("", ""), choose(PEAG_YES="1"),
                   choose("", "", KUBE_ERROR="error: the server doesn't have a resource type \"modelconfigs\"")):
        assert DEFAULTS in output


@pytest.mark.parametrize("options", [{}, {"PEAG_YES": "1"}])
def test_an_update_keeps_the_models_and_their_settings(choose, options):
    output = choose("", "", **IN_USE, **options)
    assert "CHOSEN my-model:1b mistral:7b" in output
    assert "modelconfig/fast unchanged" in output and "modelconfig/smart unchanged" in output
    assert "kubectl delete" not in output


def test_a_new_install_puts_the_tiers_on_the_ladder(choose):
    output = choose("", "")
    assert "level: 2" in output and "level: 4" in output    # qwen2.5:1.5b and llama3.1:8b


@pytest.mark.parametrize("fast, smart, levels", [
    ("6", "", ["1", "4"]),                         # tinyllama
    ("3", "7", ["4", "4"]),                        # llama3.2:3b for both, measured at 4 (tests/levels)
    ("some-model:9b", "other:1b", ["2", "4"]),     # not in the catalogue: the tier's default
])
def test_each_model_gets_its_level(choose, fast, smart, levels):
    assert re.findall(r"^  level: (\d+)$", choose(fast, smart), re.M) == levels


def test_an_update_puts_tiers_from_before_levels_on_the_ladder_without_restarting_them(choose):
    output = choose("", "", **IN_USE, FAST_LEVEL="", SMART_LEVEL="")
    assert "modelconfig/fast is at level 2" in output and "modelconfig/smart is at level 4" in output
    assert "kubectl patch modelconfig smart -n ai --type=merge -p {\"spec\":{\"level\":4}}" in output
    assert "kubectl delete" not in output


def test_an_update_keeps_a_level_that_was_changed(choose):
    output = choose("", "", **IN_USE, SMART_LEVEL="5")
    assert "modelconfig/smart unchanged" in output and "kubectl patch" not in output


def test_an_update_says_what_is_in_use(choose):
    output = choose("", "", **IN_USE)
    assert "press Enter to keep my-model:1b" in output and "press Enter to keep mistral:7b" in output
    assert re.search(r"Mistral 7B .*in use", output)
    assert "★ default" not in output


@pytest.mark.parametrize("answer, model", [
    ("2", "gemma2:2b"), ("phi3:mini", "phi3:mini"), ("99", "my-model:1b"),
])
def test_an_update_can_change_a_model(choose, answer, model):
    output = choose(answer, "", **IN_USE)
    assert f"CHOSEN {model} mistral:7b" in output
    if model != "my-model:1b":
        assert f'modelName: "{model}"' in output
        assert "kubectl delete deployment peag-fast" in output


def test_a_new_gpu_is_used(choose):
    output = choose("", "", hardware="gpu", NVIDIA_RUNTIME="1", **IN_USE)
    assert 'modelName: "mistral:7b"' in output and "hardware: gpu" in output
    assert "runtimeClassName: nvidia" in output
    assert "kubectl delete deployment peag-smart" in output    # its pod runs on the CPU


def test_a_gpu_is_used_without_a_runtime_class_where_there_is_none(choose):
    output = choose("", "", hardware="gpu", **IN_USE)
    assert "hardware: gpu" in output and "runtimeClassName" not in output


def test_an_update_keeps_a_model_on_the_gpu(choose):
    output = choose("", "", hardware="gpu", NVIDIA_RUNTIME="1", SMART_NOW="gpu|nvidia", **IN_USE)
    assert "modelconfig/smart unchanged" in output and "kubectl delete" not in output


def test_a_gpu_that_kubernetes_cant_give_out_any_more_moves_the_model_to_the_cpu(choose):
    output = choose("", "", SMART_NOW="gpu|nvidia", **IN_USE)
    assert "hardware: cpu" in output and "kubectl delete deployment peag-smart" in output


# ── Setting up the GPU on k3s ────────────────────────────────────────────────

@pytest.fixture
def enable_gpu(tmp_path):
    """Run enable_gpu with k3s's containerd configuration; returns its exit code and output."""
    kubectl = tmp_path / "kubectl"
    kubectl.write_text(KUBECTL)
    kubectl.chmod(0o755)
    functions = (REPO / "install.sh").read_text().split("# ── Run installer")[0]
    config = tmp_path / "k3s/agent/etc/containerd/config.toml"
    config.parent.mkdir(parents=True)

    def run(containerd_config, gpus):
        config.write_text(containerd_config)
        script = tmp_path / "gpu.sh"
        script.write_text(functions + "\nsleep() { :; }\nenable_gpu\n")
        result = subprocess.run(["bash", script], capture_output=True, text=True, env={
            "PATH": f"{tmp_path}:/usr/bin:/bin", "PEAG_K3S_DATA_DIR": str(tmp_path / "k3s"), "GPUS": gpus,
        })
        return result.returncode, result.stdout + result.stderr
    return run


# What k3s writes when it finds NVIDIA's runtime: containerd 2 (k3s 1.31 and later), then 1
NVIDIA_RUNTIME = [
    "[plugins.'io.containerd.cri.v1.runtime'.containerd.runtimes.'nvidia']\n  runtime_type = \"io.containerd.runc.v2\"",
    '[plugins."io.containerd.grpc.v1.cri".containerd.runtimes."nvidia"]\n  runtime_type = "io.containerd.runc.v2"',
]


@pytest.mark.parametrize("config", NVIDIA_RUNTIME)
def test_the_gpu_is_set_up_once_k3s_has_nvidias_runtime(enable_gpu, config):
    code, output = enable_gpu(config, gpus="1")
    assert code == 0
    assert "kubectl label nodes --all node-type=gpu --overwrite" in output
    assert "k8s/gpu/nvidia-device-plugin.yaml" in output


def test_without_nvidias_runtime_the_gpu_isnt_set_up(enable_gpu):
    code, output = enable_gpu("[plugins.'io.containerd.cri.v1.runtime'.containerd.runtimes.'runc']", gpus="1")
    assert code == 1 and "k3s has no NVIDIA runtime" in output
    assert "nvidia-device-plugin" not in output


def test_a_gpu_kubernetes_never_sees_is_reported(enable_gpu):
    code, output = enable_gpu(NVIDIA_RUNTIME[0], gpus="")
    assert code == 1 and "still doesn't see the GPU" in output
    assert "kubectl get pods -n kube-system -l name=nvidia-device-plugin-ds" in output   # why it didn't start
    assert "kubectl logs -n kube-system ds/nvidia-device-plugin-daemonset" in output


def test_the_device_plugin_can_see_the_gpu():
    plugin = yaml.safe_load((REPO / "k8s/gpu/nvidia-device-plugin.yaml").read_text())
    pod = plugin["spec"]["template"]["spec"]
    assert pod["runtimeClassName"] == "nvidia"
    assert re.fullmatch(r"nvcr\.io/nvidia/k8s-device-plugin:v\d+\.\d+\.\d+", pod["containers"][0]["image"])


def test_models_arent_replaced_unasked_when_kubernetes_is_down(choose):
    down = {**IN_USE, "KUBE_ERROR": "The connection to the server was refused"}
    assert "may replace yours" in choose("", "", **down)
    output = choose(PEAG_YES="1", **down)
    assert "Kubernetes isn't answering" in output and "CHOSEN" not in output


# ── Open WebUI's one-time settings update ────────────────────────────────────

@pytest.fixture
def update(tmp_path):
    """Run the manifest's update on a volume; returns what is saved after it."""
    step = next(c for c in POD["initContainers"] if c["name"] == "turn-off-unrequested-tools")
    script = step["command"][2].replace("/volume/", f"{tmp_path}/")

    def run(saved=None):
        db = tmp_path / "webui.db"
        if saved is not None:
            with sqlite3.connect(db) as c:
                c.execute("CREATE TABLE IF NOT EXISTS config (key TEXT PRIMARY KEY, value JSON, updated_at INT)")
                c.execute("REPLACE INTO config VALUES ('models.default_params', ?, 1)", (saved,))
        subprocess.run([sys.executable, "-c", script], check=True)
        if saved is not None:
            with sqlite3.connect(db) as c:
                return json.loads(c.execute("SELECT value FROM config").fetchone()[0])
    return run


def test_new_installs_dont_send_tools(update):
    env = {e["name"]: e.get("value") for e in POD["containers"][0]["env"]}
    assert json.loads(env["DEFAULT_MODEL_PARAMS"]) == {"function_calling": "legacy"}
    update()  # there is no database yet


def test_older_installs_are_updated(update):
    assert update("{}") == {"function_calling": "legacy"}


def test_other_settings_are_kept(update):
    assert update('{"temperature": 0.5}') == {"temperature": 0.5, "function_calling": "legacy"}


def test_the_admins_choice_is_kept(update):
    assert update('{"function_calling": "native"}') == {"function_calling": "native"}


def test_it_happens_only_once(update):
    update("{}")
    assert update("{}") == {}  # an admin turned the tools back on


def test_an_unreadable_database_doesnt_stop_open_webui(update, tmp_path):
    (tmp_path / "webui.db").write_text("not a database " * 100)
    update()


CHAT_HEADERS = {"X-PEAG-Chat": "{{CHAT_ID}}", "X-PEAG-User": "{{USER_ID}}"}
MESSAGE_HEADER = {"X-PEAG-Message": "{{MESSAGE_ID}}"}
HEADERS = {**CHAT_HEADERS, **MESSAGE_HEADER}


@pytest.fixture
def add_headers(tmp_path):
    """Run the manifest's update of the saved gateway connection; returns it after."""
    step = next(c for c in POD["initContainers"] if c["name"] == "send-chat-ids")
    script = step["command"][2].replace("/volume/", f"{tmp_path}/")

    def run(saved=None):
        db = tmp_path / "webui.db"
        if saved is not None:
            with sqlite3.connect(db) as c:
                c.execute("CREATE TABLE IF NOT EXISTS config (key TEXT PRIMARY KEY, value JSON, updated_at INT)")
                c.execute("REPLACE INTO config VALUES ('ollama.api_configs', ?, 1)", (json.dumps(saved),))
        subprocess.run([sys.executable, "-c", script], check=True)
        if saved is not None:
            with sqlite3.connect(db) as c:
                return json.loads(c.execute("SELECT value FROM config").fetchone()[0])
    return run


def test_new_installs_send_the_chat_user_and_answer(add_headers):
    env = {e["name"]: e.get("value") for e in POD["containers"][0]["env"]}
    gateway = json.loads(env["OLLAMA_API_CONFIGS"].replace("$(PEAG_WEBUI_KEY)", "k"))["0"]
    assert gateway == {"key": "k", "headers": HEADERS}
    add_headers()  # there is no database yet


def test_older_installs_send_them_too(add_headers):
    assert add_headers({"0": {"key": "k"}}) == {"0": {"key": "k", "headers": HEADERS}}


def test_headers_an_admin_set_are_kept(add_headers):
    saved = {"0": {"key": "k", "headers": {"X-Team": "a", "X-PEAG-Chat": "none"}}}
    assert add_headers(saved)["0"]["headers"] == {**HEADERS, "X-Team": "a", "X-PEAG-Chat": "none"}


def test_the_connection_is_updated_only_once(add_headers):
    add_headers({"0": {"key": "k"}})
    assert add_headers({"0": {"key": "k"}}) == {"0": {"key": "k"}}  # an admin took them out


def test_installs_that_send_the_chat_get_the_answer_id_once(add_headers, tmp_path):
    """Updated before ratings were counted, and an admin took the chat headers out."""
    (tmp_path / ".peag-chat-headers").touch()
    assert add_headers({"0": {"key": "k"}}) == {"0": {"key": "k", "headers": MESSAGE_HEADER}}
    assert add_headers({"0": {"key": "k"}}) == {"0": {"key": "k"}}


def test_a_strange_saved_connection_doesnt_stop_open_webui(add_headers, tmp_path):
    assert add_headers({}) == {}
    (tmp_path / ".peag-chat-headers").unlink()
    (tmp_path / ".peag-message-header").unlink()
    (tmp_path / "webui.db").write_text("not a database " * 100)
    add_headers()


# ── Documents for agents ─────────────────────────────────────────────────────

def test_the_gateway_mounts_the_documents_volume_the_installer_creates():
    gateway = yaml.safe_load((REPO / "k8s/gateway/gateway-deployment.yaml").read_text())["spec"]["template"]["spec"]
    volume = yaml.safe_load((REPO / "k8s/gateway/gateway-docs-pvc.yaml").read_text())
    assert gateway["volumes"] == [{"name": "docs", "persistentVolumeClaim": {"claimName": volume["metadata"]["name"]}}]
    assert gateway["containers"][0]["volumeMounts"] == [{"name": "docs", "mountPath": "/data/docs"}]
    installer = (REPO / "install.sh").read_text()
    assert re.search(r"for pvc in [^;]*\bpeag-docs\b", installer)    # also added to existing installs
    assert "apply k8s/gateway/gateway-docs-pvc.yaml" in installer


# Runs what `peag docs` asks the gateway to run, with /data/docs in a folder here
FAKE_GATEWAY = """#!/bin/bash
[ "$1 $2 $3 $4 $5" = "exec -i -n ai deploy/peag-gateway" ] && [ "$6" = "--" ] || { echo "kubectl $*" >&2; exit 2; }
shift 6
args=()
inside=/data/docs
for a in "$@"; do args+=("${a//"$inside"/$TEST_DOCS}"); done
"${args[@]}"
"""


@pytest.fixture
def peag(tmp_path):
    cli = (REPO / "install.sh").read_text().split("<< 'CLISCRIPT'\n")[1].split("\nCLISCRIPT")[0]
    (tmp_path / "peag").write_text(cli)
    (tmp_path / "kubectl").write_text(FAKE_GATEWAY)
    (tmp_path / "kubectl").chmod(0o755)
    (tmp_path / "docs").mkdir()

    def run(*args):
        result = subprocess.run(["bash", tmp_path / "peag", "docs", *args], capture_output=True, text=True,
                                cwd=tmp_path, env={"PATH": f"{tmp_path}:/usr/bin:/bin", "HOME": str(tmp_path),
                                                   "TEST_DOCS": str(tmp_path / "docs")})
        return result.returncode, result.stdout + result.stderr
    # The gateway has python; this machine's may be called python3
    (tmp_path / "python").symlink_to(sys.executable)
    return run


def test_peag_docs_adds_lists_and_removes(peag, tmp_path):
    (tmp_path / "my handbook.pdf").write_bytes(b"%PDF" + b"x" * 200_000)
    (tmp_path / "Prices.CSV").write_text("tea,1\n")
    assert peag("list") == (0, "No documents yet. Add some with: peag docs add <file>...\n")
    code, output = peag("add", "my handbook.pdf", "Prices.CSV")
    assert (code, output) == (0, "Added my handbook.pdf\nAdded Prices.CSV\n"), output
    assert (tmp_path / "docs/Prices.CSV").read_text() == "tea,1\n"
    assert peag() == (0, "     0.0 KB  Prices.CSV\n     0.2 MB  my handbook.pdf\n")
    assert peag("remove", "Prices.CSV") == (0, "Removed Prices.CSV\n")
    assert sorted(p.name for p in (tmp_path / "docs").iterdir()) == ["my handbook.pdf"]


@pytest.mark.parametrize("name, says", [
    ("photo.jpg", "agents can't read photo.jpg"),
    (".env.txt", "starts with a dot"),
    ("missing.txt", "is not a file"),
])
def test_peag_docs_refuses_what_agents_cant_read(peag, tmp_path, name, says):
    if name != "missing.txt":
        (tmp_path / name).write_text("x")
    code, output = peag("add", name)
    assert code == 1 and says in output and list((tmp_path / "docs").iterdir()) == []


@pytest.mark.parametrize("name", ["missing.txt", "../install.sh", ".hidden"])
def test_peag_docs_removes_only_documents(peag, tmp_path, name):
    (tmp_path / "install.sh").write_text("keep me")
    code, output = peag("remove", name)
    assert code == 1 and "Not removed" in output and (tmp_path / "install.sh").exists()


# ── Tiers from the peag command ──────────────────────────────────────────────

# A cluster for `peag add-tier` and `remove-tier`: tiers are files in $STATE
FAKE_CLUSTER = r"""#!/bin/bash
echo "kubectl $*" >> "$STATE/log"
case "$*" in
  "get modelconfig "*" -n ai") [ -f "$STATE/$3.model" ];;
  "get modelconfig "*"{.spec.modelName}") cat "$STATE/$3.model";;
  "get modelconfig "*"{.spec.volume}") cat "$STATE/$3.volume" 2>/dev/null || true;;
  "get modelconfig "*"{.spec.hardware}") echo cpu;;
  "get modelconfigs "*) for f in "$STATE"/*.model; do [ -e "$f" ] && printf "%s " "$(basename "$f" .model)"; done;;
  "get nodes "*) echo "${NODE_MEMORY:-64Gi}";;
  "apply -f -")
    manifest=$(cat); echo "$manifest" >> "$STATE/applied"
    name=$(echo "$manifest" | awk '/^kind: ModelConfig/{m=1} m && /^  name:/{print $2; exit}')
    [ -z "$name" ] || {
      echo "$manifest" | awk '/modelName:/{gsub(/"/, "", $2); print $2}' > "$STATE/$name.model"
      echo "$manifest" | awk '/^  volume:/{print $2}' > "$STATE/$name.volume"
    };;
  "get job "*"succeeded}") echo 1;;
  "delete modelconfig "*) rm -f "$STATE/$3.model" "$STATE/$3.volume";;
esac
"""


@pytest.fixture
def tiers(tmp_path):
    cli = (REPO / "install.sh").read_text().split("<< 'CLISCRIPT'\n")[1].split("\nCLISCRIPT")[0]
    (tmp_path / "peag").write_text(cli)
    (tmp_path / "kubectl").write_text(FAKE_CLUSTER)
    (tmp_path / "kubectl").chmod(0o755)
    state = tmp_path / "state"
    state.mkdir()
    for name, model in (("fast", "qwen2.5:1.5b"), ("smart", "llama3.1:8b")):
        (state / f"{name}.model").write_text(model)

    def run(*args, **env):
        result = subprocess.run(["bash", tmp_path / "peag", *args], capture_output=True, text=True, env={
            "PATH": f"{tmp_path}:/usr/bin:/bin", "HOME": str(tmp_path), "STATE": str(state), **env})
        return result.returncode, result.stdout + result.stderr
    run.state = state
    return run


def test_peag_add_tier_adds_a_tier_with_its_own_volume_and_downloads_its_model(tiers):
    code, output = tiers("add-tier", "large", "qwen2.5:32b", "6")
    assert code == 0, output
    assert "Added the tier large: qwen2.5:32b at level 6." in output and "qwen2.5:32b downloaded" in output
    applied = tiers.state.joinpath("applied").read_text()
    tier, job = applied.split("kind: Job")
    for line in ['name: ollama-models-large', 'storage: 40Gi', 'modelName: "qwen2.5:32b"', 'level: 6',
                 'volume: ollama-models-large', 'memory: "21Gi"', 'memory: "42Gi"']:
        assert line in tier, line
    assert "claimName: ollama-models-large" in job     # downloaded where the gateway will look
    assert "Warning" not in output


def test_peag_add_tier_warns_when_the_model_wont_fit(tiers):
    code, output = tiers("add-tier", "huge", "llama3.3:70b", "7", NODE_MEMORY="16Gi")
    assert code == 0 and "needs about 44GB of memory, and this machine has 16GB" in output


@pytest.mark.parametrize("args, says", [
    (("large", "qwen2.5:32b"), "Usage: peag add-tier"),
    (("Large", "qwen2.5:32b", "6"), "lowercase letters"),
    (("peag-auto", "qwen2.5:32b", "6"), "is taken"),
    (("large", "qwen2.5:32b", "six"), "whole number"),
    (("large", "qwen2.5:32b", "0"), "whole number"),
    (("fast", "qwen2.5:32b", "6"), "already a tier 'fast'"),
])
def test_peag_add_tier_refuses_what_it_cant_add(tiers, args, says):
    code, output = tiers("add-tier", *args)
    assert code == 1 and says in output
    assert not tiers.state.joinpath("applied").exists()


def test_peag_remove_tier_removes_the_tier_and_its_own_volume(tiers):
    tiers("add-tier", "large", "qwen2.5:32b", "6")
    code, output = tiers("remove-tier", "large")
    assert (code, output) == (0, "Removed the tier large.\n")
    log = tiers.state.joinpath("log").read_text()
    for command in ["delete deployment peag-large", "delete service peag-large", "delete modelconfig large",
                    "delete job peag-download-large", "delete pvc ollama-models-large"]:
        assert f"kubectl {command} -n ai" in log, command
    # A finished download's pod would keep the volume
    assert log.index("delete job peag-download-large") < log.index("delete pvc ollama-models-large")


@pytest.mark.parametrize("name, says", [("fast", "installer's tiers"), ("smart", "installer's tiers"),
                                        ("gone", "There is no tier 'gone'. The tiers: fast smart")])
def test_peag_remove_tier_refuses_the_installers_tiers_and_unknown_ones(tiers, name, says):
    code, output = tiers("remove-tier", name)
    assert code == 1 and says in output
    log = tiers.state / "log"
    assert not log.exists() or "delete" not in log.read_text()


def test_peag_set_model_and_download_work_for_any_tier(tiers):
    tiers("add-tier", "large", "qwen2.5:32b", "6")
    code, output = tiers("download", "large")
    assert code == 0 and "Downloading qwen2.5:32b for the large tier" in output
    code, output = tiers("download", "nope")
    assert code == 1 and "There is no tier 'nope'" in output
