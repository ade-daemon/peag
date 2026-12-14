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
  "get modelconfig fast "*) [ -z "$FAST" ] || echo "$FAST cpu";;
  "get modelconfig smart "*) [ -z "$SMART" ] || echo "$SMART cpu";;
  "apply -f -") grep modelName;;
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
    assert 'modelName: "mistral:7b"' in choose("", "", hardware="gpu", **IN_USE)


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
