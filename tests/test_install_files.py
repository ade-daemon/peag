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
