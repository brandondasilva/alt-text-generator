"""Every way of invoking the tool from a shell produces the same JSON on stdout."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

ENTRY_POINTS = {
    "root_script": [sys.executable, str(ROOT / "alt_text_generator.py")],
    "module": [sys.executable, "-m", "alt_text_generator"],
}


def clean_env():
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("ALT_", "OLLAMA_"))}
    env["PYTHONPATH"] = str(ROOT / "src")
    return env


def invoke(cmd, *args, stdin=None, cwd=None):
    proc = subprocess.run(
        [*cmd, *args], input=stdin, capture_output=True, text=True,
        env=clean_env(), cwd=cwd or ROOT, timeout=60,
    )
    return proc


@pytest.mark.parametrize("entry", ENTRY_POINTS)
def test_argv_url(server, entry):
    server.ollama_replies = [{"response": "A red rectangle.", "done_reason": "stop"}]
    proc = invoke(ENTRY_POINTS[entry], server.url("/photo.jpg"), "--host", server.base)
    assert proc.returncode == 0
    assert not proc.stdout.endswith("\n")             # unchanged: no trailing newline
    out = json.loads(proc.stdout)
    assert out["success"] is True
    assert out["alt_text"] == "A red rectangle."


@pytest.mark.parametrize("entry", ENTRY_POINTS)
def test_stdin_payload(server, entry):
    payload = json.dumps({"url": server.url("/photo.jpg"), "dry_run": True})
    proc = invoke(ENTRY_POINTS[entry], stdin=payload)
    out = json.loads(proc.stdout)
    assert out["success"] is True
    assert out["effective_options"]["dry_run"] is True


def test_failure_still_exits_zero(server):
    proc = invoke(ENTRY_POINTS["module"], server.url("/missing.jpg"))
    assert proc.returncode == 0
    assert json.loads(proc.stdout)["error_code"] == "download_failed"
    assert "[alt-text] download_failed" in proc.stderr


def test_root_script_runs_from_another_directory(server, tmp_path):
    """Node-RED runs the script by absolute path from its own working directory."""
    env = clean_env()
    env.pop("PYTHONPATH")                              # must find ./src by itself
    proc = subprocess.run(
        [sys.executable, str(ROOT / "alt_text_generator.py"), "--dry-run",
         server.url("/photo.jpg")],
        capture_output=True, text=True, env=env, cwd=tmp_path, timeout=60,
    )
    assert json.loads(proc.stdout)["success"] is True


def test_version_flag():
    from alt_text_generator import __version__
    proc = invoke(ENTRY_POINTS["module"], "--version")
    assert __version__ in proc.stdout
