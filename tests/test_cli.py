"""Every way of invoking the tool from a shell produces the same JSON on stdout."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import ENV_PREFIXES, make_image

ROOT = Path(__file__).resolve().parent.parent
# Run from tests/, so nothing left in the repo root can shadow the package.
WORKDIR = ROOT / "tests"

# The `alt-text` command installed next to this interpreter, e.g. by `pip install -e .`.
CONSOLE_SCRIPT = shutil.which("alt-text", path=str(Path(sys.executable).parent))

ENTRY_POINTS = {
    "console_script": [CONSOLE_SCRIPT or "alt-text"],
    "module": [sys.executable, "-m", "alt_text_generator"],
}
needs_console_script = pytest.mark.skipif(CONSOLE_SCRIPT is None, reason="package not installed")


def entry_points():
    """``ENTRY_POINTS`` names as pytest params, skipping the console script if it isn't installed."""
    return [pytest.param(name, marks=needs_console_script) if name == "console_script" else name
            for name in ENTRY_POINTS]


def clean_env():
    """Copy of the environment without ``ENV_PREFIXES`` variables, with ./src importable."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(ENV_PREFIXES)}
    env["PYTHONPATH"] = str(ROOT / "src")
    return env


def invoke(cmd, *args, stdin=None, cwd=None):
    """Run a command in a subprocess with ``clean_env``.

    Args:
        cmd: The base command (an ``ENTRY_POINTS`` value).
        *args: Extra arguments.
        stdin: Text to pipe to stdin, if any.
        cwd: Working directory; defaults to ``WORKDIR``.

    Returns:
        The ``subprocess.CompletedProcess`` with text stdout/stderr.
    """
    proc = subprocess.run(
        [*cmd, *args], input=stdin, capture_output=True, text=True,
        env=clean_env(), cwd=cwd or WORKDIR, timeout=60,
    )
    return proc


@pytest.mark.parametrize("entry", entry_points())
def test_argv_url(server, entry):
    """A URL argument prints the JSON result with no trailing newline."""
    server.ollama_replies = [{"response": "A red rectangle.", "done_reason": "stop"}]
    proc = invoke(ENTRY_POINTS[entry], server.url("/photo.jpg"), "--host", server.base)
    assert proc.returncode == 0
    assert not proc.stdout.endswith("\n")             # unchanged: no trailing newline
    out = json.loads(proc.stdout)
    assert out["success"] is True
    assert out["alt_text"] == "A red rectangle."


@pytest.mark.parametrize("entry", entry_points())
def test_stdin_payload(server, entry):
    """A JSON payload piped to stdin is read and applied."""
    payload = json.dumps({"url": server.url("/photo.jpg"), "dry_run": True})
    proc = invoke(ENTRY_POINTS[entry], stdin=payload)
    out = json.loads(proc.stdout)
    assert out["success"] is True
    assert out["effective_options"]["dry_run"] is True


def test_failure_exits_one_with_json(server):
    """Failures exit 1, still printing the JSON result and a log line on stderr."""
    proc = invoke(ENTRY_POINTS["module"], server.url("/missing.jpg"))
    assert proc.returncode == 1
    assert json.loads(proc.stdout)["error_code"] == "download_failed"
    assert "[alt-text] download_failed" in proc.stderr


def test_exit_zero_flag_and_env(server):
    """``--exit-zero`` or ``ALT_EXIT_ZERO=1`` keep the old always-0 behaviour."""
    assert invoke(ENTRY_POINTS["module"], server.url("/missing.jpg"), "--exit-zero").returncode == 0
    env = clean_env() | {"ALT_EXIT_ZERO": "1"}
    proc = subprocess.run([*ENTRY_POINTS["module"], server.url("/missing.jpg")],
                          capture_output=True, text=True, env=env, cwd=WORKDIR, timeout=60)
    assert proc.returncode == 0


def test_bad_environment_still_prints_json():
    """A malformed setting is reported as JSON, not a traceback."""
    env = clean_env() | {"ALT_NUM_CTX": "lots"}
    proc = subprocess.run([*ENTRY_POINTS["module"], "https://x.test/a.jpg"],
                          capture_output=True, text=True, env=env, cwd=WORKDIR, timeout=60)
    assert json.loads(proc.stdout)["error_code"] == "invalid_config"
    assert "Traceback" not in proc.stderr


def test_help_names_environment_variables():
    """``--help`` documents the environment variable behind each option."""
    out = invoke(ENTRY_POINTS["module"], "--help").stdout
    for name in ("OLLAMA_HOST", "ALT_MAX_MB", "ALT_BLOCK_PRIVATE_URLS", "ALT_EXIT_ZERO",
                 "ALT_PROVIDER", "ALT_API_KEY", "OPENAI_API_KEY", "ALT_TARGET",
                 "ALT_MAX_CHARS_WEB", "ALT_MAX_CHARS_SOCIAL"):
        assert name in out


def test_version_flag():
    """``--version`` prints the package version."""
    from alt_text_generator import __version__
    proc = invoke(ENTRY_POINTS["module"], "--version")
    assert __version__ in proc.stdout


@pytest.mark.parametrize("entry", entry_points())
def test_stdin_image_bytes(entry):
    """``alt-text < photo.jpg`` reads the image straight from stdin."""
    proc = subprocess.run(
        [*ENTRY_POINTS[entry], "--dry-run"], input=make_image("JPEG"),
        capture_output=True, env=clean_env(), cwd=WORKDIR, timeout=60,
    )
    out = json.loads(proc.stdout)
    assert (out["success"], out["source_type"], out["source_url"]) == (True, "bytes", None)
    assert out["image"]["declared_ext"] is None


def test_stdin_non_image_bytes():
    """Binary stdin that isn't an image is ``not_an_image``, not a garbled path."""
    proc = subprocess.run(
        [*ENTRY_POINTS["module"], "--dry-run"], input=b"\x00\x01\x02binary junk",
        capture_output=True, env=clean_env(), cwd=WORKDIR, timeout=60,
    )
    assert json.loads(proc.stdout)["error_code"] == "not_an_image"


@needs_console_script
def test_console_script_from_another_directory(tmp_path):
    """The installed command works from any directory (as Node-RED runs it), with no PYTHONPATH.

    A relative file path is resolved against that working directory.
    """
    path = tmp_path / "a.png"
    path.write_bytes(make_image("PNG"))
    env = clean_env()
    env.pop("PYTHONPATH")                              # the installed package must be found by itself
    proc = subprocess.run([*ENTRY_POINTS["console_script"], "a.png", "--dry-run", "--exit-zero"],
                          capture_output=True, text=True, env=env, cwd=tmp_path, timeout=60)
    out = json.loads(proc.stdout)
    assert (out["success"], out["source_type"], out["source_url"]) == (True, "file", str(path))


def test_stdout_is_ascii_even_with_unicode_allowed(server):
    """With ``--allow-unicode`` the printed JSON escapes non-ASCII, so stdout stays ASCII."""
    server.ollama_replies = [{"response": "A caf\u00e9 \u2014 at night.", "done_reason": "stop"}]
    proc = invoke(ENTRY_POINTS["module"], server.url("/photo.jpg"), "--host", server.base,
                  "--allow-unicode")
    assert proc.stdout.isascii()
    assert json.loads(proc.stdout)["alt_text"] == "A caf\u00e9 \u2014 at night."
