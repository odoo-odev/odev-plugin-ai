"""How odev finds and starts opencode, which it calls ``opencode-cli``."""

import os
from pathlib import Path

import pytest

from odev.plugins.odev_plugin_ai.common.handlers import OpenCodeHandler
from odev.plugins.odev_plugin_ai.common.handlers.base import find_agent


@pytest.fixture
def opencode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The opencode program where its own installer puts it, off PATH as for a launcher started from the desktop."""
    binary = tmp_path / ".opencode" / "bin" / "opencode"
    binary.parent.mkdir(parents=True)
    binary.write_text("#!/bin/sh\n")
    binary.chmod(0o755)
    monkeypatch.setenv("PATH", os.defpath)
    return binary


def command(home: Path, prompt="fix it", resume=None, **flags) -> list[str]:
    handler = OpenCodeHandler("opencode-cli", home, None)
    model = flags.get("model")
    return handler.get_command(
        prompt, resume, ["/extra"], model, headless=flags.get("headless", False), yolo=flags.get("yolo", False)
    )


def test_found_by_its_command_name_or_default_install(tmp_path, opencode):
    assert find_agent("opencode-cli", tmp_path) == str(opencode)
    opencode.unlink()
    assert find_agent("opencode-cli", tmp_path) is None


def test_interactive_session_opens_its_interface(tmp_path, opencode):
    assert command(tmp_path) == [str(opencode), "--prompt", "fix it"]


def test_headless_run_answers_once(tmp_path, opencode):
    assert command(tmp_path, headless=True) == [str(opencode), "run", "fix it"]


def test_yolo_auto_approves(tmp_path, opencode):
    assert "--auto" in command(tmp_path, yolo=True)
    assert "--auto" not in command(tmp_path)


@pytest.mark.parametrize(
    ("resume", "expected"),
    [("latest", ["--continue"]), ("ses_123", ["--session", "ses_123"])],
)
def test_resume(tmp_path, opencode, resume, expected):
    assert command(tmp_path, prompt=None, resume=resume) == [str(opencode), *expected]


def test_model_only_when_named(tmp_path, opencode):
    assert command(tmp_path, model="anthropic/claude-sonnet-5-5")[-2:] == ["-m", "anthropic/claude-sonnet-5-5"]
    assert "-m" not in command(tmp_path, model="auto")


def test_not_installed(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", os.defpath)
    assert command(tmp_path) == []
