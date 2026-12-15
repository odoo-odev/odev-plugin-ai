"""-y runs the agents in their checked auto-approval mode; -H, with nobody to answer, skips every check."""

from pathlib import Path

import pytest

from odev.plugins.odev_plugin_ai.common.handlers.agy import AgyHandler
from odev.plugins.odev_plugin_ai.common.handlers.copilot import CopilotHandler


@pytest.fixture(autouse=True)
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("HOME", str(tmp_path))
    return tmp_path


def command(handler_class, cli: str, home: Path, *, yolo: bool = False, headless: bool = False) -> list[str]:
    handler = handler_class(cli, home, None)
    return handler.get_command(None, None, [], None, headless=headless, yolo=yolo or headless)


def test_agy_yolo_is_auto_mode(home: Path) -> None:
    cmd = command(AgyHandler, "agy", home, yolo=True)
    assert cmd[cmd.index("--mode") + 1] == "auto"
    assert "--dangerously-skip-permissions" not in cmd


def test_agy_headless_skips_permissions(home: Path) -> None:
    cmd = command(AgyHandler, "agy", home, headless=True)
    assert "--dangerously-skip-permissions" in cmd
    assert "--mode" not in cmd


def test_copilot_yolo_is_judged(home: Path) -> None:
    cmd = command(CopilotHandler, "copilot", home, yolo=True)
    assert "--yolo" in cmd
    assert "--assisted-approval" in cmd


def test_copilot_headless_is_plain_yolo(home: Path) -> None:
    cmd = command(CopilotHandler, "copilot", home, headless=True)
    assert "--yolo" in cmd
    assert "--assisted-approval" not in cmd
