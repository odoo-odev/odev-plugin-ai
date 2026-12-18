"""--structured for the other agents: the app in front talks to them, in their own JSON lines."""

from pathlib import Path

import pytest

from odev.plugins.odev_plugin_ai.common.handlers import agy, copilot, opencode
from odev.plugins.odev_plugin_ai.common.handlers.claude import ClaudeHandler


def command(handler, prompt: str | None = "Fix the invoice", resume: str | None = None) -> list[str]:
    handler.structured = True
    return handler.get_command(prompt, resume, [], None, headless=False, yolo=False)


def test_each_agent_names_the_protocol_it_speaks(tmp_path: Path) -> None:
    assert ClaudeHandler("claude", tmp_path, None).structured_protocol == "claude"
    assert agy.AgyHandler("agy", tmp_path, None).structured_protocol == "acp"
    assert copilot.CopilotHandler("copilot", tmp_path, None).structured_protocol == "acp"
    assert opencode.OpenCodeHandler("opencode-cli", tmp_path, None).structured_protocol == "acp"


def test_copilot_speaks_acp_and_keeps_its_rules(tmp_path: Path) -> None:
    cmd = command(copilot.CopilotHandler("copilot", tmp_path, None), resume="abc")
    assert "--acp" in cmd
    assert "--allow-tool=read" in cmd
    # The app sends the prompt and loads the session over ACP.
    assert "Fix the invoice" not in cmd
    assert not any(a.startswith("--resume") for a in cmd)


def test_opencode_speaks_acp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(opencode, "find_agent", lambda *_: "/usr/bin/opencode")
    cmd = command(opencode.OpenCodeHandler("opencode-cli", tmp_path, None), resume="abc")
    assert cmd == ["/usr/bin/opencode", "acp"]


def test_agy_speaks_acp(tmp_path: Path) -> None:
    handler = agy.AgyHandler("agy", tmp_path, None)
    cmd = command(handler, resume="abc")
    assert cmd[:2] == ["agy", "acp"]
    # The app sends the prompt, loads the conversation and picks the model over ACP.
    assert "Fix the invoice" not in cmd
    assert "--conversation" not in cmd
    assert "--dangerously-skip-permissions" not in cmd
    handler.structured = True
    yolo = handler.get_command(None, None, [], None, headless=False, yolo=True)
    assert yolo == ["agy", "acp", "--dangerously-skip-permissions"]
