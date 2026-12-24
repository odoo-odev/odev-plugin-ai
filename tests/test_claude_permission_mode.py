"""The mode Claude Code starts in without -y: its own settings' when they name one, else acceptEdits."""

import json
from pathlib import Path

import pytest

from odev.plugins.odev_plugin_ai.common.handlers.claude import ClaudeHandler


def command(home: Path, settings: object | None = None, *, yolo: bool = False) -> list[str]:
    if settings is not None:
        (home / ".claude").mkdir(parents=True, exist_ok=True)
        (home / ".claude" / "settings.json").write_text(json.dumps(settings))
    return ClaudeHandler("claude", home, None).get_command(None, None, [], None, headless=False, yolo=yolo)


def mode_in(cmd: list[str]) -> str | None:
    return cmd[cmd.index("--permission-mode") + 1] if "--permission-mode" in cmd else None


def test_accept_edits_without_settings(tmp_path: Path) -> None:
    assert mode_in(command(tmp_path)) == "acceptEdits"


@pytest.mark.parametrize("mode", ["auto", "plan", "bypassPermissions"])
def test_a_default_mode_of_the_user_is_left_to_claude(tmp_path: Path, mode: str) -> None:
    assert mode_in(command(tmp_path, {"permissions": {"defaultMode": mode}})) is None


@pytest.mark.parametrize("settings", [{}, {"permissions": {}}, {"permissions": "auto"}, ["auto"]])
def test_no_default_mode_keeps_accept_edits(tmp_path: Path, settings: object) -> None:
    assert mode_in(command(tmp_path, settings)) == "acceptEdits"


def test_unreadable_settings_keep_accept_edits(tmp_path: Path) -> None:
    (tmp_path / ".claude").mkdir()
    (tmp_path / ".claude" / "settings.json").write_text("{not json")
    assert mode_in(command(tmp_path)) == "acceptEdits"


def test_yolo_skips_the_permission_mode(tmp_path: Path) -> None:
    cmd = command(tmp_path, yolo=True)
    assert "--dangerously-skip-permissions" in cmd
    assert mode_in(cmd) is None


def allowed_in(cmd: list[str]) -> list[str]:
    return cmd[cmd.index("--allowedTools") + 1].split(",")


def test_a_pasted_task_lets_no_command_run_unasked(tmp_path: Path) -> None:
    """Content written by others is in the prompt: git, odev and pre-commit go by the user first."""
    handler = ClaudeHandler("claude", tmp_path, None)
    assert "Bash(git:*)" in allowed_in(handler.get_command(None, None, [], None, headless=False, yolo=False))
    handler.untrusted_prompt = True
    allowed = allowed_in(handler.get_command(None, None, [], None, headless=False, yolo=False))
    assert not [tool for tool in allowed if tool.startswith("Bash")]
    assert {"Read", "Edit"} <= set(allowed)


@pytest.mark.parametrize("yolo", [False, True])
def test_a_plan_first_session_starts_in_plan_mode(tmp_path: Path, yolo: bool) -> None:
    """Asked for this run, planning wins over -y and over the user's own default mode."""
    handler = ClaudeHandler("claude", tmp_path, None)
    (tmp_path / ".claude").mkdir()
    (tmp_path / ".claude" / "settings.json").write_text(json.dumps({"permissions": {"defaultMode": "auto"}}))
    handler.plan_first = True
    cmd = handler.get_command(None, None, [], None, headless=False, yolo=yolo)
    assert mode_in(cmd) == "plan"
    assert "--dangerously-skip-permissions" not in cmd
