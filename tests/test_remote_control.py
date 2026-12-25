"""--remote-control: the agent starts with its own remote control on, in its terminal interface."""

from pathlib import Path

from odev.plugins.odev_plugin_ai.common.handlers import agy, copilot, opencode
from odev.plugins.odev_plugin_ai.common.handlers.claude import ClaudeHandler


def command(handler, *, remote: bool = True, structured: bool = False) -> list[str]:
    handler.remote_control = remote
    handler.structured = structured
    return handler.get_command("Fix the invoice", "abc", ["/work/extra"], None, headless=False, yolo=False)


def test_the_agents_that_can_start_with_it(tmp_path: Path) -> None:
    assert ClaudeHandler("claude", tmp_path, None).remote_control_flag == "--remote-control"
    assert agy.AgyHandler("agy", tmp_path, None).remote_control_flag == "--remote-control"
    assert copilot.CopilotHandler("copilot", tmp_path, None).remote_control_flag is None
    assert opencode.OpenCodeHandler("opencode-cli", tmp_path, None).remote_control_flag is None


def test_agy_resumes_the_conversation_with_remote_control(tmp_path: Path) -> None:
    cmd = command(agy.AgyHandler("agy", tmp_path, None))
    assert cmd[cmd.index("--conversation") + 1] == "abc"
    assert cmd[-1] == "--remote-control"


def test_claude_takes_it_last_so_its_optional_name_takes_nothing(tmp_path: Path) -> None:
    cmd = command(ClaudeHandler("claude", tmp_path, None))
    assert cmd[-1] == "--remote-control"
    assert "Fix the invoice" in cmd


def test_not_asked_not_added(tmp_path: Path) -> None:
    assert "--remote-control" not in command(agy.AgyHandler("agy", tmp_path, None), remote=False)
    assert "--remote-control" not in command(ClaudeHandler("claude", tmp_path, None), remote=False)


def test_a_chat_has_no_terminal_to_show_it_in(tmp_path: Path) -> None:
    assert "--remote-control" not in command(agy.AgyHandler("agy", tmp_path, None), structured=True)
    assert "--remote-control" not in command(ClaudeHandler("claude", tmp_path, None), structured=True)
