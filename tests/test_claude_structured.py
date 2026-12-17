"""--structured: Claude talks in JSON lines to the app in front, which sends the prompt itself."""

from pathlib import Path

from odev.plugins.odev_plugin_ai.common.handlers.claude import STRUCTURED_FLAGS, ClaudeHandler


def command(home: Path, prompt: str | None, *, structured: bool, yolo: bool = False) -> list[str]:
    handler = ClaudeHandler("claude", home, None)
    handler.structured = structured
    return handler.get_command(prompt, None, [], None, headless=False, yolo=yolo)


def test_structured_speaks_stream_json_and_asks_the_app(tmp_path: Path) -> None:
    cmd = command(tmp_path, None, structured=True)
    assert cmd[1 : 1 + len(STRUCTURED_FLAGS)] == list(STRUCTURED_FLAGS)


def test_structured_leaves_the_prompt_to_the_app(tmp_path: Path) -> None:
    assert "Fix the invoice" not in command(tmp_path, "Fix the invoice", structured=True)


def test_structured_keeps_the_permission_rules(tmp_path: Path) -> None:
    cmd = command(tmp_path, None, structured=True)
    assert "--allowedTools" in cmd
    assert "--dangerously-skip-permissions" not in cmd


def test_a_terminal_run_is_unchanged(tmp_path: Path) -> None:
    cmd = command(tmp_path, "Fix the invoice", structured=False)
    assert "--input-format" not in cmd
    assert "Fix the invoice" in cmd
