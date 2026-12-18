"""`--settings`: a Claude Code settings file for the session, e.g. another inference server."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from odev.plugins.odev_plugin_ai.common.handlers.claude import ClaudeHandler
from odev.plugins.odev_plugin_ai.common.mixins import AICommandMixin


def command(tmp_path: Path, settings: Path | None, model: str = "auto") -> list[str]:
    handler = ClaudeHandler("claude", tmp_path, None)
    handler.settings_file = settings
    return handler.get_command(prompt=None, resume=None, all_candidate_paths=[], model=model, headless=False, yolo=True)


def test_claude_gets_the_settings_file(tmp_path: Path) -> None:
    settings = tmp_path / "settings-odoo.json"
    cmd = command(tmp_path, settings)
    assert cmd[cmd.index("--settings") + 1] == str(settings)
    assert "--settings" not in command(tmp_path, None)


def resolve(tmp_path: Path, cli: str = "claude", explicit: str | None = None, configured: str = "") -> Path | None:
    def error(message: str) -> Exception:
        return RuntimeError(message)

    mixin = SimpleNamespace(
        args=SimpleNamespace(settings=explicit),
        config=SimpleNamespace(ai=SimpleNamespace(claude_settings=configured)),
        error=error,
    )
    return AICommandMixin._resolve_settings(mixin, cli)  # type: ignore[arg-type]


def test_the_option_wins_over_the_config(tmp_path: Path) -> None:
    mine, configured = tmp_path / "mine.json", tmp_path / "configured.json"
    mine.write_text("{}")
    configured.write_text("{}")
    assert resolve(tmp_path, explicit=str(mine), configured=str(configured)) == mine
    assert resolve(tmp_path, configured=str(configured)) == configured
    # An empty option starts without the configured file.
    assert resolve(tmp_path, explicit="", configured=str(configured)) is None


def test_other_agents_ignore_the_configured_file_but_refuse_the_option(tmp_path: Path) -> None:
    configured = tmp_path / "configured.json"
    configured.write_text("{}")
    assert resolve(tmp_path, cli="agy", configured=str(configured)) is None
    with pytest.raises(RuntimeError, match="Claude only"):
        resolve(tmp_path, cli="agy", explicit=str(configured))


@pytest.mark.parametrize("content", [None, "not json", "[]"])
def test_a_missing_or_broken_file_stops_the_run(tmp_path: Path, content: str | None) -> None:
    path = tmp_path / "settings.json"
    if content is not None:
        path.write_text(content)
    with pytest.raises(RuntimeError, match="settings file"):
        resolve(tmp_path, explicit=str(path))
