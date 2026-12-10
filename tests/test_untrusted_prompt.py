"""A pasted task is written by others: no command runs unasked, and nobody-to-ask runs are refused."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from odev.plugins.odev_plugin_ai.commands.ai import AICommand
from odev.plugins.odev_plugin_ai.common.handlers.copilot import CopilotHandler


def test_copilot_asks_before_each_command_of_a_pasted_task(tmp_path: Path) -> None:
    handler = CopilotHandler("copilot", tmp_path, odev=None)
    assert "--allow-tool=shell(git:*)" in handler.get_command(None, None, [], None, headless=False, yolo=False)
    handler.untrusted_prompt = True
    cmd = handler.get_command(None, None, [], None, headless=False, yolo=False)
    assert not [arg for arg in cmd if arg.startswith("--allow-tool=shell")]
    assert "--allow-tool=read" in cmd


class _RefusedError(Exception):
    pass


def command(*, headless: bool = False, yolo: bool = False, answer: bool = False) -> SimpleNamespace:
    asked: list[str] = []

    def confirm(message: str, default: bool = False) -> bool:
        asked.append(message)
        return answer

    return SimpleNamespace(
        args=SimpleNamespace(headless=headless, yolo=yolo),
        console=SimpleNamespace(confirm=confirm),
        error=_RefusedError,
        asked=asked,
    )


def test_headless_is_refused() -> None:
    cmd = command(headless=True, yolo=True, answer=True)
    with pytest.raises(_RefusedError, match="--headless"):
        AICommand._check_unattended_paste(cmd)  # type: ignore[arg-type]
    assert not cmd.asked


@pytest.mark.parametrize("answer", [False, True])
def test_yolo_is_confirmed_first_no_by_default(answer: bool) -> None:
    cmd = command(yolo=True, answer=answer)
    if answer:
        AICommand._check_unattended_paste(cmd)  # type: ignore[arg-type]
    else:
        with pytest.raises(_RefusedError, match="without -y"):
            AICommand._check_unattended_paste(cmd)  # type: ignore[arg-type]
    assert len(cmd.asked) == 1


def test_an_attended_run_is_not_asked() -> None:
    cmd = command()
    AICommand._check_unattended_paste(cmd)  # type: ignore[arg-type]
    assert not cmd.asked
