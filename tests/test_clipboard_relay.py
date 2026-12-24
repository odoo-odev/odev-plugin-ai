"""The image pasted from a terminal reaches the sandbox only once the user allowed it, on the host."""

import subprocess
from pathlib import Path

import pytest

from odev.plugins.odev_plugin_ai.common.clipboard_relay import GRANT_SECONDS, ClipboardRelay


PNG = b"\x89PNG\r\n\x1a\nfake"


class Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock() -> Clock:
    return Clock()


def _relay(folder: Path, clock: Clock, answers: list[bool], has_image: bool = True) -> ClipboardRelay:
    def ask(text: str, timeout: float) -> bool:
        return answers.pop(0)

    return ClipboardRelay(folder, "The claude agent", ask, lambda: has_image, lambda: PNG, clock)


def _run(relay: ClipboardRelay, *argv: str) -> subprocess.CompletedProcess:
    return subprocess.run([str(relay.folder / "bin" / argv[0]), *argv[1:]], capture_output=True, check=False)  # noqa: S603


def test_the_stand_ins_get_the_image_once_the_user_allowed_it(tmp_path: Path, clock: Clock) -> None:
    answers = [True]
    relay = _relay(tmp_path, clock, answers)
    relay.start()
    try:
        assert _run(relay, "xclip", "-selection", "clipboard", "-o", "-t", "TARGETS").stdout == b"image/png\n"
        assert _run(relay, "xclip", "-selection", "clipboard", "-o", "-t", "image/png").stdout == PNG
        # The same paste, read again by the agent: not asked a second time.
        assert _run(relay, "wl-paste", "--type", "image/png").stdout == PNG
    finally:
        relay.stop()
    assert answers == []


def test_a_refusal_serves_nothing_and_stops_a_loop_of_dialogs(tmp_path: Path, clock: Clock) -> None:
    answers = [False]
    relay = _relay(tmp_path, clock, answers)
    relay.start()
    try:
        refused = _run(relay, "wl-paste", "--type", "image/png")
        assert refused.returncode == 1
        assert refused.stdout == b""
        assert b"refused" in refused.stderr
        assert _run(relay, "wl-paste", "--type", "image/png").returncode == 1
    finally:
        relay.stop()
    assert answers == []


def test_text_is_never_asked_for(tmp_path: Path, clock: Clock) -> None:
    relay = _relay(tmp_path, clock, [])
    relay.start()
    try:
        assert _run(relay, "wl-paste", "--no-newline").returncode == 1
        assert _run(relay, "xclip", "-selection", "clipboard", "-o").returncode == 1
        assert _run(relay, "xclip", "-selection", "clipboard").returncode == 1
        assert _run(relay, "xsel", "--clipboard", "--output").returncode == 1
    finally:
        relay.stop()


def test_no_dialog_without_an_image(tmp_path: Path, clock: Clock) -> None:
    relay = _relay(tmp_path, clock, [], has_image=False)
    assert relay.answer("image")[0] == b"no"


def test_a_grant_and_a_refusal_last_a_few_seconds(tmp_path: Path, clock: Clock) -> None:
    answers = [True, False, True]
    relay = _relay(tmp_path, clock, answers)

    assert relay.answer("image") == (b"ok", PNG)
    clock.now += GRANT_SECONDS + 1
    assert relay.answer("image")[0] == b"no"
    assert relay._granted is None
    assert relay.answer("image")[0] == b"no"  # still refused, not asked
    clock.now += GRANT_SECONDS + 1
    assert relay.answer("image") == (b"ok", PNG)
    assert answers == []
