"""The agent's login stays in step with the host's while it runs: a renewal is never lost."""

import os
import signal
from pathlib import Path
from types import SimpleNamespace

import pytest

from odev.plugins.odev_plugin_ai.common.sandbox.base import Sandbox
from odev.plugins.odev_plugin_ai.common.sandbox.login_sync import LoginSync


REL = ".claude/.credentials.json"


def _homes(tmp_path: Path) -> tuple[Path, Path, LoginSync]:
    host, session = tmp_path / "home", tmp_path / "playground"
    for home in (host, session):
        (home / ".claude").mkdir(parents=True)
        (home / REL).write_text('{"token": "old"}')
    return host, session, LoginSync(session, host, {REL: b'{"token": "old"}'})


def test_a_login_renewed_in_the_session_reaches_the_host_at_once(tmp_path: Path) -> None:
    host, session, sync = _homes(tmp_path)
    (session / REL).write_text('{"token": "session"}')
    sync.sync()
    assert (host / REL).read_text() == '{"token": "session"}'


def test_a_login_renewed_elsewhere_reaches_the_session(tmp_path: Path) -> None:
    host, session, sync = _homes(tmp_path)
    (host / REL).write_text('{"token": "other session"}')
    sync.sync()
    assert (session / REL).read_text() == '{"token": "other session"}'

    # Now in step: a later renewal on either side goes on crossing.
    (session / REL).write_text('{"token": "session"}')
    sync.sync()
    assert (host / REL).read_text() == '{"token": "session"}'


def test_the_end_of_the_session_only_saves_to_the_host(tmp_path: Path) -> None:
    host, session, sync = _homes(tmp_path)
    (host / REL).write_text('{"token": "other session"}')
    sync.stop()
    assert (session / REL).read_text() == '{"token": "old"}'
    assert (host / REL).read_text() == '{"token": "other session"}'


def test_a_link_planted_in_the_session_is_neither_read_nor_written_through(tmp_path: Path) -> None:
    host, session, sync = _homes(tmp_path)
    outside = tmp_path / "outside.json"
    outside.write_text('{"token": "planted"}')
    (session / REL).unlink()
    (session / REL).symlink_to(outside)
    sync.sync()
    assert (host / REL).read_text() == '{"token": "old"}'

    # Nor is a host renewal written to the file it points to.
    (host / REL).write_text('{"token": "renewed"}')
    sync.sync()
    assert outside.read_text() == '{"token": "planted"}'


def test_a_folder_of_the_session_pointing_out_is_left_alone(tmp_path: Path) -> None:
    host, session, sync = _homes(tmp_path)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / ".credentials.json").write_text('{"token": "planted"}')
    (session / REL).unlink()
    (session / ".claude").rmdir()
    (session / ".claude").symlink_to(elsewhere)
    (host / REL).write_text('{"token": "renewed"}')
    sync.sync()
    assert (host / REL).read_text() == '{"token": "renewed"}'
    assert (elsewhere / ".credentials.json").read_text() == '{"token": "planted"}'


def test_the_background_look_runs_until_stopped(tmp_path: Path) -> None:
    host, session, sync = _homes(tmp_path)
    sync.INTERVAL = 0.01
    sync.start()
    try:
        (session / REL).write_text('{"token": "session"}')
        for _ in range(200):
            if (host / REL).read_text() == '{"token": "session"}':
                break
            sync._stopped.wait(0.01)
    finally:
        sync.stop()
    assert (host / REL).read_text() == '{"token": "session"}'
    assert sync._thread is not None
    assert not sync._thread.is_alive()


def test_a_closed_terminal_still_lets_the_session_end(tmp_path: Path) -> None:
    previous = signal.getsignal(signal.SIGHUP)
    sandbox = SimpleNamespace(_login_copies={})
    try:
        Sandbox._follow_logins(sandbox, tmp_path, tmp_path)
        # SIGHUP would end odev on the spot: as an interrupt, the backends' cleanup still runs.
        with pytest.raises(KeyboardInterrupt):
            os.kill(os.getpid(), signal.SIGHUP)
    finally:
        signal.signal(signal.SIGHUP, previous)
