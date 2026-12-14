"""Orphan reaping in `common/postgres.py` must spare the dirs of a session that is still running."""

import os
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from odev.plugins.odev_plugin_ai.common.postgres import _ORPHAN_MIN_AGE_SECONDS, PostgresSandbox


def _old_dir(root: Path, name: str, *children: str) -> Path:
    """Create an `odev-ai-*` dir, with its `children`, old enough to be taken for an orphan."""
    directory = root / name
    directory.mkdir()
    for child in children:
        (directory / child).mkdir()
    past = time.time() - _ORPHAN_MIN_AGE_SECONDS - 60
    os.utime(directory, (past, past))
    return directory


@pytest.fixture
def scan_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point the reaper at `tmp_path` only, never at the host's real /tmp."""
    monkeypatch.setattr(PostgresSandbox, "_scan_dirs", staticmethod(lambda: [tmp_path]))
    return tmp_path


def test_reaps_old_unclaimed_dir(scan_root: Path):
    orphan = _old_dir(scan_root, "odev-ai-claude-orphan")
    PostgresSandbox.cleanup_orphans()
    assert not orphan.exists()


def test_spares_old_dir_of_live_session(scan_root: Path):
    home = _old_dir(scan_root, "odev-ai-claude-live", ".claude")
    with PostgresSandbox.claim_dirs(home):
        PostgresSandbox.cleanup_orphans()
        assert (home / ".claude").is_dir()


def test_reaps_dir_once_its_session_ended(scan_root: Path):
    home = _old_dir(scan_root, "odev-ai-claude-ended")
    with PostgresSandbox.claim_dirs(home):
        pass
    PostgresSandbox.cleanup_orphans()
    assert not home.exists()


def test_spares_young_dir(scan_root: Path):
    young = scan_root / "odev-ai-claude-young"
    young.mkdir()
    PostgresSandbox.cleanup_orphans()
    assert young.is_dir()


def test_a_planted_pid_file_kills_nothing(scan_root: Path):
    """The sandbox's $HOME and /tmp are `odev-ai-*` dirs too: a pid the agent wrote there is never signalled."""
    bystander = subprocess.Popen(["sleep", "60"], start_new_session=True)  # noqa: S607 - a harmless process
    try:
        for name in ("odev-ai-tmp-claude-x", "odev-ai-pgdata-x"):
            planted = _old_dir(scan_root, name)
            (planted / "postmaster.pid").write_text(f"{bystander.pid}\n")
            past = time.time() - _ORPHAN_MIN_AGE_SECONDS - 60
            os.utime(planted, (past, past))
        PostgresSandbox.cleanup_orphans()
        assert bystander.poll() is None
        assert not list(scan_root.iterdir())
    finally:
        bystander.kill()
        bystander.wait()


def test_copy_database_parallel_uses_directory_format_and_jobs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    sandbox = object.__new__(PostgresSandbox)
    monkeypatch.setattr(sandbox, "_get_pg_bin", lambda name: name)
    monkeypatch.setattr(sandbox, "_parallel_jobs", lambda: 4)
    calls: list[list[str]] = []

    def fake_run(cmd, **_kwargs):
        calls.append(cmd)
        return SimpleNamespace(returncode=0, stderr=b"")

    monkeypatch.setattr(subprocess, "run", fake_run)

    assert sandbox._copy_database_parallel("demo", tmp_path / "host", tmp_path / "ephemeral", "alice") is True
    dump_cmd, restore_cmd = calls
    assert dump_cmd[:10] == ["pg_dump", "-h", str(tmp_path / "host"), "-d", "demo", "-Fd", "-Z", "0", "-j", "4"]
    assert restore_cmd[:11] == [
        "pg_restore",
        "-h",
        str(tmp_path / "ephemeral"),
        "-p",
        "5432",
        "-U",
        "alice",
        "-d",
        "demo",
        "-j",
        "4",
    ]


@pytest.mark.parametrize(
    ("case", "expected"),
    [
        ((1, 0, b""), False),
        ((0, 1, b"pg_restore: error: connection failed"), False),
        ((0, 1, b"pg_restore: warning: errors ignored on restore: 1\n"), True),
    ],
)
def test_copy_database_parallel_error_handling(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: tuple[int, int, bytes],
    expected: bool,
):
    dump_rc, restore_rc, restore_err = case
    sandbox = object.__new__(PostgresSandbox)
    monkeypatch.setattr(sandbox, "_get_pg_bin", lambda name: name)
    monkeypatch.setattr(sandbox, "_parallel_jobs", lambda: 2)
    results = iter(
        [
            SimpleNamespace(returncode=dump_rc, stderr=b"dump failed" if dump_rc else b""),
            SimpleNamespace(returncode=restore_rc, stderr=restore_err),
        ]
    )
    monkeypatch.setattr(subprocess, "run", lambda _cmd, **_kwargs: next(results))

    assert sandbox._copy_database_parallel("demo", tmp_path / "host", tmp_path / "ephemeral", "alice") is expected
