"""Orphan reaping in `common/postgres.py` must spare the dirs of a session that is still running."""

import os
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from odev.plugins.odev_plugin_ai.common import postgres
from odev.plugins.odev_plugin_ai.common.postgres import (
    _ORPHAN_MIN_AGE_SECONDS,
    PostgresSandbox,
    session_dirs_root,
)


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


@pytest.fixture
def disk_tmp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A Linux host without `TMPDIR`, whose /var/tmp is `tmp_path`."""
    monkeypatch.setattr(postgres.sys, "platform", "linux")
    monkeypatch.setattr(postgres, "_DISK_TMP", tmp_path)
    monkeypatch.delenv("TMPDIR", raising=False)
    return tmp_path


def test_session_dirs_are_on_disk_and_reaped_there(disk_tmp: Path):
    assert session_dirs_root() == disk_tmp
    assert disk_tmp in PostgresSandbox._scan_dirs()


def test_the_dump_of_a_copied_database_is_on_disk(disk_tmp: Path, monkeypatch: pytest.MonkeyPatch):
    dumps: list[Path] = []

    def run(argv, **_kwargs):
        if "-f" in argv:
            dumps.append(Path(argv[argv.index("-f") + 1]))
        return SimpleNamespace(returncode=0, stdout=b"", stderr=b"")

    monkeypatch.setattr(postgres.subprocess, "run", run)
    PostgresSandbox()._copy_database_parallel("demo", disk_tmp / "host", disk_tmp / "ephemeral", "alice")
    assert [disk_tmp in dump.parents for dump in dumps] == [True]


def test_session_dirs_follow_an_explicit_tmpdir(disk_tmp: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("TMPDIR", str(disk_tmp))
    monkeypatch.setattr(postgres.tempfile, "gettempdir", lambda: "/chosen")
    assert session_dirs_root() == Path("/chosen")


def test_session_dirs_fall_back_without_a_disk_tmp(disk_tmp: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(postgres, "_DISK_TMP", disk_tmp / "missing")
    monkeypatch.setattr(postgres.tempfile, "gettempdir", lambda: "/default")
    assert session_dirs_root() == Path("/default")


class _Host(PostgresSandbox):
    """A sandbox whose host PostgreSQL is faked, to see what `keep_database` does to it."""

    def __init__(self, existing: set[str], restore_error: str | None = None, drop_error: str | None = None):
        super().__init__()
        self.existing = set(existing)
        self.restore_error = restore_error
        self.drop_error = drop_error
        self.created: list[str] = []
        self.statements: list[str] = []

    def _host_database_exists(self, host_socket_dir, port, name):
        return name in self.existing

    def _create_database(self, socket_dir, user, database, port="5432"):
        self.created.append(database)
        self.existing.add(database)
        return True

    def _restore_into_host(self, database, ephemeral_socket_dir, host_socket_dir, port, user, target):  # noqa: PLR0913
        return self.restore_error

    def _host_sql(self, socket_dir, port, user, statement):
        self.statements.append(statement)
        if statement.startswith('DROP DATABASE "') and self.drop_error:
            return self.drop_error
        return None


@pytest.fixture
def host_socket(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    (tmp_path / ".s.PGSQL.5432").touch()
    monkeypatch.setattr(PostgresSandbox, "_host_socket_dir", staticmethod(lambda: tmp_path))
    return tmp_path


def test_keep_database_replaces_the_one_of_that_name(host_socket: Path):
    host = _Host({"demo-ai"})
    assert host.keeper("demo", "", host_socket)() is True
    staging = host.created[0]
    assert staging != "demo-ai"
    assert host.statements == [
        'DROP DATABASE "demo-ai" WITH (FORCE);',
        f'ALTER DATABASE "{staging}" RENAME TO "demo-ai";',
    ]


def test_keep_database_saves_back_over_a_kept_database(host_socket: Path):
    host = _Host({"demo-ai"})
    host.keeper("demo-ai", "", host_socket)()
    assert host.statements[-1].endswith('RENAME TO "demo-ai";')


def test_keep_database_leaves_the_old_one_when_the_restore_fails(host_socket: Path):
    host = _Host({"demo-ai"}, restore_error="boom")
    assert host.keeper("demo", "", host_socket)() is False
    assert host.statements == [f'DROP DATABASE IF EXISTS "{host.created[0]}";']


def test_keep_database_keeps_a_dated_copy_when_the_old_one_cannot_be_dropped(host_socket: Path):
    host = _Host({"demo-ai"}, drop_error="in use")
    assert host.keeper("demo", "", host_socket)() is True
    renamed_to = host.statements[-1].rsplit('"', 2)[-2]
    assert renamed_to.startswith("demo-ai-") and renamed_to != "demo-ai"


def test_keep_database_refuses_an_exotic_name(host_socket: Path):
    host = _Host(set())
    assert host.keep_database("demo", "x'; DROP DATABASE demo; --", host_socket) is False
    assert host.created == []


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
