"""Orphan reaping in `common/postgres.py` must spare the dirs of a session that is still running."""

import os
import time
from pathlib import Path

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


class _Host(PostgresSandbox):
    """A sandbox whose host PostgreSQL is faked, to see which names `keep_database` settles on."""

    def __init__(self, existing: set[str]):
        super().__init__()
        self.existing = existing
        self.created: list[str] = []

    def _host_database_exists(self, host_socket_dir, port, name):
        return name in self.existing

    def _create_database(self, socket_dir, user, database, port="5432"):
        self.created.append(database)
        return False  # stops before any dump: only the name is under test


def test_keep_database_never_reuses_a_host_database(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    (tmp_path / ".s.PGSQL.5432").touch()
    monkeypatch.setattr(PostgresSandbox, "_host_socket_dir", staticmethod(lambda: tmp_path))
    host = _Host({"demo-ai"})
    host.keeper("demo", "", tmp_path)()
    assert len(host.created) == 1
    assert host.created[0].startswith("demo-ai-") and host.created[0] != "demo-ai"


def test_keep_database_refuses_an_exotic_name(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    (tmp_path / ".s.PGSQL.5432").touch()
    monkeypatch.setattr(PostgresSandbox, "_host_socket_dir", staticmethod(lambda: tmp_path))
    host = _Host(set())
    assert host.keep_database("demo", "x'; DROP DATABASE demo; --", tmp_path) is False
    assert host.created == []
