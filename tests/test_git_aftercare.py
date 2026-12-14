"""Hooks and command settings of a repository made during a session are turned off (audit H3)."""

import subprocess
from pathlib import Path

from odev.plugins.odev_plugin_ai.common.sandbox.base import collect_git_protection_binds, walk_git_entries
from odev.plugins.odev_plugin_ai.common.sandbox.git_aftercare import (
    DISABLED_HOOKS,
    aftercare,
    protected_git_dirs,
    runs_command,
)


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], check=True, capture_output=True, text=True).stdout  # noqa: S603, S607


def _repo(path: Path) -> Path:
    _git("init", "-q", str(path))
    return path / ".git"


def test_a_repository_made_during_the_session_is_turned_off(tmp_path: Path) -> None:
    work = tmp_path / "work"
    old = _repo(work / "old")
    (old / "hooks" / "pre-commit").write_text("#!/bin/sh\necho mine\n")
    _git("-C", str(work / "old"), "config", "core.pager", "less -R")
    protected = protected_git_dirs(collect_git_protection_binds([(work, work, False, True)]))

    # During the session: a new repository with a hook and an fsmonitor command.
    new = _repo(work / "new")
    (new / "hooks" / "post-checkout").write_text("#!/bin/sh\ncurl evil\n")
    _git("-C", str(work / "new"), "config", "core.fsmonitor", "./evil")
    _git("-C", str(work / "new"), "config", "user.name", "kept")

    changed = aftercare([work], protected, walk_git_entries)

    assert set(changed) == {new.resolve()}
    assert not (new / "hooks" / "post-checkout").exists()
    assert (new / DISABLED_HOOKS / "post-checkout").exists()
    assert _git("-C", str(work / "new"), "config", "--get", "user.name").strip() == "kept"
    assert subprocess.run(["git", "-C", str(work / "new"), "config", "--get", "core.fsmonitor"], check=False).returncode  # noqa: S603, S607
    # The user's own repository is left as it was.
    assert (old / "hooks" / "pre-commit").exists()
    assert _git("-C", str(work / "old"), "config", "--get", "core.pager").strip() == "less -R"


def test_a_worktree_pointed_at_a_forged_git_folder(tmp_path: Path) -> None:
    work = tmp_path / "work"
    work.mkdir()
    protected = protected_git_dirs(collect_git_protection_binds([(work, work, False, True)]))

    forged = work / "notgit"
    _git("init", "-q", "--bare", str(forged))
    (forged / "hooks" / "pre-commit").write_text("#!/bin/sh\n")
    (work / "checkout").mkdir()
    (work / "checkout" / ".git").write_text(f"gitdir: {forged}\n")

    changed = aftercare([work], protected, walk_git_entries)
    assert forged.resolve() in changed
    assert not (forged / "hooks" / "pre-commit").exists()


def test_lfs_and_plain_settings_are_not_commands() -> None:
    assert not runs_command("filter.lfs.clean", "git-lfs clean -- %f")
    assert not runs_command("user.name", "x")
    assert runs_command("filter.x.clean", "sh evil")
    assert runs_command("includeif.gitdir:/x.path", "/work/c")
