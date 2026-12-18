"""Turn off what a session left in git that would run commands on the host.

The sandbox keeps the hooks and config of the repositories it finds at launch read-only (see
`base.collect_git_protection_binds`). A repository the agent creates or clones during the
session, or a worktree it points at a ``.git`` of its own, has none of that: its hooks and
the commands its config names (``core.fsmonitor``, ``filter.*.clean``, ``core.sshCommand``…)
would run the next time git is used there on the host, outside the sandbox. After the
session, they are turned off, and the user is told.
"""

import os
import re
import shutil
import subprocess
from collections.abc import Iterable
from pathlib import Path

from odev.common.logging import logging


logger = logging.getLogger(__name__)


DISABLED_HOOKS = "hooks.disabled-by-odev"
"""Where the hooks of a repository made during a session are moved, inside its git folder."""

_COMMAND_KEYS = frozenset(
    {
        "core.pager",
        "core.editor",
        "core.sshcommand",
        "core.askpass",
        "core.gitproxy",
        "core.alternaterefscommand",
        "core.fsmonitor",
        "core.hookspath",
        "diff.external",
        "sequence.editor",
        "gpg.program",
        "gpg.ssh.defaultkeycommand",
        "credential.helper",
        "uploadpack.packobjectshook",
        "web.browser",
        "interactive.difffilter",
    }
)
"""Keys whose value is a command git runs, or a place it runs them from."""

_COMMAND_SECTIONS = ("pager.", "include.", "includeif.", "alias.", "url.", "protocol.", "sendemail.")
"""Sections turned off whole: commands (an alias can shadow one the user types every day, a
pager), other files read as config, and what makes a plain address a command (``url.*.insteadOf``
rewriting to ``ext::``, ``protocol.ext.allow``)."""

_TRANSPORT_ADDRESS = re.compile(r"[A-Za-z0-9+.-]+::")
"""``<transport>::<address>``: git runs ``git-remote-<transport>``, and with ``ext`` the address itself."""

_COMMAND_SUFFIXES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("filter.", (".clean", ".smudge", ".process")),
    ("diff.", (".textconv", ".command")),
    ("merge.", (".driver",)),
    ("remote.", (".uploadpack", ".receivepack", ".vcs")),
    ("credential.", (".helper",)),
    ("gpg.", (".program",)),
    ("difftool.", (".cmd",)),
    ("mergetool.", (".cmd",)),
    ("man.", (".cmd",)),
    ("browser.", (".cmd",)),
    ("guitool.", (".cmd",)),
    ("trailer.", (".command", ".cmd")),
    ("tar.", (".command",)),
)

_LFS = {
    "filter.lfs.clean": "git-lfs clean -- %f",
    "filter.lfs.smudge": "git-lfs smudge -- %f",
    "filter.lfs.process": "git-lfs filter-process",
}
"""git-lfs' own filter, as `git lfs install --local` writes it: left alone."""


def runs_command(key: str, value: str) -> bool:
    """Whether ``key = value`` (key lowercased, as git lists it) makes git run a command."""
    value = value.strip()
    if _LFS.get(key) == value:
        return False
    if key.startswith("remote.") and key.endswith((".url", ".pushurl")):
        return bool(_TRANSPORT_ADDRESS.match(value))
    if key.startswith("submodule.") and key.endswith(".update"):
        return value.startswith("!")
    return (
        key in _COMMAND_KEYS
        or key.startswith(_COMMAND_SECTIONS)
        or any(key.startswith(section) and key.endswith(suffixes) for section, suffixes in _COMMAND_SUFFIXES)
    )


def _git_dirs_of(entry: Path) -> list[Path]:
    """The git folders a ``.git`` entry makes git read: itself, or what its ``gitdir:`` names and that one's common dir."""
    if entry.is_dir():
        return [entry]
    try:
        pointer = entry.read_text(errors="replace").strip().removeprefix("gitdir:").strip()
    except OSError:
        return []
    if not pointer:
        return []
    gitdir = Path(pointer) if Path(pointer).is_absolute() else entry.parent / pointer
    found = [gitdir]
    try:
        common = (gitdir / "commondir").read_text(errors="replace").strip()
    except OSError:
        return found
    if common:
        found.append(Path(common) if Path(common).is_absolute() else gitdir / common)
    return found


def _config_entries(config: Path) -> list[tuple[str, str]]:
    """The ``(key, value)`` of one config file, read by git itself, without following its includes."""
    result = subprocess.run(  # noqa: S603 - git on PATH, reading one file
        ["git", "config", "--file", str(config), "--list", "-z"],  # noqa: S607
        capture_output=True,
        check=False,
        env={**os.environ, "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull},
    )
    entries = []
    for item in result.stdout.decode(errors="replace").split("\0"):
        if item:
            key, _, value = item.partition("\n")
            entries.append((key, value))
    return entries


def _unset(config: Path, key: str) -> None:
    subprocess.run(  # noqa: S603 - git on PATH, editing one file
        ["git", "config", "--file", str(config), "--unset-all", key],  # noqa: S607
        capture_output=True,
        check=False,
        env={**os.environ, "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull},
    )


def neutralize(git_dir: Path) -> list[str]:
    """Turn off the hooks and command-running settings of ``git_dir``; return what was turned off."""
    done: list[str] = []
    hooks = git_dir / "hooks"
    disabled = git_dir / DISABLED_HOOKS
    if hooks.is_symlink():
        disabled.mkdir(exist_ok=True)
        hooks.rename(disabled / "hooks")
        done.append("hooks (a link)")
    elif hooks.is_dir():
        for hook in sorted(hooks.iterdir()):
            if hook.name.endswith(".sample"):
                continue
            disabled.mkdir(exist_ok=True)
            hook.rename(disabled / hook.name)
            done.append(f"hook {hook.name}")

    for name in ("config", "config.worktree"):
        config = git_dir / name
        if config.is_symlink():
            config.unlink()
            done.append(f"{name} (a link)")
            continue
        if not config.is_file():
            continue
        for key in dict.fromkeys(key for key, value in _config_entries(config) if runs_command(key, value)):
            _unset(config, key)
            done.append(key)
    return done


def _identity(path: Path) -> tuple[int, int] | None:
    """What a folder is, whatever its path: the same after a rename, another for one put in its place."""
    try:
        info = path.stat()
    except OSError:
        return None
    return info.st_dev, info.st_ino


def protected_git_dirs(protection: Iterable[tuple[Path, Path, bool]]) -> set[tuple[int, int]]:
    """The git folders the sandbox protected at launch, from `collect_git_protection_binds`.

    The repositories whose hooks and config were read-only, and the worktree folders of theirs
    bound read-only: what they hold is the user's own, never changed here. Known by what they
    are, not by their path: a repository inside a folder of the run can be moved aside with its
    folder, and another one, with hooks, left at its path.
    """
    found: set[tuple[int, int]] = set()
    for src, _dst, ro in protection:
        if not ro:
            continue
        if src.name in ("hooks", "config", "config.worktree", "commondir", "gitdir"):
            folder = src.parent
        elif src.is_dir():
            folder = src
        else:
            continue
        if (identity := _identity(folder.resolve())) is not None:
            found.add(identity)
    return found


def aftercare(roots: Iterable[Path], protected: set[tuple[int, int]], walk) -> dict[Path, list[str]]:
    """Turn off what would run in the repositories of ``roots`` that were not protected at launch.

    :param roots: The folders the agent could write (the read-write binds' sources).
    :param protected: The git folders protected at launch, see :func:`protected_git_dirs`.
    :param walk: Lists the git folders and ``.git`` files of a folder (`base.walk_git_entries`).
    :return: For each git folder changed, what was turned off.
    """
    if shutil.which("git") is None:
        return {}
    writable = [Path(r).resolve() for r in roots]
    changed: dict[Path, list[str]] = {}
    for root in writable:
        if not root.is_dir():
            continue
        for git_dir in [git_dir for entry in walk(root) for git_dir in _git_dirs_of(entry)]:
            resolved = git_dir.resolve()
            if (
                resolved in changed
                or not resolved.is_dir()
                or _identity(resolved) in protected
                or not any(resolved.is_relative_to(w) for w in writable)
            ):
                continue
            try:
                if done := neutralize(resolved):
                    changed[resolved] = done
            except OSError as e:
                logger.warning(f"Could not check the git settings of {resolved}: {e}")
    return changed


def report(changed: dict[Path, list[str]]) -> None:
    """Tell the user what was turned off, and where."""
    if not changed:
        return
    lines = "\n".join(f"  {git_dir}: {', '.join(done)}" for git_dir, done in changed.items())
    logger.warning(
        "The agent made git repositories whose hooks or settings would run commands on your computer. "
        f"They were turned off (hooks moved to {DISABLED_HOOKS}):\n{lines}"
    )
