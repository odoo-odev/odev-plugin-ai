"""Base sandbox abstraction shared by all platform-specific backends.

Holds platform-agnostic logic (bind resolution, agent config sanitization,
warning rendering) and defines the contract that backends must implement.
"""

import contextlib
import json
import os
import shlex
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Iterable
from concurrent.futures import CancelledError, Future
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

from odev.common import string
from odev.common.console import console
from odev.common.databases.local import LocalDatabase
from odev.common.logging import logging
from odev.common.mixins.framework import OdevFrameworkMixin
from odev.common.odoobin import odoo_repositories
from odev.common.python import PythonEnv
from odev.common.version import OdooVersion

from odev.plugins.odev_plugin_ai.common.mcp import SERVERS_FILE
from odev.plugins.odev_plugin_ai.common.sandbox.git_aftercare import aftercare, report


if TYPE_CHECKING:
    from odev.plugins.odev_plugin_ai.common.netproxy import NetSession

logger = logging.getLogger(__name__)


def open_code_inside_workspaces(
    binds: list[tuple[Path, Path, bool, bool]], code: set[Path]
) -> list[tuple[Path, Path, bool, bool]]:
    """Make odev's own code writable where the user opened a folder holding it read-write.

    odev and its plugins are mounted read-only, as the agent must not change code that odev
    runs outside the sandbox. Mounted after their parents, they used to stay read-only even
    inside a workspace the user opened to work on them (`~/repos/odoo-odev` for
    `odoo-odev/odev-plugin-ai`): only naming the plugin's own folder made it writable. A
    folder the user opens read-write is a choice made knowingly, so it now covers them too.
    """
    workspaces = [dst for _src, dst, ro, primary in binds if primary and not ro]

    def opened(dst: Path) -> bool:
        return any(dst.is_relative_to(w) for w in workspaces)

    return [
        (src, dst, False, primary) if ro and src in code and opened(dst) else (src, dst, ro, primary)
        for src, dst, ro, primary in binds
    ]


_GIT_SCAN_SKIP_DIRS: frozenset[str] = frozenset(
    {
        "node_modules",
        "target",
        "__pycache__",
        ".venv",
        "venv",
        ".tox",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".cache",
    }
)

_GIT_PROTECTED_ENTRIES: tuple[str, ...] = ("hooks", "config", "config.worktree")
# A worktree reads its config and hooks from the directory its ``commondir`` names: rewritten,
# it would point git on the host at a ``.git`` the agent built, hooks included.
_GIT_WORKTREE_PROTECTED_ENTRIES: tuple[str, ...] = ("commondir", "config.worktree", "gitdir")


def pre_commit_cache(host_home: Path) -> Path | None:
    """The host's pre-commit cache, when it exists: the hook environments pre-commit runs on the host.

    The sandbox needs it writable (`pre-commit run` installs what it misses), but a hook
    environment the agent rewrote there would later run on the host, outside the sandbox, at the
    user's next commit. The backends give the sandbox a copy it may change and lose.
    """
    if home := os.environ.get("PRE_COMMIT_HOME"):
        path = Path(home)
    elif xdg := os.environ.get("XDG_CACHE_HOME"):
        path = Path(xdg) / "pre-commit"
    else:
        path = host_home / ".cache" / "pre-commit"
    return path if path.is_dir() else None


def shielded_pre_commit_cache(host_home: Path, writable: Iterable[Path]) -> Path | None:
    """The host's pre-commit cache when the sandbox could write it through a writable folder."""
    cache = pre_commit_cache(host_home)
    if cache is None or not any(cache.is_relative_to(d) for d in writable):
        return None
    return cache


def seed_pre_commit_home(cache: Path, home: Path) -> Path:
    """Make `home` a pre-commit cache of its own that still uses the environments of `cache`.

    pre-commit finds a hook's environment through its database, which holds absolute paths:
    a copy of it alone reuses every environment of `cache`, read-only, and what pre-commit
    installs next goes to `home`.
    """
    home.mkdir(parents=True, exist_ok=True)
    with contextlib.suppress(OSError):
        shutil.copy2(cache / "db.db", home / "db.db")
    return home


def _worktree_outside_binds(admin_dir: Path, writable_roots: list[Path]) -> bool:
    """Tell whether a live worktree's folder lies outside every writable bind.

    ``admin_dir/gitdir`` holds the path (absolute, or relative to ``admin_dir``) of the
    worktree's ``.git`` file. A worktree whose folder is gone on the host as well is dead,
    not hidden: it is left to the user to prune.
    """
    try:
        pointer = (admin_dir / "gitdir").read_text().strip()
    except OSError:
        return False
    if not pointer:
        return False
    folder = (admin_dir / pointer).parent
    if not folder.is_dir():
        return False
    folder = folder.resolve()
    return not any(folder.is_relative_to(root) for root in writable_roots)


def _collect_worktree_binds(
    worktrees_dir: Path, guest_worktrees_dir: Path, writable_roots: list[Path]
) -> list[tuple[Path, Path, bool]]:
    """Return the read-only mounts protecting the metadata of each worktree of a repository."""
    result: list[tuple[Path, Path, bool]] = []
    if not worktrees_dir.is_dir() or worktrees_dir.is_symlink():
        return result
    with contextlib.suppress(OSError):
        for wt in sorted(worktrees_dir.iterdir()):
            if not wt.is_dir() or wt.is_symlink():
                continue
            guest_wt = guest_worktrees_dir / wt.name
            if _worktree_outside_binds(wt, writable_roots):
                result.append((wt, guest_wt, True))
                continue
            for entry in _GIT_WORKTREE_PROTECTED_ENTRIES:
                src = wt / entry
                if src.exists() and not src.is_symlink():
                    result.append((src, guest_wt / entry, True))
    return result


def _ensure_hooks_dir(git_dir: Path) -> None:
    """Create a repository's missing ``hooks`` folder, empty, so it can be mounted read-only.

    A repository made without git's template has none: unprotected, the agent could create it
    and put in a hook that git, run on the host, would then execute outside the sandbox.
    """
    hooks = git_dir / "hooks"
    if not hooks.exists() and not hooks.is_symlink():
        with contextlib.suppress(OSError):
            hooks.mkdir()


def _collect_git_dir_binds(
    git_dir: Path, guest_git_dir: Path, writable_roots: list[Path]
) -> list[tuple[Path, Path, bool]]:
    """Return ``(src, dst, ro)`` mounts protecting a ``.git`` directory without breaking commits.

    The ``.git`` directory itself is bound read-write so it becomes a mountpoint (blocking
    ``mv .git .git.bak && cp -r ...`` with ``EBUSY``), while ``hooks``, ``config``, and
    ``config.worktree`` are bound read-only on top of it. Submodule gitdirs under
    ``.git/modules`` and worktree metadata under ``.git/worktrees`` receive the same treatment.

    A worktree whose folder is outside ``writable_roots`` is invisible in the sandbox, so git
    there sees it as prunable: its whole ``.git/worktrees/<name>`` is bound read-only, or
    ``git worktree prune`` would delete the metadata of a worktree alive on the host.
    """
    result: list[tuple[Path, Path, bool]] = [(git_dir, guest_git_dir, False)]

    _ensure_hooks_dir(git_dir)
    for entry in _GIT_PROTECTED_ENTRIES:
        src = git_dir / entry
        if src.exists() and not src.is_symlink():
            result.append((src, guest_git_dir / entry, True))

    result.extend(_collect_worktree_binds(git_dir / "worktrees", guest_git_dir / "worktrees", writable_roots))

    modules_dir = git_dir / "modules"
    if modules_dir.is_dir() and not modules_dir.is_symlink():
        for dirpath, dirnames, _filenames in os.walk(modules_dir, followlinks=False):
            dirnames.sort()
            current = Path(dirpath)
            if (current / "HEAD").is_file():
                rel = current.relative_to(git_dir)
                guest_mod = guest_git_dir / rel
                result.append((current, guest_mod, False))
                for entry in _GIT_PROTECTED_ENTRIES:
                    src = current / entry
                    if src.exists() and not src.is_symlink():
                        result.append((src, guest_mod / entry, True))
                # Only recurse into nested submodules, not into objects/refs/logs.
                dirnames[:] = [d for d in dirnames if d == "modules"]

    return result


def walk_git_entries(root: Path) -> list[Path]:
    """Return the ``.git`` directories and files under ``root``, a folder's own before its subfolders'.

    With them, the folders git takes for a repository without a ``.git`` (a bare one: ``HEAD``,
    ``objects``, ``refs``): started inside one, it reads its config and runs its hooks all the same.
    Symlinks are left out, and neither a repository's git folder nor ``_GIT_SCAN_SKIP_DIRS`` is
    descended into.
    """
    found: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        if "HEAD" in filenames and "objects" in dirnames and "refs" in dirnames:
            found.append(Path(dirpath))
            dirnames[:] = []
            continue
        git_path = Path(dirpath) / ".git"
        if (".git" in dirnames or ".git" in filenames) and not git_path.is_symlink():
            found.append(git_path)
        dirnames[:] = sorted(d for d in dirnames if d != ".git" and d not in _GIT_SCAN_SKIP_DIRS)
    return found


_GIT_SCAN_MAX_AGE: float = 30.0
"""Seconds after which a scan started ahead of time is redone rather than trusted.

Walking the writable folders takes seconds (``~/odev/worktrees`` alone holds about a hundred
thousand folders), so it starts as soon as they are known and runs while the secret scan, the
questions and PostgreSQL take their own time. A repository created between that start and the
launch of the agent would go unprotected: the age bounds that window when a question was left
waiting.
"""

_git_scans: dict[Path, tuple[float, Future[list[Path]]]] = {}
"""The scans started by :func:`prefetch_git_entries`, by root, with when they started."""


def prefetch_git_entries(roots: Iterable[str | Path]) -> None:
    """Start looking for the ``.git`` entries of ``roots`` in the background, one root after another.

    :func:`collect_git_protection_binds` uses the result when it reaches one of these roots; any
    root it was not started for is walked there and then, as before.
    """
    pending: list[tuple[Path, Future[list[Path]]]] = []
    for root in roots:
        path = Path(root).resolve()
        if path in _git_scans or not path.is_dir():
            continue
        future: Future[list[Path]] = Future()
        _git_scans[path] = (time.monotonic(), future)
        pending.append((path, future))

    def scan() -> None:
        for path, future in pending:
            if future.set_running_or_notify_cancel():
                try:
                    future.set_result(walk_git_entries(path))
                except Exception as error:  # noqa: BLE001 - handed to the caller, who walks again
                    future.set_exception(error)

    if pending:
        # A daemon: a run that stops at a question must not wait for the walk to end before exiting.
        threading.Thread(target=scan, name="odev-ai-git-scan", daemon=True).start()


def forget_git_entries(paths: Iterable[str | Path]) -> None:
    """Drop the scans started ahead of time that cover ``paths``, which changed since.

    For a repository odev cloned or replaced after the scan started, such as a skills repository.
    """
    changed = [Path(p).resolve() for p in paths]
    for root in list(_git_scans):
        if any(p == root or p.is_relative_to(root) or root.is_relative_to(p) for p in changed):
            _git_scans.pop(root)[1].cancel()


def _git_entries(root: Path) -> list[Path]:
    """The ``.git`` entries of ``root``: from the scan started ahead of time when still fresh, else walked now."""
    started, future = _git_scans.pop(root, (None, None))
    if future is not None and started is not None and time.monotonic() - started <= _GIT_SCAN_MAX_AGE:
        try:
            return future.result()
        except (Exception, CancelledError) as error:  # noqa: BLE001 - walked again below
            logger.debug(f"The search for repositories under {root} started ahead of time failed: {error}")
    return walk_git_entries(root)


def shared_infrastructure(odev) -> list[Path]:
    """Return the odev folders every sandbox sees besides the folders of the run.

    Shared by every session and used by odev on the host: the sandbox writes there into a
    throwaway layer (read-only where bwrap cannot lay one), never into the folders themselves.
    A folder of the run inside them, such as the worktree of `-V`, stays writable.
    """
    return [
        odev.home_path / "worktrees",
        odev.home_path / "virtualenvs",
        *(repository.path for repository in odoo_repositories(enterprise=True)),
    ]


def worktree_git_dirs(binds: list[tuple[Path, Path, bool, bool]]) -> list[Path]:
    """Return the repositories of the worktrees opened read-write that no read-write bind holds.

    A worktree keeps its commits in its repository's ``.git``: under the shared folders, that
    one is in a throwaway layer, and the commits made in the worktree would be lost with it.
    """
    writable = [src.resolve() for src, _dst, ro, _primary in binds if not ro]
    found: list[Path] = []
    for src, _dst, ro, primary in binds:
        pointer = src / ".git"
        if ro or not primary or not pointer.is_file() or pointer.is_symlink():
            continue
        try:
            gitdir = Path(pointer.read_text().strip().removeprefix("gitdir:").strip())
            gitdir = (src / gitdir).resolve() if not gitdir.is_absolute() else gitdir.resolve()
            common = (gitdir / (gitdir / "commondir").read_text().strip()).resolve()
        except OSError:
            continue
        if common.name == ".git" and common.is_dir() and not any(common.is_relative_to(w) for w in writable):
            found.append(common)
    return list(dict.fromkeys(found))


def collect_git_protection_binds(
    binds: list[tuple[Path, Path, bool, bool]],
) -> list[tuple[Path, Path, bool]]:
    """Recursively find ``.git`` directories and worktree files in writable binds to protect.

    Returns an ordered, deduplicated list of ``(src, dst, ro)`` mounts to layer on top of
    writable workspace binds:

    - For each ``.git`` directory: ``.git`` itself is mounted RW (pinning it as a mountpoint)
      and ``.git/hooks``, ``.git/config``, ``.git/config.worktree`` (plus submodule/worktree
      equivalents) are mounted RO. ``git commit``, ``git checkout``, and ``pre-commit run``
      continue to work normally. The metadata of a worktree living outside every writable
      bind is mounted RO as a whole, so it cannot be pruned from inside the sandbox.
    - For each ``.git`` file (worktree or submodule ``gitdir:`` pointer): the file is mounted RO
      so it cannot be redirected to a forged gitdir inside the workspace.
    """
    result: list[tuple[Path, Path, bool]] = []
    seen_dst: set[Path] = set()
    writable_roots = [src.resolve() for src, _dst, ro, _primary in binds if not ro]

    def add(item: tuple[Path, Path, bool]) -> None:
        if item[1] not in seen_dst:
            seen_dst.add(item[1])
            result.append(item)

    for src, dst, ro, _primary in binds:
        if ro or not src.is_dir() or src.is_symlink():
            continue
        if src.name == ".git":
            # The repository of a worktree of the run, bound on its own (see `worktree_git_dirs`).
            for item in _collect_git_dir_binds(src, dst, writable_roots):
                add(item)
            continue
        for git_path in _git_entries(src):
            guest = dst / git_path.relative_to(src)
            if git_path.is_dir():
                for item in _collect_git_dir_binds(git_path, guest, writable_roots):
                    add(item)
            else:
                add((git_path, guest, True))

    return result


_CONFIG_COPY_SKIP: frozenset[str] = frozenset(
    {
        # Conversations: bound apart, this folder's only (see `get_session_dirs`).
        "projects",
        "session-state",
        # Histories and caches the agent rebuilds: copied, they would only slow the start.
        "backups",
        "cache",
        "debug",
        "downloads",
        "file-history",
        "logs",
        "paste-cache",
        "shell-snapshots",
        "telemetry",
        "todos",
    }
)
"""Names left out at the top of an agent's config folder when it is copied for a session."""

_MAX_LOGIN_SIZE = 1 << 20
"""The largest login file written back to the host: one is a few kilobytes of JSON."""


def copy_config_tree(source: Path, target: Path) -> None:
    """Copy an agent's config folder for a session, links as links, sockets and the like left out."""
    if not source.is_dir() or source.is_symlink():
        return

    def skipped(directory: str, names: list[str]) -> set[str]:
        top = Path(directory) == source
        out = set()
        for name in names:
            mode = os.lstat(Path(directory) / name).st_mode
            if (top and name in _CONFIG_COPY_SKIP) or not (
                stat.S_ISREG(mode) or stat.S_ISDIR(mode) or stat.S_ISLNK(mode)
            ):
                out.add(name)
        return out

    try:
        shutil.copytree(source, target, symlinks=True, ignore=skipped, dirs_exist_ok=True)
    except (shutil.Error, OSError) as e:
        logger.debug(f"Some files of {source} were not copied for the session: {e}")


def _read_login(path: Path) -> bytes | None:
    """Return a login file's bytes: a regular file, not a link, small, holding JSON; else None."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    except OSError:
        return None
    with os.fdopen(fd, "rb") as file:
        info = os.fstat(file.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size > _MAX_LOGIN_SIZE:
            return None
        data = file.read(_MAX_LOGIN_SIZE + 1)
    try:
        json.loads(data)
    except ValueError:
        return None
    return data


PROTECTED_DESK_DIRS_RELATIVE: tuple[str, ...] = (
    ".config/odev-desk",
    ".local/share/com.odoo.odev-desk",
    "Library/Application Support/com.odoo.odev-desk",
    "Library/WebKit/com.odoo.odev-desk",
)


def collect_protected_config_masks(
    binds: list[tuple[Path, Path, bool, bool]],
    host_home: Path,
) -> list[Path]:
    """Return guest paths to mask with a tmpfs whenever a writable bind exposes Odesk's config.

    Prevents a sandboxed agent from modifying Odesk's profiles, extra folders, launchers or
    WebView storage even if a broad parent folder (such as ``~/.config``) was added.
    """
    protected = [(host_home / rel).resolve() for rel in PROTECTED_DESK_DIRS_RELATIVE]
    masked: list[Path] = []
    seen: set[Path] = set()
    for src, dst, ro, _primary in binds:
        if ro:
            continue
        resolved_src = src.resolve()
        for p in protected:
            if resolved_src == p or resolved_src.is_relative_to(p):
                target = dst
            elif p.is_relative_to(resolved_src):
                target = dst / p.relative_to(resolved_src)
            else:
                continue
            if target not in seen:
                seen.add(target)
                masked.append(target)
    return masked


@dataclass
class ExecutionSpec:
    """Backend-agnostic description of a sandboxed execution.

    Backends translate this into their own primitives:
    - bwrap turns binds into --bind/--ro-bind flags;
    - seatbelt turns binds into SBPL allow rules.
    """

    agent_cmd: list[str]
    final_binds: list[tuple[Path, Path, bool, bool]]
    agent_dirs: list[Path]
    """Folders of the home bound read-write: where the agent keeps its conversations."""
    env: dict[str, str]
    secrets: list[tuple[str, str]]
    cwd: str
    playground: Path
    sandbox_tmp: Path
    proxy_dir: Path
    pg_data_dir: Path
    database: str | None = None
    db_user: str | None = None
    pg_process: subprocess.Popen | None = None
    active_venv_path: Path | None = None
    odoo_filestore: Path | None = None
    primary_dirs: list[Path] | None = None
    mcp_servers: dict | None = None
    net: "NetSession | None" = None
    """The proxy the sandbox reaches the internet through; None keeps the host's network."""
    agent_ro_dirs: list[Path] = field(default_factory=list)
    """Folders of the home the agent reads only (instructions, skills)."""
    agent_overlay_dirs: list[Path] = field(default_factory=list)
    """Folders of the home the agent may change in a throwaway layer (caches, toolchains)."""
    overlay_binds: list[Path] = field(default_factory=list)
    """Read-only binds of `final_binds` to give a throwaway layer to where bwrap can."""


class Sandbox(OdevFrameworkMixin, ABC):
    """Common base for AI sandbox backends.

    Subclasses implement `execute()` and `check_support()` to translate an
    `ExecutionSpec` into platform-specific isolation primitives.
    """

    def __init__(
        self,
        cli: str,
        handler,
        model: str = "auto",
        yolo: bool = False,
        headless: bool = False,
    ):
        super().__init__()
        self.cli = cli
        self.handler = handler
        self.model = model
        self.headless = headless
        self.yolo = yolo or headless

    # --- contract ------------------------------------------------------------

    @abstractmethod
    def execute(self, spec: ExecutionSpec) -> bool:
        """Run the agent inside the sandbox using the given spec.

        Must perform cleanup of `spec.playground`, `spec.sandbox_tmp`,
        `spec.proxy_dir`, `spec.pg_data_dir`, and terminate `spec.pg_process`.
        """

    @classmethod
    @abstractmethod
    def check_support(cls) -> tuple[bool, str]:
        """Return (supported, message). Message is shown when not supported."""

    def _platform_note(self) -> str | None:
        """Optional backend-specific note shown alongside the security warning.

        Backends override this to surface platform-specific isolation
        guarantees (or lack thereof) before the user confirms execution.
        Default: no extra note.
        """
        return None

    #: Whether the agent's home is a temporary folder deleted at the end of the run
    #: rather than the user's own. The agent is told so, and what it leaves there is
    #: moved out with :meth:`_rescue_home_files` before the folder goes.
    home_is_temporary: bool = False

    # --- temporary home --------------------------------------------------------

    @staticmethod
    def _snapshot_files(root: Path) -> set[Path]:
        """Return the paths of the files under ``root``, relative to it."""
        return {
            (Path(dirpath) / name).relative_to(root) for dirpath, _, filenames in os.walk(root) for name in filenames
        }

    def _after_session(
        self, spec: "ExecutionSpec", host_home: Path, home_before: set[Path], *, keep_scratch: bool = False
    ) -> None:
        """What every backend does once the agent has ended, each step whatever the others did.

        Turn off what runs commands in the git repositories the agent made, save the logins it
        renewed, keep the files it left in its temporary home, then remove the session's folders.
        """
        self._end_pg(spec)
        try:
            writable = [src for src, _dst, ro, _primary in spec.final_binds if not ro]
            report(aftercare(writable, getattr(self, "_git_protected", set()), walk_git_entries))
        except Exception as e:  # noqa: BLE001 - the cleanup below still has to run
            logger.warning(f"Could not check the git repositories the agent made: {e}")
        try:
            self._write_back_logins(spec.playground, host_home)
        except Exception as e:  # noqa: BLE001 - the cleanup below still has to run
            logger.warning(f"Could not save the renewed login of the agent: {e}")
        try:
            self._rescue_home_files(spec.playground, home_before)
        except Exception as e:  # noqa: BLE001 - a failed rescue must not keep the cleanup below from running
            logger.warning(f"Could not look for files left in the temporary home of the agent: {e}")
        scratch = [] if keep_scratch else [spec.sandbox_tmp]
        self._cleanup_paths([spec.playground, *scratch, spec.proxy_dir, spec.pg_data_dir])

    def _rescue_home_files(self, home: Path, before: set[Path]) -> Path | None:
        """Move the files the agent left in its temporary home to the playground.

        A path that looks permanent, such as ``~/odoo/custom-addons``, is one an agent
        writes to without suspecting that the whole home is deleted when the session
        ends. Each such file is moved to ``<odev home>/playground/recovered-<date>/``
        under the same relative path, so that what the agent made is not lost in silence.

        Not kept: what was there before the agent started (``before``), what is hidden
        at the top of the home (the state of the agent and of its tools, under ``.claude``,
        ``.npm``, ``.config``…), symlinks, and the contents of ``node_modules`` and
        ``__pycache__``, which are rebuilt rather than written.

        :param home: The temporary folder mounted as the agent's home.
        :param before: The files of ``home`` when the agent started, from :meth:`_snapshot_files`.
        :return: The folder the files were moved to, or None if there were none.
        """
        strays: list[Path] = []
        for dirpath, dirnames, filenames in os.walk(home):
            current = Path(dirpath)
            names = filenames
            if current == home:
                dirnames[:] = [d for d in dirnames if not d.startswith(".")]
                names = [f for f in filenames if not f.startswith(".")]
            dirnames[:] = [d for d in dirnames if d not in {"node_modules", "__pycache__"}]
            for name in names:
                path = current / name
                rel = path.relative_to(home)
                if rel not in before and not path.is_symlink() and path.is_file():
                    strays.append(rel)

        if not strays:
            return None

        # A new folder of its own, never one of a name known in advance: the playground can be the
        # working folder of a session, where an agent could have left a link of that name.
        playground = self.odev.home_path / "playground"
        playground.mkdir(parents=True, exist_ok=True)
        target = Path(tempfile.mkdtemp(prefix=f"recovered-{datetime.now():%Y%m%d-%H%M%S}-", dir=playground))
        target.chmod(0o755)
        moved: list[Path] = []
        for rel in strays:
            source = home / rel
            # Neither the file nor a folder on its way may be a link: the move would follow it.
            if any(p.is_symlink() for p in (source, *source.parents) if p.is_relative_to(home) and p != home):
                continue
            try:
                (target / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.move(source, target / rel)
                moved.append(rel)
            except OSError as e:
                logger.warning(f"Could not recover {rel} from the temporary home of the agent: {e}")

        if not moved:
            return None

        tops = ", ".join(sorted({rel.parts[0] for rel in moved}))
        logger.warning(
            f"The agent saved {len(moved)} file(s) in its temporary home, which is deleted at the end of "
            f"the session. They were moved to {target} ({tops})."
        )
        return target

    # --- shared helpers ------------------------------------------------------

    @staticmethod
    def _group_infra_items(items: list[tuple[Path, str]]) -> list[tuple[str, str]]:
        """Sort and group infra paths by parent+mode for a compact display.

        Paths that share the same parent directory *and* the same access mode
        are collapsed into a single line:

            /some/parent/{child_a, child_b} (RO)

        Singletons are shown as-is. The final list is sorted alphabetically.
        """
        home = str(Path.home().resolve())

        groups: dict[tuple[str, str], list[str]] = defaultdict(list)
        for path, mode in items:
            parent_str = str(path.parent.resolve())
            if parent_str == home:
                parent_str = "~"
            elif parent_str.startswith(home + "/"):
                parent_str = "~" + parent_str[len(home) :]

            groups[(parent_str, mode)].append(path.name)

        result: list[tuple[str, str]] = []
        for (parent, mode), names in groups.items():
            names_sorted = sorted(names)
            if len(names_sorted) == 1:
                path_str = f"{parent}/{names_sorted[0]}"
            else:
                path_str = f"{parent}/{{{', '.join(names_sorted)}}}"
            result.append((path_str, mode))

        return sorted(result, key=lambda x: x[0])

    def _display_sandbox_warning(  # noqa: PLR0912,PLR0913,PLR0915 - sequential bind-mount assembly, splitting it would obscure the security logic
        self,
        binds: list[tuple[Path, Path, bool, bool]],
        agent_dirs: list[Path],
        agent_ro_dirs: list[Path] | None = None,
        agent_overlay_dirs: list[Path] | None = None,
        overlay_binds: list[Path] | None = None,
        database: str | None = None,
        db_user: str | None = None,
        ephemeral_pg: bool = True,
        active_venv_path: Path | None = None,
        odoo_filestore: Path | None = None,
        primary_dirs: list[Path] | None = None,
        mcp_servers: dict | None = None,
    ) -> bool:
        """Display a warning message about the sandbox access and security risks."""
        if self.headless:
            return True

        console.rule(string.stylize("AI SANDBOX SECURITY WARNING", "bold color.red"), style="color.red")

        console.print(
            f"\n{string.stylize('WARNING:', 'bold color.yellow')} You are running an AI agent in a sandboxed environment."
        )
        console.print("The agent can read/write files and access the database within this sandbox.")

        if note := self._platform_note():
            console.print(f"{string.stylize('NOTE:', 'bold color.yellow')} {note}")

        console.print(f"\n{string.stylize('PRIMARY WORKSPACES (Read-Write Access):', 'bold color.cyan')}")
        primary_binds = [b for b in binds if b[3]]
        if primary_dirs:
            # Sort primary binds so that the ones in primary_dirs come first, in their original order
            primary_paths = [p.resolve() for p in primary_dirs]

            def sort_key(b):
                try:
                    return primary_paths.index(b[0])
                except ValueError:
                    return len(primary_paths)

            primary_binds.sort(key=sort_key)

        home = str(Path.home().resolve())

        def clean_path(p: Path) -> str:
            p_str = str(p.resolve())
            if p_str == home:
                return "~"
            if p_str.startswith(home + "/"):
                return "~" + p_str[len(home) :]
            return p_str

        for src, dst, _ro, _primary in primary_binds:
            label = (
                f"{clean_path(src)} {string.stylize(f'-> {clean_path(dst)}', 'bold color.green')}"
                if src != dst
                else clean_path(src)
            )
            console.print(f" • {label}")

        console.print(f"\n{string.stylize('DATABASE ACCESS:', 'bold color.cyan')}")
        if database:
            console.print(f" • Database: {string.stylize(database, 'color.purple')}")
            console.print(f" • User:     {string.stylize(db_user or 'default', 'color.purple')}")
        else:
            console.print(
                f" • {string.stylize('Isolating (Empty ephemeral cluster, no database copied)', 'color.green')}"
            )

        if database and not ephemeral_pg:
            warning = string.stylize("WARNING:", "bold color.red")
            host = string.stylize("HOST", "bold")
            console.print(f"\n{warning} You are granting access to your {host} PostgreSQL cluster.")
            console.print(
                f"The agent will be able to see and potentially access {string.stylize('ALL', 'bold')} your local databases."
            )

        # Build list of infrastructure/reference paths
        infra_items: list[tuple[Path, str]] = []
        mapping_lines: list[tuple[str, str]] = []

        throwaway = {*(agent_overlay_dirs or []), *(overlay_binds or [])}
        infra_items.extend((d, "RW") for d in agent_dirs if d.exists())
        infra_items.extend((d, "RO") for d in agent_ro_dirs or [] if d.exists())
        infra_items.extend((d, "TEMP") for d in agent_overlay_dirs or [] if d.exists())
        if odoo_filestore and odoo_filestore.exists():
            infra_items.append((odoo_filestore, "TEMP"))
        if active_venv_path and active_venv_path.exists():
            infra_items.append((active_venv_path, "RO"))

        for src, dst, ro, primary in binds:
            if not primary:
                mode = "TEMP" if src in throwaway else "RO" if ro else "RW"
                if src == dst:
                    infra_items.append((src, mode))
                else:
                    mapping_lines.append(
                        (f"{clean_path(src)} {string.stylize(f'-> {clean_path(dst)}', 'bold color.green')}", mode)
                    )

        console.print(f"\n{string.stylize('INFRASTRUCTURE & REFERENCE (System/Source/Config):', 'bold color.cyan')}")
        console.print(" (TEMP: the agent's changes there are thrown away when the session ends)")

        # Deduplicate infra_items while preserving order
        seen_items = set()
        unique_infra_items = []
        for path, mode in infra_items:
            key = (path.resolve(), mode)
            if key not in seen_items:
                seen_items.add(key)
                unique_infra_items.append((path, mode))

        # Group and print plain paths
        for path_str, mode in self._group_infra_items(unique_infra_items):
            console.print(f" • {string.stylize(path_str, 'color.purple')} ({mode})")

        # Deduplicate and print mapping lines
        seen_mappings = set()
        for line, mode in sorted(mapping_lines, key=lambda x: x[0]):
            if line not in seen_mappings:
                seen_mappings.add(line)
                console.print(f" • {string.stylize(line, 'color.purple')} ({mode})")

        if mcp_servers:
            console.print(f"\n{string.stylize('MCP SERVERS (Reach Outside The Sandbox):', 'bold color.cyan')}")
            for name, server in mcp_servers.items():
                command = [server.get("command"), *server.get("args", [])]
                target = server.get("url") or shlex.join([str(part) for part in command if part])
                console.print(
                    f" • {string.stylize(name, 'color.purple')}"
                    + (f" ({string.stylize(target, 'color.purple')})" if target else "")
                )

        if not self.yolo and not console.bypass_prompt:
            agent_names = {
                "claude": "Claude",
                "agy": "Agy",
                "copilot": "Copilot",
                "opencode-cli": "OpenCode",
            }
            name = agent_names.get(self.cli, self.cli)

            if self.model and self.model != "auto":
                display_name = f"{name} ({self.model})"
            else:
                display_name = name

            return console.confirm(
                f"Do you want to proceed with the {display_name} AI agent execution?",
                default=True,
            )
        return True

    def _prepare_odev_config(self, playground: Path, host_home: Path) -> None:
        """Create a sandboxed copy of the odev configuration.

        Not the MCP servers of every folder (`ai-mcp.json`, with their URLs and headers: each run
        gets only its own, see `common.mcp`) nor the backups Odesk keeps of odev.cfg.
        """
        config_dir = host_home / ".config" / "odev"
        if config_dir.exists():
            sandbox_config_dir = playground / ".config" / "odev"
            sandbox_config_dir.mkdir(parents=True, exist_ok=True)
            for f in config_dir.glob("*"):
                if f.is_file() and f.name != SERVERS_FILE.name and not f.name.endswith(".bak"):
                    shutil.copy2(f, sandbox_config_dir / f.name)

    def _resolve_sandbox_dirs(self, sandbox_dirs: list[str]) -> list[tuple[Path, Path]]:
        """Parse sandbox_dirs entries into (host, guest) pairs."""
        return [(Path(s).resolve(), Path(s).resolve()) for s in sandbox_dirs]

    def prepare_sandbox_config(
        self,
        sandbox_dirs: list[str],
        extra_bind_dirs: list[str] | None,
        database: str | None,
        version: str | None,
        extra_ro_bind_dirs: list[str] | None = None,
    ) -> dict:
        """Build the flat list of sandbox bindings across the 3 binding categories.

        Public entry point used by `AgentCLI` to assemble an `ExecutionSpec`.
        """

        def bind(src, dst=None, ro=True, primary=False):
            p = Path(src).resolve()
            if not p.exists():
                return None
            return (p, Path(dst) if dst else p, ro, primary)

        effective_sandbox_binds = self._resolve_sandbox_dirs(sandbox_dirs)

        binds = list(
            filter(
                None,
                [
                    # Type B — user workspace (primary, RW)
                    *[bind(host, guest, ro=False, primary=True) for host, guest in effective_sandbox_binds],
                    # Type B — extra dirs provided by the caller (RW, now Primary)
                    *[bind(e, ro=False, primary=True) for e in (extra_bind_dirs or [])],
                    # Type A — extra read-only dirs provided by the caller (reference source,
                    # MCP socket folders...): readable in the sandbox, not a primary workspace
                    # (not shown under PRIMARY WORKSPACES, not passed via --add-dir or trusted).
                    *[bind(e, ro=True, primary=False) for e in (extra_ro_bind_dirs or [])],
                    # Type A — odev infrastructure (parents are mounted before children, no dedup)
                    bind(self.odev.path),
                    bind(self.odev.plugins_path),
                    # Resolve plugin symlink targets so Python can import them inside the sandbox.
                    *[bind(p) for p in self.odev.plugins_path.iterdir() if p.is_symlink()],
                    *[bind(p) for p in shared_infrastructure(self.odev)],
                    bind(self.odev.home_path / "browsers"),
                    bind(sys.prefix),
                ],
            )
        )

        code = {Path(self.odev.path).resolve()} | {
            p.resolve() for p in self.odev.plugins_path.iterdir() if p.is_symlink()
        }
        binds = open_code_inside_workspaces(binds, code)
        binds.extend((git_dir, git_dir, False, False) for git_dir in worktree_git_dirs(binds))

        # Sort binds by destination path length (ascending) to ensure parents are mounted before children.
        # For same length (e.g. same path), we ensure RW (ro=False) comes after RO (ro=True)
        # so that the RW mount wins in bwrap.
        binds.sort(key=lambda b: (len(b[1].parts), not b[2]))

        shared = {p.resolve() for p in shared_infrastructure(self.odev)}
        return {
            "binds": binds,
            "overlay_binds": [src for src, _dst, ro, primary in binds if ro and not primary and src in shared],
            "active_venv_path": self._resolve_active_venv(database, version),
        }

    def _resolve_active_venv(self, database: str | None, version: str | None) -> Path | None:
        """Return the active virtualenv path (used to prepend $PATH), or None."""
        if database:
            db = LocalDatabase(database)
            if db.exists:
                p = Path(db.venv.path).resolve()
                if p.exists():
                    return p
                if not version:
                    version = str(db.version)

        if version:
            p = Path(PythonEnv(str(OdooVersion(version))).path).resolve()
            if p.exists():
                return p

        return None

    def _prepare_agent_config(
        self,
        playground: Path,
        all_candidate_paths: list[str],
        host_home: Path,
    ) -> None:
        """Give the agent a copy of its configuration in its temporary home.

        Never the host's own: hooks, plugins, MCP servers or trusted folders written there
        would run the next time the agent is started outside the sandbox. What the agent
        changes in its copy is thrown away with the home, but a login it renewed (see
        :meth:`_write_back_logins`). Its conversations are bound apart (`get_session_dirs`).
        """
        for rel_dir in self.handler.get_config_dirs():
            copy_config_tree(host_home / rel_dir, playground / rel_dir)
        for rel_file in self.handler.get_config_files():
            source = host_home / rel_file
            if source.is_file() and not source.is_symlink():
                with contextlib.suppress(OSError):
                    shutil.copy2(source, playground / rel_file)
        self._login_copies = {rel: _read_login(playground / rel) for rel in self.handler.get_login_files()}

        trusted_paths = [str(host_home), "/knowledge", str(self.odev.home_path / "worktrees"), "/upgrade"]
        # Plain paths: the former "src:dst" form is gone, and filtering on ":" trusted none of
        # them, so the agent asked to trust the very folder it was started in at every run.
        trusted_paths.extend(d for d in all_candidate_paths if d not in trusted_paths)

        if rel_dir := self.handler.get_agent_config_rel_path():
            target_dir = playground / rel_dir
            target_dir.mkdir(parents=True, exist_ok=True)
            self.handler.inject_trust(target_dir, trusted_paths)
            self.handler.cleanup_junk(target_dir)

    def _write_back_logins(self, playground: Path, host_home: Path) -> None:
        """Save on the host the login files the agent renewed in its copy during the session.

        Only a regular file, read without following links, small and holding JSON, and only
        when it changed during the session: a login renewed meanwhile by another session is
        not overwritten by an older one.
        """
        root = playground.resolve()
        for rel, before in getattr(self, "_login_copies", {}).items():
            copy = playground / rel
            # A folder on the way the agent replaced by a link would point the host elsewhere.
            if not copy.resolve().is_relative_to(root):
                continue
            after = _read_login(copy)
            target = host_home / rel
            if after is None or after == before or target.is_symlink() or not target.parent.is_dir():
                continue
            try:
                fd, temporary = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.")
                with os.fdopen(fd, "wb") as out:
                    out.write(after)
                os.replace(temporary, target)
            except OSError as e:
                logger.warning(f"Could not save the renewed login of the agent to {target}: {e}")

    @staticmethod
    def _cleanup_paths(paths: list[Path]) -> None:
        """Best-effort recursive removal of temp dirs after execution."""
        for path_to_clean in paths:
            with contextlib.suppress(Exception):
                shutil.rmtree(path_to_clean)

    def _end_pg(self, spec: ExecutionSpec) -> None:
        """Stop the ephemeral cluster: the session's database goes with it."""
        self._terminate_pg(spec.pg_process)

    @staticmethod
    def _terminate_pg(pg_process: subprocess.Popen | None) -> None:
        """Best-effort termination of the ephemeral postgres process tree.

        Postgres forks worker backends that survive a plain SIGTERM to the
        leader. The leader is spawned with `start_new_session=True` (see
        `PostgresSandbox._start_ephemeral_postgres`), so we can kill the
        whole tree via `os.killpg`.
        """
        if not pg_process:
            return

        try:
            pgid = os.getpgid(pg_process.pid)
        except (ProcessLookupError, OSError):
            pgid = None

        try:
            if pgid is not None:
                os.killpg(pgid, signal.SIGTERM)
            else:
                pg_process.terminate()
            pg_process.wait(timeout=5)
        except Exception as e:  # noqa: BLE001 - fall through to the SIGKILL ladder below
            logger.debug(f"Could not terminate the postgres process gracefully: {e}")
        else:
            return

        try:
            if pgid is not None:
                os.killpg(pgid, signal.SIGKILL)
            else:
                pg_process.kill()
        except Exception as e:  # noqa: BLE001 - last-resort kill, nothing left to try
            logger.debug(f"Could not kill the postgres process: {e}")
        with contextlib.suppress(Exception):
            pg_process.wait(timeout=2)
