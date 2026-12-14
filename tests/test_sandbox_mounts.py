"""What the host runs or trusts is never writable from the sandbox (audit C3-C5, H1, H14)."""

import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from odev.plugins.odev_plugin_ai.common.sandbox import base, bwrap
from odev.plugins.odev_plugin_ai.common.sandbox.base import ExecutionSpec, Sandbox, worktree_git_dirs
from odev.plugins.odev_plugin_ai.common.sandbox.bwrap import BwrapSandbox


def _spec(tmp_path: Path, **kwargs) -> ExecutionSpec:
    values = {
        "agent_cmd": ["claude"],
        "final_binds": [],
        "agent_dirs": [],
        "env": {},
        "secrets": [],
        "cwd": str(tmp_path),
        "playground": tmp_path / "playground",
        "sandbox_tmp": tmp_path / "tmp",
        "proxy_dir": tmp_path / "pg",
        "pg_data_dir": tmp_path / "pgdata",
    }
    return ExecutionSpec(**{**values, **kwargs})


_TWO = {"--bind", "--bind-try", "--ro-bind", "--ro-bind-try"}
_ONE = {"--overlay-src", "--tmp-overlay", "--tmpfs", "--dir", "--setenv"}


def _mode(cmd: list[str], path: Path) -> str | None:
    """How ``path`` is mounted by ``cmd``: the option of the last mount onto it, as in bwrap."""
    found, i = None, 0
    while i < len(cmd):
        option = cmd[i]
        if option in _TWO:
            if cmd[i + 2] == str(path):
                found = option
            i += 3
        elif option == "--tmp-overlay":
            if cmd[i + 1] == str(path):
                found = "--overlay-src"
            i += 2
        elif option == "--setenv":
            i += 3
        elif option in _ONE:
            i += 2
        else:
            i += 1
    return found


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "home"
    for d in (".cache", ".nvm", ".agents", "skills", ".claude/projects/-w"):
        (home / d).mkdir(parents=True)
    monkeypatch.delenv("PRE_COMMIT_HOME", raising=False)
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    return home


@pytest.mark.parametrize("overlay", [True, False])
def test_home_folders_by_kind(tmp_path: Path, home: Path, monkeypatch: pytest.MonkeyPatch, overlay: bool) -> None:
    monkeypatch.setattr(bwrap, "_can_overlay", lambda d: overlay)
    spec = _spec(
        tmp_path,
        agent_dirs=[home / ".claude/projects/-w"],
        agent_ro_dirs=[home / ".agents", home / "skills"],
        agent_overlay_dirs=[home / ".cache", home / ".nvm"],
    )
    cmd: list[str] = []
    BwrapSandbox.__new__(BwrapSandbox)._apply_final_bindings(cmd, spec, home)

    assert _mode(cmd, home / ".agents") == "--ro-bind"
    assert _mode(cmd, home / "skills") == "--ro-bind"
    assert _mode(cmd, home / ".claude/projects/-w") == "--bind-try"
    if overlay:
        assert _mode(cmd, home / ".nvm") == "--overlay-src"
        assert _mode(cmd, home / ".cache") == "--overlay-src"
    else:
        assert _mode(cmd, home / ".nvm") == "--ro-bind"
        # No layer: the cache is the temporary home's own, empty, never the host's.
        assert _mode(cmd, home / ".cache") is None


@pytest.mark.parametrize("overlay", [True, False])
def test_shared_folders_are_never_written(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, overlay: bool) -> None:
    monkeypatch.setattr(bwrap, "_can_overlay", lambda d: overlay)
    venvs = tmp_path / "odev" / "virtualenvs"
    venvs.mkdir(parents=True)
    spec = _spec(tmp_path, final_binds=[(venvs, venvs, True, False)], overlay_binds=[venvs])
    cmd: list[str] = []
    BwrapSandbox.__new__(BwrapSandbox)._apply_final_bindings(cmd, spec, tmp_path / "home")
    assert _mode(cmd, venvs) == ("--overlay-src" if overlay else "--ro-bind-try")


def test_shared_folders_are_bound_read_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    work, shared, plugins = tmp_path / "work", tmp_path / "odev-home" / "worktrees", tmp_path / "plugins"
    for d in (work, shared, plugins):
        d.mkdir(parents=True)
    sandbox = SimpleNamespace(
        odev=SimpleNamespace(path=tmp_path / "odev", plugins_path=plugins, home_path=tmp_path / "odev-home"),
        _resolve_sandbox_dirs=lambda dirs: [(Path(d).resolve(), Path(d).resolve()) for d in dirs],
        _resolve_active_venv=lambda _db, _v: None,
    )
    monkeypatch.setattr(base, "odoo_repositories", lambda **_kw: [])
    monkeypatch.setattr(base, "shared_infrastructure", lambda odev: [shared])

    config = Sandbox.prepare_sandbox_config(sandbox, [str(work)], None, None, None)
    by_src = {src: ro for src, _dst, ro, _primary in config["binds"]}
    assert by_src[shared.resolve()] is True
    assert config["overlay_binds"] == [shared.resolve()]


def _git(*args: str) -> None:
    subprocess.run(["git", "-c", "user.email=a@b", "-c", "user.name=a", *args], check=True)  # noqa: S603, S607


def test_a_worktree_of_the_run_keeps_its_commits(tmp_path: Path) -> None:
    repo = tmp_path / "odoo"
    _git("init", "-q", str(repo))
    _git("-C", str(repo), "commit", "-q", "--allow-empty", "-m", "x")
    wt = tmp_path / "worktrees" / "18.0"
    _git("-C", str(repo), "worktree", "add", "-q", str(wt))

    binds = [(repo, repo, True, False), (wt, wt, False, True)]
    assert worktree_git_dirs(binds) == [(repo / ".git").resolve()]
    # Already writable through a bind of the run: nothing to add.
    assert worktree_git_dirs([(repo, repo, False, True), (wt, wt, False, True)]) == []

    protected = base.collect_git_protection_binds([(repo / ".git", repo / ".git", False, False)])
    assert (repo / ".git" / "hooks", repo / ".git" / "hooks", True) in protected
    assert (repo / ".git" / "config", repo / ".git" / "config", True) in protected


def test_the_filestore_is_never_the_live_one(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    filestore = tmp_path / "filestore" / "demo"
    filestore.mkdir(parents=True)
    for overlay, expected in ((True, "--overlay-src"), (False, "--ro-bind")):
        monkeypatch.setattr(bwrap, "_can_overlay", lambda d, overlay=overlay: overlay)
        monkeypatch.setattr(BwrapSandbox, "odev", None)
        sandbox = BwrapSandbox.__new__(BwrapSandbox)
        monkeypatch.setattr(
            bwrap, "Chrome", lambda odev: SimpleNamespace(provision=lambda: None, get_wrapper=lambda **k: None)
        )
        cmd: list[str] = []
        sandbox._add_system_binds(cmd, tmp_path / "home", tmp_path / "tmp", str(tmp_path), filestore)
        assert _mode(cmd, filestore) == expected


@pytest.mark.parametrize("filtered", [True, False])
def test_the_resolver_socket_is_never_bound(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, filtered: bool) -> None:
    """systemd-resolved's socket answers lookups whatever the network: a way out (audit H9)."""
    monkeypatch.setattr(BwrapSandbox, "odev", None)
    monkeypatch.setattr(
        bwrap, "Chrome", lambda odev: SimpleNamespace(provision=lambda: None, get_wrapper=lambda **k: None)
    )
    cmd: list[str] = []
    BwrapSandbox.__new__(BwrapSandbox)._add_system_binds(
        cmd, tmp_path / "home", tmp_path / "tmp", str(tmp_path), None, filtered=filtered
    )
    assert "/run/systemd/resolve" not in cmd
    assert not any("stub-resolv" in a and cmd[i - 1] == "--symlink" for i, a in enumerate(cmd))
    if filtered or not Path("/etc/resolv.conf").resolve().is_file():
        assert "/etc/resolv.conf" not in cmd
    else:
        assert _mode(cmd, Path("/etc/resolv.conf")) == "--ro-bind"
