"""What of the host the sandbox no longer reaches: editors, the display, the pre-commit cache.

An editor's socket (VS Code, Cursor...) drives the editor on the host, which runs what it is told
outside the sandbox. The display gives the clipboard, the screen and the keyboard of the user's
windows. A hook environment of pre-commit's cache runs on the host at the next commit: the sandbox
gets a copy it may change and lose.
"""

from pathlib import Path
from types import SimpleNamespace

import pytest

from odev.plugins.odev_plugin_ai.common.sandbox import bwrap
from odev.plugins.odev_plugin_ai.common.sandbox.base import ExecutionSpec, seed_pre_commit_home
from odev.plugins.odev_plugin_ai.common.sandbox.bwrap import BwrapSandbox
from odev.plugins.odev_plugin_ai.common.sandbox.seatbelt import SeatbeltSandbox


def _bwrap(monkeypatch: pytest.MonkeyPatch, display: str) -> BwrapSandbox:
    odev = SimpleNamespace(config=SimpleNamespace(ai=SimpleNamespace(display=display)))
    monkeypatch.setattr(BwrapSandbox, "odev", odev)
    return BwrapSandbox.__new__(BwrapSandbox)


@pytest.mark.parametrize("display", ["off", "on"])
def test_bwrap_binds_no_editor_and_the_display_only_when_asked(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, display: str
) -> None:
    runtime = tmp_path / "run"
    runtime.mkdir()
    for name in ("vscode-ipc-1.sock", "cursor-1.sock", "wayland-0"):
        (runtime / name).touch()
    real_path = Path

    def fake_path(*args):
        return runtime if args and str(args[0]).startswith("/run/user/") else real_path(*args)

    fake_path.home = real_path.home
    monkeypatch.setattr(bwrap, "Path", fake_path)
    monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-0")
    monkeypatch.setenv("DISPLAY", ":0")
    cmd: list[str] = []

    _bwrap(monkeypatch, display)._add_runtime_binds(cmd)

    assert not [a for a in cmd if "vscode" in a or "cursor" in a]
    assert (str(runtime / "wayland-0") in cmd) is (display == "on")
    assert ("DISPLAY" in cmd) is (display == "on")


def _cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    home = tmp_path / "home"
    cache = home / ".cache" / "pre-commit"
    cache.mkdir(parents=True)
    (cache / "db.db").write_text("repos")
    for name in ("PRE_COMMIT_HOME", "XDG_CACHE_HOME"):
        monkeypatch.delenv(name, raising=False)
    return home, cache


@pytest.mark.parametrize("overlay", [True, False])
def test_bwrap_gives_a_throwaway_pre_commit_cache(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, overlay: bool
) -> None:
    home, cache = _cache(tmp_path, monkeypatch)
    monkeypatch.setattr(bwrap, "_can_overlay", lambda _directory: overlay)
    cmd: list[str] = []

    BwrapSandbox._shield_pre_commit_cache(cmd, [home / ".cache"], home, tmp_path / "tmp")

    if overlay:
        assert cmd == ["--overlay-src", str(cache), "--tmp-overlay", str(cache)]
    else:
        assert cmd[:3] == ["--ro-bind", str(cache), str(cache)]
        assert cmd[cmd.index("PRE_COMMIT_HOME") + 1] == "/tmp/pre-commit"  # noqa: S108 - path inside the sandbox
        assert (tmp_path / "tmp" / "pre-commit" / "db.db").read_text() == "repos"


def test_bwrap_leaves_a_pre_commit_cache_the_sandbox_cannot_write(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    home, _cache_dir = _cache(tmp_path, monkeypatch)
    cmd: list[str] = []

    BwrapSandbox._shield_pre_commit_cache(cmd, [home / ".claude"], home, tmp_path / "tmp")

    assert cmd == []


def test_a_seeded_pre_commit_home_keeps_the_hook_environments(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "db.db").write_text("repos")

    home = seed_pre_commit_home(cache, tmp_path / "seed")

    assert (home / "db.db").read_text() == "repos"
    assert seed_pre_commit_home(tmp_path / "missing", tmp_path / "empty").is_dir()


def test_seatbelt_keeps_the_pre_commit_cache_unwritable(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    home, cache = _cache(tmp_path, monkeypatch)
    sandbox = SeatbeltSandbox.__new__(SeatbeltSandbox)
    spec = ExecutionSpec(
        agent_cmd=["claude"],
        final_binds=[],
        agent_dirs=[home / ".cache"],
        agent_files=[],
        env={},
        secrets=[],
        cwd=str(tmp_path),
        playground=tmp_path / "playground",
        sandbox_tmp=tmp_path / "tmp",
        proxy_dir=tmp_path / "pg",
        pg_data_dir=tmp_path / "pgdata",
    )

    profile = sandbox._build_profile(
        spec=spec, host_home=home, chrome_wrapper=tmp_path / "chrome", secrets_file=None, launcher=tmp_path / "l.sh"
    )

    deny = f'(deny file-write* (subpath "{cache.resolve()}"))'
    allow = f'(allow file-write* (subpath "{(home / ".cache").resolve()}"))'
    assert profile.index(allow) < profile.index(deny)
