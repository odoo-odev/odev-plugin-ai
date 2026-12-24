"""Host configuration the sandbox can read but not change, and namespaces it cannot create.

Git on the host runs the commands its global config names (``core.sshCommand``, ``core.pager``,
aliases…): ``~/.gitconfig`` is readable in the sandbox, never writable. A user namespace created
inside the sandbox would open kernel interfaces behind many privilege escalations: bwrap stops it
where it can.
"""

import subprocess
from pathlib import Path

import pytest

from odev.plugins.odev_plugin_ai.common.sandbox import bwrap
from odev.plugins.odev_plugin_ai.common.sandbox.base import CHROME_QUIET_FLAGS, ExecutionSpec
from odev.plugins.odev_plugin_ai.common.sandbox.bwrap import BwrapSandbox
from odev.plugins.odev_plugin_ai.common.sandbox.seatbelt import SeatbeltSandbox


class _NoChrome:
    def __init__(self, _odev) -> None:
        pass

    def provision(self) -> None:
        return None

    def get_wrapper(self, chrome_bin=None) -> None:
        pass


def _system_binds(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *, disable_userns: bool) -> list[str]:
    monkeypatch.setattr(bwrap, "Chrome", _NoChrome)
    monkeypatch.setattr(bwrap, "_can_disable_userns", lambda: disable_userns)
    monkeypatch.setattr(BwrapSandbox, "odev", None)
    sandbox = BwrapSandbox.__new__(BwrapSandbox)
    sandbox._add_runtime_binds = lambda cmd: None
    cmd: list[str] = []
    sandbox._add_system_binds(cmd, tmp_path / "home", tmp_path / "tmp", str(tmp_path))
    return cmd


def test_bwrap_binds_the_global_git_config_read_only(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    cmd = _system_binds(monkeypatch, tmp_path, disable_userns=False)
    gitconfig = str(tmp_path / "home" / ".gitconfig")

    assert cmd[cmd.index(gitconfig) - 1] == "--ro-bind-try"
    assert [i for i, a in enumerate(cmd) if a == gitconfig] == [cmd.index(gitconfig), cmd.index(gitconfig) + 1]


@pytest.mark.parametrize("supported", [True, False])
def test_bwrap_stops_nested_user_namespaces_where_it_can(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, supported: bool
) -> None:
    cmd = _system_binds(monkeypatch, tmp_path, disable_userns=supported)

    assert ("--disable-userns" in cmd) is supported
    if supported:
        assert cmd.index("--unshare-user") < cmd.index("--disable-userns")


def test_bwrap_chrome_started_directly_stays_quiet(tmp_path: Path) -> None:
    chrome_dir = tmp_path / "chrome-linux64"
    chrome_dir.mkdir()
    real = tmp_path / "real"
    real.mkdir()
    (real / "chrome").write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
    (real / "chrome").chmod(0o755)

    binds = BwrapSandbox._chrome_binds(chrome_dir, tmp_path / "tmp")
    mounts = [tuple(binds[i : i + 3]) for i in range(0, len(binds), 3)]
    launcher = tmp_path / "tmp" / "chrome-launcher"

    # The launcher comes last: mounted before the directory, it would be hidden by it.
    assert mounts == [
        ("--ro-bind", str(chrome_dir), bwrap.CHROME_REAL_GUEST_DIR),
        ("--ro-bind", str(chrome_dir), bwrap.CHROME_GUEST_DIR),
        ("--ro-bind", str(launcher), f"{bwrap.CHROME_GUEST_DIR}/chrome"),
    ]

    launcher.write_text(launcher.read_text().replace(bwrap.CHROME_REAL_GUEST_DIR, str(real)))
    result = subprocess.run([launcher, "--headless", "a b"], capture_output=True, text=True, check=True)  # noqa: S603
    assert result.stdout.splitlines() == [*CHROME_QUIET_FLAGS, "--headless", "a b"]


def test_seatbelt_chrome_wrapper_is_quiet(tmp_path: Path) -> None:
    wrapper = SeatbeltSandbox.__new__(SeatbeltSandbox)._setup_chrome_wrapper(tmp_path)

    assert " ".join(CHROME_QUIET_FLAGS) in wrapper.read_text()


def test_seatbelt_denies_writes_to_the_global_git_config(tmp_path: Path) -> None:
    home = tmp_path / "home"
    sandbox = SeatbeltSandbox.__new__(SeatbeltSandbox)
    sandbox._discover_ide_sockets = list
    spec = ExecutionSpec(
        agent_cmd=["claude"],
        final_binds=[],
        agent_dirs=[home / ".claude"],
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
        spec=spec,
        host_home=home,
        chrome_wrapper=tmp_path / "chrome",
        secrets_file=None,
        launcher=tmp_path / "launcher.sh",
    )

    gitconfig = (home / ".gitconfig").resolve()
    assert f'(deny file-write* (subpath "{gitconfig}"))' in profile
    assert f'(allow file-write* (subpath "{gitconfig}"))' not in profile
