"""The macOS profile denies files and network by default (audit C1).

It cannot run here: these check the rules it is made of. It stays refused until it has been
tried on a Mac (`test_sandbox_macos_refused`).
"""

from pathlib import Path
from types import SimpleNamespace

from odev.plugins.odev_plugin_ai.common.sandbox.base import ExecutionSpec
from odev.plugins.odev_plugin_ai.common.sandbox.seatbelt import SeatbeltSandbox


def _spec(tmp_path: Path, **kwargs) -> ExecutionSpec:
    home = tmp_path / "home"
    work = tmp_path / "work"
    values = {
        "agent_cmd": ["/bin/true"],
        "final_binds": [(work, work, False, True), (tmp_path / "ref", tmp_path / "ref", True, False)],
        "agent_dirs": [home / ".claude/projects/-work"],
        "agent_ro_dirs": [home / ".agents"],
        "agent_overlay_dirs": [home / ".cache", home / ".nvm"],
        "env": {},
        "secrets": [],
        "cwd": str(work),
        "playground": tmp_path / "playground",
        "sandbox_tmp": tmp_path / "tmp",
        "proxy_dir": tmp_path / "pg",
        "pg_data_dir": tmp_path / "pgdata",
    }
    return ExecutionSpec(**{**values, **kwargs})


def _rules(profile: str, kind: str) -> set[str]:
    """The paths a profile gives to ``kind`` (``read``, ``write``, ``deny``)."""
    prefix = {
        "read": "(allow file-read* (subpath ",
        "write": "(allow file-read* file-write* (subpath ",
        "deny": "(deny file-read* file-write* (subpath ",
    }[kind]
    return {line[len(prefix) + 1 : -3] for line in profile.splitlines() if line.startswith(prefix)}


def _profile(tmp_path: Path, **kwargs) -> str:
    home = tmp_path / "home"
    return SeatbeltSandbox.__new__(SeatbeltSandbox)._build_profile(_spec(tmp_path, **kwargs), home)


def test_files_are_denied_unless_listed(tmp_path: Path) -> None:
    profile = _profile(tmp_path)
    lines = profile.splitlines()
    assert lines.index("(deny file-read* file-write*)") < lines.index("(allow file-read-metadata)")
    assert str(tmp_path / "home") not in _rules(profile, "read") | _rules(profile, "write")


def test_the_run_is_writable_and_the_home_tools_only_readable(tmp_path: Path) -> None:
    profile = _profile(tmp_path)
    home = tmp_path / "home"
    write, read = _rules(profile, "write"), _rules(profile, "read")
    assert {str(tmp_path / "work"), str(tmp_path / "playground"), str(home / ".claude/projects/-work")} <= write
    assert {str(tmp_path / "ref"), str(home / ".agents"), str(home / ".nvm"), "/usr"} <= read
    assert not {str(tmp_path / "ref"), str(home / ".agents"), str(home / ".nvm")} & write
    # The cache is the empty one of the temporary home, not the user's.
    assert str(home / ".cache") not in read | write


def test_secrets_are_denied_last(tmp_path: Path) -> None:
    profile = _profile(tmp_path)
    home = tmp_path / "home"
    assert {str(home / ".ssh"), str(home / "Library/Keychains")} <= _rules(profile, "deny")
    last_allow = max(i for i, line in enumerate(profile.splitlines()) if line.startswith("(allow file-"))
    first_deny = min(
        i for i, line in enumerate(profile.splitlines()) if line.startswith("(deny file-read* file-write* (")
    )
    assert first_deny > last_allow


def test_the_network_goes_through_the_proxy_only(tmp_path: Path) -> None:
    assert "network-outbound" not in _profile(tmp_path)
    net = SimpleNamespace(shared_dir=tmp_path / "net")
    profile = _profile(tmp_path, net=net)
    assert "(deny network-outbound)" in profile
    assert '(allow network-outbound (remote ip "localhost:*"))' in profile
    assert str(tmp_path / "net") in _rules(profile, "read")


def test_the_agents_folders_are_linked_into_the_temporary_home(tmp_path: Path) -> None:
    spec = _spec(tmp_path)
    home = tmp_path / "home"
    for d in [*spec.agent_dirs, *spec.agent_ro_dirs, *spec.agent_overlay_dirs]:
        d.mkdir(parents=True)
    (spec.playground / ".agents").mkdir(parents=True)  # already copied: left alone

    SeatbeltSandbox._link_home(spec, home)

    assert (spec.playground / ".claude/projects/-work").resolve() == home / ".claude/projects/-work"
    assert (spec.playground / ".nvm").resolve() == home / ".nvm"
    assert not (spec.playground / ".agents").is_symlink()
    assert not (spec.playground / ".cache").exists()


def test_the_temporary_folder_is_one_the_profile_lets_the_agent_write(tmp_path: Path) -> None:
    spec = _spec(tmp_path)
    spec.sandbox_tmp.mkdir()
    env = SeatbeltSandbox._temp_env(spec)
    assert env["TMPDIR"] == env["CLAUDE_CODE_TMPDIR"] == str(spec.sandbox_tmp / "tmp")
    assert Path(env["TMPDIR"]).is_dir()
    write = _rules(_profile(tmp_path), "write")
    assert any(Path(env["TMPDIR"]).is_relative_to(w) for w in write)


def test_debug_mode_never_traces_the_proxy_password(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("ODEV_AI_SANDBOX_DEBUG", "1")
    proxy = "http://odev:s3cret@127.0.0.1:3128"
    env = {"HTTPS_PROXY": proxy, "https_proxy": proxy, "NO_PROXY": "localhost", "HOME": "/x"}
    plain, secrets = SeatbeltSandbox._split_secret_env(env, [("GH_TOKEN", "t")])
    assert plain == {"NO_PROXY": "localhost", "HOME": "/x"}
    assert dict(secrets) == {"GH_TOKEN": "t", "HTTPS_PROXY": proxy, "https_proxy": proxy}

    sandbox = SeatbeltSandbox.__new__(SeatbeltSandbox)
    tmp_path.joinpath("s").mkdir()
    secrets_file = sandbox._write_secrets(tmp_path / "s", secrets)
    launcher = sandbox._write_launcher(tmp_path / "s", secrets_file, plain, str(tmp_path))
    traced = launcher.read_text().split("{ set +x; }")[0]
    assert "set -x" in traced
    assert "s3cret" not in traced
    assert "s3cret" not in launcher.read_text()
