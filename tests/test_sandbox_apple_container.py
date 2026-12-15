"""The Apple container (Linux microVM) macOS sandbox backend.

Covers what runs without the real `container` CLI nor a Mac: Python/venv-key selection,
mount computation, the launcher script, the database bridge's race-safe startup and its
refusal to ever listen beyond the VM gateway, the image-build offer, and the first-run
backend choice in `common.sandbox`. One test (`test_bridge_relays_to_unix_socket`) opens a
real Unix socket and a real TCP one to check the relay end to end.
"""

import os
import shutil
import socket
import socketserver
import subprocess
import tempfile
import threading
import time
import types
from pathlib import Path

import pytest

from odev.plugins.odev_plugin_ai.common.sandbox import ExecutionSpec, apple_container
from odev.plugins.odev_plugin_ai.common.sandbox.apple_container import AppleContainerSandbox


class _CountingBridge:
    """A fake bridge whose `start()` fails a fixed number of times before succeeding."""

    def __init__(self, fail_times: int, address: tuple[str, int] = ("127.0.0.1", 5555)) -> None:
        self.fail_times = fail_times
        self.address = address
        self.calls = 0

    def start(self) -> tuple[str, int]:
        self.calls += 1
        if self.calls <= self.fail_times:
            raise RuntimeError(f"attempt {self.calls}: gateway not up yet")
        return self.address


class _NeverBridge:
    """A fake bridge whose `start()` always fails, recording every attempt."""

    def __init__(self) -> None:
        self.calls = 0

    def start(self) -> tuple[str, int]:
        self.calls += 1
        raise RuntimeError("gateway never comes up")


@pytest.fixture
def sandbox() -> AppleContainerSandbox:
    return AppleContainerSandbox(cli="claude", handler=None)


def _spec(**kwargs: object) -> types.SimpleNamespace:
    defaults = {"final_binds": [], "primary_dirs": [], "agent_dirs": [], "odoo_filestore": None, "database": None}
    return types.SimpleNamespace(**{**defaults, **kwargs})


# --- Python version & venv key -----------------------------------------------------------


def _odoo_root(path: Path, major: int, requirements: str = "lxml\n") -> Path:
    (path / "odoo").mkdir(parents=True)
    (path / "odoo" / "release.py").write_text(f"version_info = ({major}, 0, 0, FINAL, 0)\n")
    (path / "requirements.txt").write_text(requirements)
    return path


@pytest.mark.parametrize(("major", "python"), [(15, "3.10"), (16, "3.10"), (17, "3.12"), (19, "3.12")])
def test_python_version_follows_odoo_version(sandbox, tmp_path, major, python):
    root = _odoo_root(tmp_path / "odoo", major)
    spec = _spec(final_binds=[(root, Path("/workspace/odoo"), True, False)])

    environments = sandbox._agent_environments(spec, python)

    assert sandbox._detect_python_version(spec) == python
    assert next(iter(environments.values())) == [Path("/workspace/odoo/requirements.txt")]


@pytest.mark.parametrize(("release", "python"), [("'saas~16', 4", "3.10"), ("'saas~18', 2", "3.12"), ("20, 1", "3.12")])
def test_python_version_of_an_intermediate_odoo_version(sandbox, tmp_path, release, python):
    root = _odoo_root(tmp_path / "odoo", 17)
    (root / "odoo" / "release.py").write_text(f"version_info = ({release}, 0, FINAL, 0, '')\n")

    assert sandbox._detect_python_version(_spec(final_binds=[(root, root, True, False)])) == python


def test_the_worktree_of_the_session_wins_over_the_main_clone(sandbox, tmp_path):
    main = _odoo_root(tmp_path / "repositories" / "odoo", 20, "master\n")
    version = tmp_path / "worktrees" / "16.0"
    _odoo_root(version / "odoo", 16, "old\n")
    spec = _spec(final_binds=[(main, main, False, False), (version, version, False, True)], primary_dirs=[version])

    assert sandbox._detect_python_version(spec) == "3.10"
    environments = sandbox._agent_environments(spec, "3.10")
    assert next(iter(environments.values())) == [version / "odoo" / "requirements.txt"]


@pytest.mark.parametrize(("version", "expected"), [("16.0", "worktrees/16.0/odoo"), ("15.0", "main"), (None, "main")])
def test_the_version_of_the_database_picks_the_odoo_source(  # noqa: PLR0913 - fixtures
    sandbox, tmp_path, monkeypatch, version, expected
):
    main = _odoo_root(tmp_path / "main", 20)
    worktrees = tmp_path / "worktrees"
    _odoo_root(worktrees / "16.0" / "odoo", 16)
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setattr(type(sandbox), "odev", types.SimpleNamespace(worktrees_path=worktrees))
    database = types.SimpleNamespace(exists=version is not None, version=version)
    monkeypatch.setattr(apple_container, "LocalDatabase", lambda _name: database)
    binds = [(main, main, False, False), (worktrees, worktrees, False, False), (project, project, False, True)]
    spec = _spec(final_binds=binds, primary_dirs=[project], database="demo")

    assert sandbox._find_odoo_root(spec)[0] == tmp_path / expected


def test_environments_go_from_the_most_complete_to_a_bare_one(sandbox, tmp_path):
    odoo = _odoo_root(tmp_path / "odoo", 17)
    project = tmp_path / "project"
    project.mkdir()
    (project / "requirements.txt").write_text("requests==1\n")
    binds = [(odoo, odoo, False, False), (project, project, False, True)]
    spec = _spec(final_binds=binds, primary_dirs=[project])

    odoo_file, project_file = odoo / "requirements.txt", project / "requirements.txt"
    environments = sandbox._agent_environments(spec, "3.12")
    assert list(environments.values()) == [[odoo_file, project_file], [odoo_file], []]
    # Without a project, the environment of Odoo is the same one: it is not built twice.
    alone = sandbox._agent_environments(_spec(final_binds=binds[:1]), "3.12")
    assert list(alone) == list(environments)[1:]


def test_venv_key_depends_on_python_and_requirements(sandbox, tmp_path):
    root = _odoo_root(tmp_path / "odoo", 17)
    spec = _spec(final_binds=[(root, Path("/w/odoo"), True, False)])

    def key(python_version: str) -> str:
        return next(iter(sandbox._agent_environments(spec, python_version)))

    before = key("3.12")
    assert before == key("3.12")
    assert before != key("3.10")
    (root / "requirements.txt").write_text("lxml\npsycopg2\n")
    assert before != key("3.12")


def test_odev_cli_repo_is_excluded(sandbox, tmp_path):
    cli = tmp_path / "odev"
    (cli / "odev").mkdir(parents=True)
    (cli / "main.py").write_text("")
    (cli / "odev" / "__init__.py").write_text("")
    (cli / "requirements.txt").write_text("jinja2>=3.1.5\n")
    spec = _spec(final_binds=[(cli, Path("/w/odev"), True, True)], primary_dirs=[cli])

    assert sandbox._get_target_roots(spec) == []


# --- launcher script ---------------------------------------------------------------------


def test_launcher_is_valid_bash_and_marks_ready_venv(sandbox, tmp_path):
    launcher = sandbox._write_launcher(
        tmp_path, tmp_path / "secrets.env", [], {"A": "it's", "PATH": "/mac"}, "/workspace", "3.12", {"py3.12-abc": []}
    )
    text = launcher.read_text()

    subprocess.run(["bash", "-n", str(launcher)], check=True)  # noqa: S603, S607 - a fixed, trusted command
    assert ".odev-ready" in text
    assert text.index("touch") < text.index("secrets.env")
    assert "export PATH='/mac'" not in text
    assert "export A='it'\"'\"'s'" in text


def test_launcher_sources_the_bridge_file_before_exec(sandbox, tmp_path):
    env_file = tmp_path / "pg-bridge.env"
    launcher = sandbox._write_launcher(tmp_path, None, [], {}, str(tmp_path), "3.12", {"py3.12-abc": []}, env_file)
    text = launcher.read_text()

    subprocess.run(["bash", "-n", str(launcher)], check=True)  # noqa: S603, S607 - a fixed, trusted command
    assert str(env_file) in text
    # Sourced late enough to override any earlier, now-stale PGHOST/PGPORT from spec.env.
    assert text.index(str(env_file)) < text.index('exec "$@"')


def test_launcher_has_no_bridge_wait_without_ephemeral_postgres(sandbox, tmp_path):
    launcher = sandbox._write_launcher(tmp_path, None, [], {}, str(tmp_path), "3.12", {"py3.12-abc": []})
    text = launcher.read_text()

    assert "pg-bridge.env" not in text
    assert "database bridge never came up" not in text


def test_bridge_wait_lines_source_the_file_once_it_appears(sandbox, tmp_path, monkeypatch):
    monkeypatch.setattr(apple_container, "BRIDGE_READY_TIMEOUT", 2)
    monkeypatch.setattr(apple_container, "BRIDGE_RETRY_INTERVAL", 0.05)
    env_file = tmp_path / "pg-bridge.env"
    script = tmp_path / "wait.sh"
    script.write_text(
        "#!/bin/bash\nset -e\n"
        + "\n".join(sandbox._bridge_wait_lines(env_file))
        + '\nprintf "%s:%s" "$PGHOST" "$PGPORT"\n'
    )
    script.chmod(0o700)

    def write_later():
        time.sleep(0.2)
        env_file.write_text("export PGHOST='10.0.0.9'\nexport PGPORT='4321'\n")

    threading.Thread(target=write_later, daemon=True).start()
    cmd = ["bash", str(script)]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=10, check=False)  # noqa: S603 - a fixed, trusted command

    assert result.returncode == 0
    assert result.stdout == "10.0.0.9:4321"


def test_bridge_wait_lines_abort_clearly_if_the_file_never_appears(sandbox, tmp_path, monkeypatch):
    monkeypatch.setattr(apple_container, "BRIDGE_READY_TIMEOUT", 0.1)
    monkeypatch.setattr(apple_container, "BRIDGE_RETRY_INTERVAL", 0.02)
    env_file = tmp_path / "pg-bridge.env"  # never written
    script = tmp_path / "wait.sh"
    script.write_text("#!/bin/bash\nset -e\n" + "\n".join(sandbox._bridge_wait_lines(env_file)) + "\n")
    script.chmod(0o700)

    cmd = ["bash", str(script)]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=10, check=False)  # noqa: S603 - a fixed, trusted command

    assert result.returncode != 0
    assert "database bridge never came up" in result.stderr


# --- the database bridge races `container run` instead of needing the gateway up front ---


def test_bridge_relays_to_unix_socket():
    # A short-lived directory of our own, not pytest's tmp_path: on macOS, that one nests deep
    # enough under /private/var/folders/.../pytest-of-<user>/pytest-<n>/<test-id>/ to overflow a
    # Unix socket path (108 bytes), which production code never hits since PostgresSandbox makes
    # proxy_dir the same shallow way this does.
    proxy = Path(tempfile.mkdtemp(prefix="odev-ai-test-pg-"))
    path = proxy / ".s.PGSQL.5432"

    class Echo(socketserver.BaseRequestHandler):
        def handle(self):
            self.request.sendall(self.request.recv(1024).upper())

    unix_server = socketserver.UnixStreamServer(str(path), Echo)
    threading.Thread(target=unix_server.serve_forever, daemon=True).start()
    bridge = apple_container._UnixSocketTCPBridge(proxy, host="127.0.0.1")
    try:
        host, port = bridge.start()
        with socket.create_connection((host, port), timeout=5) as client:
            client.sendall(b"hello")
            assert client.recv(1024) == b"HELLO"
    finally:
        bridge.stop()
        unix_server.shutdown()
        unix_server.server_close()
        shutil.rmtree(proxy, ignore_errors=True)


def test_bridge_never_falls_back_to_a_wider_address(tmp_path):
    bridge = apple_container._UnixSocketTCPBridge(tmp_path, host="192.0.2.1")  # TEST-NET-1, not ours
    with pytest.raises(RuntimeError, match=r"192\.0\.2\.1"):
        bridge.start()


def test_bridge_retry_succeeds_once_the_gateway_is_up(monkeypatch):
    monkeypatch.setattr(apple_container, "BRIDGE_RETRY_INTERVAL", 0.01)
    bridge = _CountingBridge(fail_times=3)

    assert apple_container._start_bridge_with_retry(bridge, threading.Event()) == bridge.address
    assert bridge.calls == bridge.fail_times + 1


def test_bridge_retry_reports_a_long_failure_once_but_goes_on(monkeypatch, caplog):
    monkeypatch.setattr(apple_container, "BRIDGE_RETRY_INTERVAL", 0.01)
    bridge = _CountingBridge(fail_times=5)

    assert apple_container._start_bridge_with_retry(bridge, threading.Event(), report_after=0) == bridge.address
    assert caplog.text.count("still not up") == 1


def test_bridge_retry_stops_as_soon_as_cancelled(caplog):
    bridge = _NeverBridge()
    cancelled = threading.Event()
    cancelled.set()

    assert apple_container._start_bridge_with_retry(bridge, cancelled) is None
    assert bridge.calls == 1
    assert not caplog.text


def test_bridge_worker_publishes_the_address_once_bound(tmp_path):
    bridge = _CountingBridge(fail_times=0)
    env_file = tmp_path / "pg-bridge.env"

    apple_container._bridge_worker(bridge, env_file, threading.Event())

    text = env_file.read_text()
    assert "export PGHOST=127.0.0.1" in text
    assert "export PGPORT=5555" in text


def test_bridge_worker_stops_the_bridge_instead_of_publishing_when_cancelled(tmp_path):
    bridge = _CountingBridge(fail_times=0)
    stopped = []
    bridge.stop = lambda: stopped.append(True)
    env_file = tmp_path / "pg-bridge.env"
    cancelled = threading.Event()
    cancelled.set()

    apple_container._bridge_worker(bridge, env_file, cancelled)

    assert not env_file.exists()
    assert stopped == [True]


def test_bridge_worker_publishes_nothing_when_the_run_ends_first(tmp_path):
    env_file = tmp_path / "pg-bridge.env"
    cancelled = threading.Event()
    cancelled.set()

    apple_container._bridge_worker(_NeverBridge(), env_file, cancelled)

    assert not env_file.exists()


# --- mounts --------------------------------------------------------------------------------


def test_volumes_skip_home_even_through_a_symlink(sandbox, tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    link = tmp_path / "link-to-home"
    link.symlink_to(home)
    work = tmp_path / "work"
    work.mkdir()
    spec = _spec(
        sandbox_tmp=tmp_path / "tmp",
        playground=tmp_path / "pg",
        final_binds=[(link, link, True, False), (work, work, False, False)],
    )
    spec.sandbox_tmp.mkdir()
    spec.playground.mkdir()

    mounted = " ".join(sandbox._collect_volume_args(spec, home.resolve()))

    assert f"{home.resolve()}:" not in mounted.replace(f"{home.resolve()}/.cache", "")
    assert f"{work}:{work}" in mounted


def test_conflicting_mounts_keep_first_source(sandbox, tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    target = Path("/workspace/x")
    spec = _spec(
        sandbox_tmp=tmp_path / "t",
        playground=tmp_path / "p",
        final_binds=[(a, target, True, False), (b, target, False, False)],
    )
    spec.sandbox_tmp.mkdir()
    spec.playground.mkdir()

    args = sandbox._collect_volume_args(spec, tmp_path / "home")

    assert f"{a}:/workspace/x:ro" in args
    assert not any(str(b) in arg for arg in args)


def test_only_working_folders_are_trusted(sandbox, tmp_path):
    work, ref, other = tmp_path / "work", tmp_path / "ref", tmp_path / "infra"
    for path in (work, ref, other):
        path.mkdir()
    spec = _spec(final_binds=[(work, work, False, True), (ref, ref, True, True), (other, other, True, False)])

    assert sandbox._trusted_dirs(spec, tmp_path / "home") == [str(work), str(ref)]


def test_trust_skips_home_through_a_symlink(sandbox, tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    link = tmp_path / "link"
    link.symlink_to(home)
    spec = _spec(final_binds=[(link, link, False, True)])

    assert sandbox._trusted_dirs(spec, home.resolve()) == []


def test_odoo_filestore_is_mounted_read_write(sandbox, tmp_path):
    home = tmp_path / "home"
    filestore = home / ".local" / "share" / "Odoo"
    filestore.mkdir(parents=True)
    for name in ("t", "p"):
        (tmp_path / name).mkdir()
    spec = _spec(sandbox_tmp=tmp_path / "t", playground=tmp_path / "p", odoo_filestore=filestore)

    args = sandbox._collect_volume_args(spec, home.resolve())

    assert f"{filestore.resolve()}:{filestore}" in args


def test_the_uv_cache_of_the_host_is_not_mounted(sandbox, tmp_path):
    home = tmp_path / "home"
    (home / ".cache" / "uv").mkdir(parents=True)
    for name in ("t", "p"):
        (tmp_path / name).mkdir()
    spec = _spec(sandbox_tmp=tmp_path / "t", playground=tmp_path / "p")

    args = sandbox._collect_volume_args(spec, home.resolve())

    cache = home.resolve() / ".cache" / "odev" / "sandbox-uv"
    assert f"{cache}:{cache}" in args
    assert not any(f"{home.resolve()}/.cache/uv" in arg for arg in args)


def test_missing_odoo_filestore_is_not_mounted(sandbox, tmp_path):
    for name in ("t", "p"):
        (tmp_path / name).mkdir()
    spec = _spec(sandbox_tmp=tmp_path / "t", playground=tmp_path / "p", odoo_filestore=tmp_path / "absent")

    args = sandbox._collect_volume_args(spec, tmp_path / "home")

    assert not any("absent" in arg for arg in args)


def test_agent_is_told_its_home_is_temporary(sandbox):
    assert sandbox.home_is_temporary is True


def test_host_only_folders_are_not_shared_with_the_vm(sandbox, tmp_path, monkeypatch):
    home = tmp_path / "home"
    venvs, clone = home / "odev" / "virtualenvs", home / "repositories" / "skills"
    monkeypatch.setattr(apple_container, "skills_clone_path", lambda _odev: clone)
    monkeypatch.setattr(type(sandbox), "odev", types.SimpleNamespace(venvs_path=venvs))
    work = home / "work"
    spec = _execution_spec(
        tmp_path,
        agent_dirs=[home / ".cache", home / ".nvm", home / ".claude", clone],
        final_binds=[(venvs, venvs, False, False), (work, work, False, True)],
    )

    shared = sandbox._without_host_only_mounts(spec, home)

    assert shared.agent_dirs == [home / ".claude"]
    assert shared.final_binds == [(work, work, False, True)]


def _execution_spec(tmp_path: Path, **kwargs: object) -> ExecutionSpec:
    paths = {name: tmp_path / name for name in ("playground", "sandbox_tmp", "proxy_dir", "pg_data_dir")}
    for path in paths.values():
        path.mkdir(exist_ok=True)
    values = {"agent_cmd": ["claude"], "final_binds": [], "agent_dirs": [], "agent_files": [], "env": {}}
    return ExecutionSpec(**{**values, "secrets": [], "cwd": str(tmp_path), **paths, **kwargs})


@pytest.mark.parametrize("agent_started", [False, True])
def test_database_is_only_kept_once_the_agent_started(sandbox, tmp_path, monkeypatch, agent_started):
    kept = []
    spec = _execution_spec(tmp_path, pg_process=object(), keep_db=lambda: kept.append(True))

    def confirm(**_kwargs):
        if agent_started:
            (spec.sandbox_tmp / apple_container.AGENT_STARTED_MARKER).touch()
        return False  # stop before `container run`; the marker stands for what its launcher does

    monkeypatch.setattr(apple_container, "find_container_bin", lambda: "/bin/container")
    monkeypatch.setattr(apple_container, "_vm_gateway_ip", lambda _bin: "127.0.0.1")
    monkeypatch.setattr(sandbox, "_without_host_only_mounts", lambda value, _home: value)
    monkeypatch.setattr(sandbox, "_prepare_odev_config", lambda *_args: None)
    monkeypatch.setattr(sandbox, "_prepare_agent_config", lambda *_args: None)
    monkeypatch.setattr(sandbox, "_display_sandbox_warning", confirm)
    monkeypatch.setattr(sandbox, "_terminate_pg", lambda _process: None)

    assert sandbox.execute(spec) is False
    assert kept == ([True] if agent_started else [])


@pytest.mark.parametrize("error", [KeyboardInterrupt(), SystemExit(2), SystemExit(15)])
def test_an_interrupted_run_leaves_no_vm_behind(sandbox, tmp_path, monkeypatch, error):
    """The signal handler of odev raises `SystemExit`, which must still end odev once the VM is gone."""
    removed = []

    def interrupt(_command):
        raise error

    monkeypatch.setattr("odev.common.bash.run", interrupt)
    monkeypatch.setattr(apple_container, "find_container_bin", lambda: "/bin/container")
    monkeypatch.setattr(sandbox, "_without_host_only_mounts", lambda value, _home: value)
    monkeypatch.setattr(sandbox, "_prepare_odev_config", lambda *_args: None)
    monkeypatch.setattr(sandbox, "_prepare_agent_config", lambda *_args: None)
    monkeypatch.setattr(sandbox, "_display_sandbox_warning", lambda **_kwargs: True)
    monkeypatch.setattr(sandbox, "_collect_volume_args", lambda *_args: [])
    monkeypatch.setattr(sandbox, "_stop_container", lambda _bin, name: removed.append(name))

    if isinstance(error, SystemExit):
        with pytest.raises(SystemExit):
            sandbox.execute(_execution_spec(tmp_path))
    else:
        assert sandbox.execute(_execution_spec(tmp_path)) is False

    assert len(removed) == 1


def test_a_vm_that_is_only_stopped_is_deleted_too(sandbox, monkeypatch):
    commands = []
    monkeypatch.setattr(apple_container.subprocess, "run", lambda command, **_kwargs: commands.append(command))

    sandbox._stop_container("container", "odev-ai-1")

    assert commands == [["container", "stop", "odev-ai-1"], ["container", "delete", "--force", "odev-ai-1"]]


def _provision(sandbox, root: Path, monkeypatch, *, meanwhile: str = "") -> None:
    """Run the provisioning lines with a stand-in `uv`, which runs `meanwhile` as it installs."""
    monkeypatch.setattr(apple_container, "CONTAINER_VENVS_ROOT", root)
    uv = root.parent / "bin" / "uv"
    uv.parent.mkdir(exist_ok=True)
    uv.write_text(f'#!/bin/bash\nif [ "$1" = venv ]; then mkdir -p "${{@: -1}}/bin"; else :; {meanwhile}\nfi\n')
    uv.chmod(0o755)
    script = "set -e\n" + "\n".join(sandbox._provision_lines("key", "3.12", "pytest"))
    environment = {"PATH": f"{uv.parent}:{os.environ['PATH']}"}
    subprocess.run(["bash", "-c", script], check=True, env=environment, timeout=10)  # noqa: S603, S607 - a fixed, trusted command


needs_gnu_ln = pytest.mark.skipif(
    subprocess.run(["ln", "--version"], capture_output=True, check=False).returncode != 0,  # noqa: S607 - from PATH
    reason="the launcher runs in Linux, with the GNU `ln` and `mv`",
)


@needs_gnu_ln
def test_an_environment_another_run_finished_first_is_kept(sandbox, tmp_path, monkeypatch):
    root = tmp_path / "venvs"
    (root / "key.first").mkdir(parents=True)
    (root / "key.first" / ".odev-ready").touch()

    _provision(sandbox, root, monkeypatch, meanwhile=f"ln -s key.first {root}/key")

    assert (root / "key").readlink() == Path("key.first")
    assert sorted(path.name for path in root.iterdir()) == ["key", "key.first"]


@needs_gnu_ln
@pytest.mark.parametrize("leftover", ["nothing", "directory", "dangling link"])
def test_an_unfinished_environment_is_replaced(sandbox, tmp_path, monkeypatch, leftover):
    root = tmp_path / "venvs"
    root.mkdir()
    if leftover == "directory":
        (root / "key" / "bin").mkdir(parents=True)
    elif leftover == "dangling link":
        (root / "key").symlink_to("key.gone")

    _provision(sandbox, root, monkeypatch)

    assert (root / "key").is_symlink()
    assert (root / "key" / ".odev-ready").is_file()


def _build_first_possible(sandbox, root: Path, monkeypatch, on_install: str) -> subprocess.CompletedProcess[str]:
    """Run the lines picking an environment with a stand-in `uv`, which runs `on_install` as it installs."""
    monkeypatch.setattr(apple_container, "CONTAINER_VENVS_ROOT", root / "venvs")
    (root / "venvs").mkdir()
    uv = root / "bin" / "uv"
    uv.parent.mkdir()
    uv.write_text(f'#!/bin/bash\nif [ "$1" = venv ]; then mkdir -p "${{@: -1}}/bin"; else :; {on_install}\nfi\n')
    uv.chmod(0o755)
    environments = {"full": [Path("/odoo.txt"), Path("/project.txt")], "odoo": [Path("/odoo.txt")], "bare": []}
    lines = ["set -e", *sandbox._agent_environment_lines("3.12", environments), 'echo "$VIRTUAL_ENV"']
    return subprocess.run(  # noqa: S603 - a fixed, trusted command
        ["bash", "-c", "\n".join(lines)],  # noqa: S607 - from PATH
        capture_output=True,
        text=True,
        check=False,
        env={"PATH": f"{uv.parent}:{os.environ['PATH']}"},
        timeout=10,
        # A process group of its own, for a test to interrupt it as a terminal does.
        start_new_session=True,
    )


@needs_gnu_ln
@pytest.mark.parametrize(
    ("refused", "used"), [("nothing", "full"), ("project.txt", "odoo"), ("odoo.txt", "bare"), ("pytest", None)]
)
def test_requirements_that_cannot_be_installed_are_left_out(  # noqa: PLR0913 - fixtures
    sandbox, tmp_path, monkeypatch, refused, used
):
    result = _build_first_possible(sandbox, tmp_path, monkeypatch, f'case "$*" in *{refused}*) exit 1;; esac')

    environments = list((tmp_path / "venvs").iterdir())
    built = [path.name for path in environments if path.is_symlink()]
    if used is None:
        assert result.returncode == 1
        assert built == []
    else:
        assert result.stdout.strip() == str(tmp_path / "venvs" / used)
        assert built == [used]
    assert ("Could not build" in result.stderr) is (used != "full")
    # A link and its folder: nothing is left of those that failed.
    assert len(environments) == 2 * len(built)


@needs_gnu_ln
def test_ctrl_c_while_building_does_not_go_on_with_the_next_environment(sandbox, tmp_path, monkeypatch):
    # `uv` handles the signal and exits by itself, which looks like any failure.
    result = _build_first_possible(sandbox, tmp_path, monkeypatch, "trap 'exit 2' INT; kill -INT 0; exit 2")

    assert result.returncode != 0
    assert "environment odoo" not in result.stderr
    assert result.stdout == ""


# --- what the agent needs inside the VM -----------------------------------------------------


def test_launcher_drops_root_and_provisions_odev(sandbox, tmp_path):
    launcher = sandbox._write_launcher(
        tmp_path, None, [], {}, str(tmp_path), "3.12", {"py3.12-abc": []}, odev_venv=("odev-abc", [Path("/r.txt")])
    )
    text = launcher.read_text()

    subprocess.run(["bash", "-n", str(launcher)], check=True)  # noqa: S603, S607 - a fixed, trusted command
    assert text.index("setpriv") < text.index("uv venv")
    assert "-r /r.txt" in text
    assert "flock" not in text


def test_agent_home_is_the_playground(sandbox, tmp_path):
    spec = _execution_spec(tmp_path)

    args = sandbox._collect_volume_args(spec, tmp_path / "home")

    assert f"{spec.playground.resolve()}:{tmp_path / 'home'}" in args


def test_files_of_mounted_folders_are_not_copied_over_themselves(sandbox, tmp_path):
    work, home_file = tmp_path / "work", tmp_path / ".gitconfig"
    work.mkdir()
    (work / ".env").write_text("A=1")
    home_file.write_text("[user]")

    staged = sandbox._stage_agent_files(tmp_path, [work / ".env", home_file], [work.resolve()])

    assert [destination for _, destination in staged] == [home_file]


# --- support check & image build offer -----------------------------------------------------


@pytest.mark.parametrize(
    ("status", "starts"),
    [("apiserver is running", False), ("apiserver is not running", True)],
)
def test_stopped_apiserver_is_started(monkeypatch, status, starts):
    calls = []

    def fake_run(_bin, *args, timeout):
        calls.append(args[:2])
        stdout = status if args[0] == "system" and args[1] == "status" else ""
        return subprocess.CompletedProcess(args, 0, stdout=stdout, stderr="")

    monkeypatch.setattr(apple_container, "find_container_bin", lambda: "/bin/container")
    monkeypatch.setattr(apple_container, "_run_container", fake_run)

    error = apple_container._ensure_apiserver("/bin/container")

    assert error is None
    assert (("system", "start") in calls) is starts


class _Run:
    """Record `container` calls and answer `image inspect` as missing until a build ran."""

    def __init__(self, build_returncode=0):
        self.calls = []
        self.built = False
        self.build_returncode = build_returncode

    def inspect(self, _bin, *args, timeout):
        self.calls.append(args[:2])
        return subprocess.CompletedProcess(args, 0 if self.built else 1, stdout="", stderr="")

    def build(self, args, **_):
        self.calls.append(tuple(args[1:2]))
        self.built = self.build_returncode == 0
        return subprocess.CompletedProcess(args, self.build_returncode)


@pytest.fixture
def missing_image(monkeypatch):
    run = _Run()
    monkeypatch.setattr(apple_container, "_run_container", run.inspect)
    monkeypatch.setattr(subprocess, "run", run.build)
    monkeypatch.setattr(apple_container, "_ensure_apiserver", lambda _bin: None)
    monkeypatch.setattr(apple_container, "find_container_bin", lambda: "/bin/container")
    monkeypatch.setattr(apple_container.sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(type(apple_container.console), "bypass_prompt", property(lambda _console: False))
    apple_container._offer_image_build.cache_clear()
    yield run
    apple_container._offer_image_build.cache_clear()


def _answer(monkeypatch, *, answer):
    asked = []
    monkeypatch.setattr(apple_container.console, "confirm", lambda *a, **k: asked.append(a) or answer)
    return asked


def test_missing_image_is_built_when_the_user_agrees(missing_image, monkeypatch):
    _answer(monkeypatch, answer=True)

    supported, _ = apple_container._check_container_support()

    assert supported
    assert ("build",) in missing_image.calls


def test_refusal_is_remembered_and_the_build_command_shown(missing_image, monkeypatch):
    asked = _answer(monkeypatch, answer=False)

    supported, message = apple_container._check_container_support()
    apple_container._check_container_support()

    assert not supported
    assert len(asked) == 1
    assert ("build",) not in missing_image.calls
    assert "container build -t odev-ai-sandbox:latest -f /" in message


def test_image_is_not_offered_without_a_terminal(missing_image, monkeypatch):
    asked = _answer(monkeypatch, answer=True)
    monkeypatch.setattr(apple_container.sys.stdin, "isatty", lambda: False)

    supported, _ = apple_container._check_container_support()

    assert not supported
    assert not asked


def test_failed_build_is_not_retried(missing_image, monkeypatch):
    asked = _answer(monkeypatch, answer=True)
    missing_image.build_returncode = 1

    supported, _ = apple_container._check_container_support()
    apple_container._check_container_support()

    assert not supported
    assert len(asked) == 1


def test_only_the_default_image_counts_as_buildable():
    assert apple_container._is_default_image("odev-ai-sandbox:latest")
    assert not apple_container._is_default_image("my-own-image:1")


# --- the VM gateway ------------------------------------------------------------------------


def _network_inspect(monkeypatch, stdout: str):
    monkeypatch.setattr(
        apple_container,
        "_run_container",
        lambda _bin, *args, timeout: subprocess.CompletedProcess(args, 0, stdout, ""),
    )


def test_vm_gateway_is_read_from_the_default_network(monkeypatch):
    _network_inspect(monkeypatch, '[{"status": {"ipv4Gateway": "192.168.65.1", "ipv4Subnet": "192.168.65.0/24"}}]')

    assert apple_container._vm_gateway_ip("/bin/container") == "192.168.65.1"


def test_vm_gateway_falls_back_when_the_network_cannot_be_read(monkeypatch):
    _network_inspect(monkeypatch, "not json")

    assert apple_container._vm_gateway_ip("/bin/container") == apple_container.VM_GATEWAY_IP


def test_skills_clone_is_mounted_where_the_skill_symlinks_point(sandbox, tmp_path, monkeypatch):
    clone = tmp_path / "repositories" / "odoo-ps" / "ps-ai-skills"
    clone.mkdir(parents=True)
    monkeypatch.setattr(apple_container, "skills_clone_path", lambda _odev: clone)
    spec = _spec(sandbox_tmp=tmp_path / "t", playground=tmp_path / "p")
    spec.sandbox_tmp.mkdir()
    spec.playground.mkdir()

    args = sandbox._collect_volume_args(spec, tmp_path / "home")

    assert f"{clone.resolve()}:{clone.resolve()}:ro" in args
