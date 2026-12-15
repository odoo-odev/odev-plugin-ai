"""The Apple container (Linux microVM) macOS sandbox backend.

Covers what runs without the real `container` CLI nor a Mac: Python/venv-key selection,
mount computation, the launcher script, the database bridge's race-safe startup and its
refusal to ever listen beyond the VM gateway, the image-build offer, and the first-run
backend choice in `common.sandbox`. One test (`test_bridge_relays_to_unix_socket`) opens a
real Unix socket and a real TCP one to check the relay end to end.
"""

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

from odev.plugins.odev_plugin_ai.common.sandbox import apple_container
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
    defaults = {"final_binds": [], "primary_dirs": [], "agent_dirs": [], "odoo_filestore": None}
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

    version, req_files = sandbox._detect_python_and_requirements(spec)

    assert version == python
    assert req_files == [Path("/workspace/odoo/requirements.txt")]


def test_venv_key_depends_on_python_and_requirements(sandbox, tmp_path):
    root = _odoo_root(tmp_path / "odoo", 17)
    spec = _spec(final_binds=[(root, Path("/w/odoo"), True, False)])

    key = sandbox._compute_venv_key(spec, "3.12")
    assert key == sandbox._compute_venv_key(spec, "3.12")
    assert key != sandbox._compute_venv_key(spec, "3.10")
    (root / "requirements.txt").write_text("lxml\npsycopg2\n")
    assert key != sandbox._compute_venv_key(spec, "3.12")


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
        tmp_path, tmp_path / "secrets.env", [], {"A": "it's", "PATH": "/mac"}, "/workspace", "3.12", "py3.12-abc", []
    )
    text = launcher.read_text()

    subprocess.run(["bash", "-n", str(launcher)], check=True)  # noqa: S603, S607 - a fixed, trusted command
    assert ".odev-ready" in text
    assert text.index("touch") < text.index("secrets.env")
    assert "export PATH='/mac'" not in text
    assert "export A='it'\"'\"'s'" in text


def test_launcher_sources_the_bridge_file_before_exec(sandbox, tmp_path):
    env_file = tmp_path / "pg-bridge.env"
    launcher = sandbox._write_launcher(tmp_path, None, [], {}, str(tmp_path), "3.12", "py3.12-abc", [], env_file)
    text = launcher.read_text()

    subprocess.run(["bash", "-n", str(launcher)], check=True)  # noqa: S603, S607 - a fixed, trusted command
    assert str(env_file) in text
    # Sourced late enough to override any earlier, now-stale PGHOST/PGPORT from spec.env.
    assert text.index(str(env_file)) < text.index('exec "$@"')


def test_launcher_has_no_bridge_wait_without_ephemeral_postgres(sandbox, tmp_path):
    launcher = sandbox._write_launcher(tmp_path, None, [], {}, str(tmp_path), "3.12", "py3.12-abc", [])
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

    assert apple_container._start_bridge_with_retry(bridge, timeout=5) == bridge.address
    assert bridge.calls == bridge.fail_times + 1


def test_bridge_retry_gives_up_after_the_timeout(monkeypatch):
    monkeypatch.setattr(apple_container, "BRIDGE_RETRY_INTERVAL", 0.01)
    bridge = _NeverBridge()

    with pytest.raises(RuntimeError, match="gateway never comes up"):
        apple_container._start_bridge_with_retry(bridge, timeout=0.1)
    assert bridge.calls > 1  # it did retry, not just fail once


def test_bridge_retry_stops_as_soon_as_cancelled():
    bridge = _NeverBridge()
    cancelled = threading.Event()
    cancelled.set()

    with pytest.raises(RuntimeError, match="gateway never comes up"):
        apple_container._start_bridge_with_retry(bridge, timeout=5, cancelled=cancelled)
    assert bridge.calls == 1  # gave up on the first failure, not after the 5s timeout


def test_bridge_worker_publishes_the_address_once_bound(tmp_path):
    bridge = _CountingBridge(fail_times=0)
    env_file = tmp_path / "pg-bridge.env"

    apple_container._bridge_worker(bridge, env_file, threading.Event(), timeout=1)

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

    apple_container._bridge_worker(bridge, env_file, cancelled, timeout=1)

    assert not env_file.exists()
    assert stopped == [True]


def test_bridge_worker_logs_once_the_gateway_never_comes_up(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(apple_container, "BRIDGE_RETRY_INTERVAL", 0.01)
    env_file = tmp_path / "pg-bridge.env"

    with caplog.at_level("ERROR"):
        apple_container._bridge_worker(_NeverBridge(), env_file, threading.Event(), timeout=0.05)

    assert not env_file.exists()
    assert "never came up" in caplog.text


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

    assert str(home) + ":" not in mounted.replace(f"{home}/.cache", "")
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


def test_odoo_filestore_is_mounted_read_write_under_root(sandbox, tmp_path):
    home = tmp_path / "home"
    filestore = home / ".local" / "share" / "Odoo"
    filestore.mkdir(parents=True)
    for name in ("t", "p"):
        (tmp_path / name).mkdir()
    spec = _spec(sandbox_tmp=tmp_path / "t", playground=tmp_path / "p", odoo_filestore=filestore)

    args = sandbox._collect_volume_args(spec, home.resolve())

    assert f"{filestore.resolve()}:/root/.local/share/Odoo" in args


def test_missing_odoo_filestore_is_not_mounted(sandbox, tmp_path):
    for name in ("t", "p"):
        (tmp_path / name).mkdir()
    spec = _spec(sandbox_tmp=tmp_path / "t", playground=tmp_path / "p", odoo_filestore=tmp_path / "absent")

    args = sandbox._collect_volume_args(spec, tmp_path / "home")

    assert not any("absent" in arg for arg in args)


def test_agent_is_told_its_home_is_temporary(sandbox):
    assert sandbox.home_is_temporary is True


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
