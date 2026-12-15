"""macOS sandbox backend backed by Apple's `container` CLI (Linux microVMs).

Runs the coding agent inside a dedicated Linux ARM64 microVM via
`Virtualization.framework` (`container run --rm`), providing true filesystem,
PID, and network namespace isolation on macOS 26+ Apple Silicon hosts - a
stronger boundary than Seatbelt, which shares the host's filesystem namespace
and can only deny writes, not hide paths.

Multi-Odoo-version support:
- Uses a single base OCI image (`odev-ai-sandbox:latest`) with `uv` preinstalled.
- Detects the Odoo version from the Odoo source the session is about (`odoo/release.py`)
  and hashes its `requirements.txt` (plus any primary project `requirements.txt`,
  excluding the `odev` CLI repository itself so its dependencies do not
  collide with Odoo's pinned packages). Requirements that cannot be installed are left
  out with a warning rather than keep the agent from starting.
- Builds and caches a matching Linux `.venv` under `~/.cache/odev/sandbox-venvs/`
  (mounted at `/opt/odev-venvs`) on first run, then reuses it immediately on
  subsequent runs.

The VM cannot reach the host's PostgreSQL, so the ephemeral database the agent uses is served over a
TCP bridge bound to the VM gateway only (`_UnixSocketTCPBridge` and the helpers around it).
"""

import contextlib
import dataclasses
import functools
import hashlib
import json
import os
import re
import shlex
import shutil
import socket
import socketserver
import stat
import subprocess
import sys
import threading
import time
import uuid
from configparser import ConfigParser
from pathlib import Path
from typing import cast

from odev import common as _common
from odev.common.console import console
from odev.common.databases.local import LocalDatabase
from odev.common.logging import logging

from odev.plugins.odev_plugin_ai.common.skills import skills_clone_path

from .base import ExecutionSpec, Sandbox
from .container_postgres import ContainerPostgresSandbox


logger = logging.getLogger(__name__)

INSTALL_HINT = (
    "`container` CLI not found. Install it on macOS 26+ (Apple Silicon) with:\n"
    "  brew install container && container system start\n"
    "and answer yes when asked to install the default kernel."
)
VM_GATEWAY_IP = "192.168.64.1"
"""Where the VMs reach the host when the network cannot be asked (see `_vm_gateway_ip`)."""
BRIDGE_READY_TIMEOUT = 20.0
"""How long the guest waits for the address of the database bridge, once everything else is ready.

The gateway address the host binds only exists once a container is attached to the network -
usually the very container this bridge serves - so the first attempts, made while that container
is still booting, are expected to fail. The host reports it after that long, but goes on trying
until the run ends: it started counting before the guest did, which first builds its environments.
"""
BRIDGE_RETRY_INTERVAL = 0.2
BRIDGE_JOIN_TIMEOUT = 1
"""Seconds to wait for the bridge worker to notice it was cancelled."""
DEFAULT_POSTGRES_PORT = 5432
QUERY_TIMEOUT = 5
"""Seconds a quick read-only `container` command (status, network inspect) gets before it is taken as hung."""
IMAGE_INSPECT_TIMEOUT = 10
SYSTEM_START_TIMEOUT = 15
BUILDER_STOP_TIMEOUT = 30
CONTAINER_STOP_TIMEOUT = 20
RELAY_CHUNK_SIZE = 64 * 1024
"""How many bytes the database bridge reads from a connection at a time."""
CONTAINER_VENVS_ROOT = Path("/opt/odev-venvs")
ODEV_PYTHON = "3.12"
"""Python version of the environment odev runs in, inside the VM."""
HOST_ONLY_HOME_DIRS = (".cache", ".nvm", ".n", ".asdf")
"""Folders of the home the other backends share with the agent, but not the VM.

They hold macOS programs and the caches of the whole host: of no use to Linux, and what the agent
rewrote there would later run, or be read, on the Mac.
"""
SANDBOX_UV_CACHE = Path(".cache") / "odev" / "sandbox-uv"
"""Cache of `uv` in the VM, relative to the home. Never the host's own: `uv` installs what it unpacked there
without checking it again, so a package the agent altered would later run on the Mac."""
AGENT_STARTED_MARKER = "agent-started"
"""File the launcher leaves in the run's temporary folder once it hands over to the agent."""
LAST_PY310_ODOO_MAJOR = 16
"""Odoo versions up to this major run on `OLD_ODOO_PYTHON`, later ones on `ODOO_PYTHON`."""
OLD_ODOO_PYTHON = "3.10"
ODOO_PYTHON = "3.12"


def _is_default_image(image: str) -> bool:
    """Whether `image` is the plugin's own image (the one its Dockerfile builds), as opposed to a custom one."""
    return image == _common.framework.config.ai_macos.DEFAULT_CONTAINER_IMAGE


def _configured_image() -> str:
    """Return the image to run, as set in `ai_macos.container_image`."""
    return _common.framework.config.ai_macos.container_image


def find_container_bin() -> str | None:
    """Locate Apple's `container` CLI even when launched from a minimal GUI PATH.

    Public (no leading underscore): used by `common.sandbox` to decide whether the Apple
    container backend is even worth offering as a choice, before any of the slower checks
    in `check_support()` run.
    """
    search_path = f"{os.environ.get('PATH', '')}:/opt/homebrew/bin:/usr/local/bin"
    return shutil.which("container", path=search_path)


def _run_container(container_bin: str, *args: str, timeout: int) -> subprocess.CompletedProcess[str]:
    """Run a short-lived `container` subcommand and capture its output."""
    return subprocess.run(  # noqa: S603 - fixed argv
        [container_bin, *args],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def _ensure_apiserver(container_bin: str) -> str | None:
    """Make sure the API server runs, starting it if needed; return an error message on failure."""
    try:
        result = _run_container(container_bin, "system", "status", timeout=QUERY_TIMEOUT)
    except (OSError, subprocess.TimeoutExpired) as error:
        return f"Failed to query `container system status`: {error}"

    # "not running" contains "running": a bare substring test would take a stopped server for a live one.
    output = f"{result.stdout}\n{result.stderr}".lower()
    if result.returncode == 0 and "not running" not in output and "running" in output:
        return None

    try:
        result = _run_container(container_bin, "system", "start", timeout=SYSTEM_START_TIMEOUT)
    except (OSError, subprocess.TimeoutExpired) as error:
        return _apiserver_start_failure(str(error))
    return _apiserver_start_failure(result.stderr.strip()) if result.returncode != 0 else None


def _apiserver_start_failure(details: str) -> str:
    """Build the message shown when the API server is down and could not be started."""
    return (
        "`container-apiserver` is not running and failed to auto-start.\n"
        f"Run `container system start` manually. Details: {details}"
    )


def _vm_gateway_ip(container_bin: str) -> str:
    """Return the host-side address of the VM network, where the VMs reach the host.

    The default network's subnet is not fixed (it differs between machines and `container`
    versions), so it is asked for. Falls back to `VM_GATEWAY_IP` if it cannot be read.
    """
    try:
        result = _run_container(container_bin, "network", "inspect", "default", timeout=QUERY_TIMEOUT)
        return json.loads(result.stdout)[0]["status"]["ipv4Gateway"]
    except (OSError, subprocess.SubprocessError, ValueError, LookupError):
        return VM_GATEWAY_IP


def _dockerfile_path() -> Path:
    """Return the Dockerfile of this plugin, which builds the Apple container sandbox image."""
    return Path(__file__).resolve().parents[2] / "Dockerfile"


def _build_command(container_bin: str, image: str, dockerfile: Path) -> list[str]:
    """Return the `container build` command, with absolute paths so it works from any directory."""
    return [container_bin, "build", "-t", image, "-f", str(dockerfile), str(dockerfile.parent)]


@functools.cache
def _offer_image_build(container_bin: str, image: str) -> bool:
    """Ask whether to build the missing sandbox image now and, if so, build it.

    Only the default image is offered, since it is the one this plugin's Dockerfile makes, and only
    to a person at a terminal. The answer is cached, so that the several support checks of one odev
    run do not ask again after a refusal or a failed build.
    """
    if not _is_default_image(image) or not sys.stdin.isatty() or console.bypass_prompt:
        return False

    build_args = _build_command(container_bin, image, _dockerfile_path())

    if not console.confirm(
        f"The sandbox image `{image}` does not exist yet. Build it now? This takes several minutes.",
        default=True,
    ):
        return False

    try:
        built = subprocess.run(build_args, check=False).returncode == 0  # noqa: S603 - fixed argv
    except (OSError, KeyboardInterrupt) as error:
        logger.error(f"Could not build the sandbox image: {error}")
        built = False
    # The builder VM keeps its memory until stopped.
    with contextlib.suppress(OSError, subprocess.SubprocessError):
        _run_container(build_args[0], "builder", "stop", timeout=BUILDER_STOP_TIMEOUT)

    if not built:
        logger.error("Building the sandbox image failed, see the output above.")
    return built


def _check_container_support() -> tuple[bool, str]:
    """Verify Apple `container` CLI is installed, its API server runs, and the image exists."""
    container_bin = find_container_bin()
    if not container_bin:
        return False, INSTALL_HINT

    if error := _ensure_apiserver(container_bin):
        return False, error

    image = _configured_image()
    try:
        result = _run_container(container_bin, "image", "inspect", image, timeout=IMAGE_INSPECT_TIMEOUT)
    except (OSError, subprocess.TimeoutExpired) as error:
        return False, f"Failed to query `container image inspect {image}`: {error}"

    if result.returncode == 0:
        return True, ""

    if _offer_image_build(container_bin, image):
        return True, ""

    build_args = _build_command(container_bin, image, _dockerfile_path())
    return False, f"Sandbox image `{image}` not found. Build it with:\n  {shlex.join(['container', *build_args[1:]])}"


def _relay_one_direction(source: socket.socket, destination: socket.socket) -> None:
    """Forward everything `source` sends to `destination`, until `source` is closed.

    The agent in the VM cannot use the database's Unix socket on the host, so the host runs a relay:

        agent in the VM  --network-->  relay on the host  --Unix socket-->  PostgreSQL

    A conversation with the database goes both ways (queries in, results out), so the relay needs two
    of these loops running at once, one per direction (see `_BridgeHandler.handle`). On its own, this
    only copies one direction.
    """
    try:
        while data := source.recv(RELAY_CHUNK_SIZE):
            destination.sendall(data)
    except OSError:
        # The other side went away mid-transfer: there is nothing left to forward.
        pass
    finally:
        # Tell `destination` that no more data is coming, without closing the opposite direction,
        # so the reply still in flight can be delivered and the connection ends cleanly.
        with contextlib.suppress(OSError):
            destination.shutdown(socket.SHUT_WR)


class _BridgeServer(socketserver.ThreadingTCPServer):
    """TCP server forwarding every connection to a single Unix socket."""

    daemon_threads = True

    def __init__(self, address: tuple[str, int], unix_socket_path: str) -> None:
        self.unix_socket_path = unix_socket_path
        super().__init__(address, _BridgeHandler)


class _BridgeHandler(socketserver.BaseRequestHandler):
    """Relay one client connection to the Unix socket of the server."""

    def handle(self) -> None:
        """Connect to the Unix socket and relay both directions until each side is closed."""
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as upstream:
            try:
                upstream.connect(cast(_BridgeServer, self.server).unix_socket_path)
            except OSError:
                return

            vm_to_database = threading.Thread(target=_relay_one_direction, args=(self.request, upstream), daemon=True)
            database_to_vm = threading.Thread(target=_relay_one_direction, args=(upstream, self.request), daemon=True)
            vm_to_database.start()
            database_to_vm.start()
            vm_to_database.join()
            database_to_vm.join()


class _UnixSocketTCPBridge:
    """Expose a single host Unix socket directory over an ephemeral TCP port.

    Apple `container` microVMs cannot traverse host Unix domain sockets over
    VirtioFS. This bridge listens on `<VM gateway>:<ephemeral_port>` and
    forwards connections strictly to `.s.PGSQL.<port>` inside `proxy_dir`,
    keeping host PostgreSQL (`5432`) unreachable.
    """

    def __init__(self, proxy_dir: Path, pg_port: int = DEFAULT_POSTGRES_PORT, host: str = VM_GATEWAY_IP) -> None:
        self.unix_socket_path = proxy_dir / f".s.PGSQL.{pg_port}"
        self.host = host
        self.port: int = 0
        self._server: _BridgeServer | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> tuple[str, int]:
        """Listen on the VM gateway and return the `(host, port)` the VM must connect to."""
        # Never fall back to a wider address: the password of the database is no reason to let the
        # whole local network try it, which listening on anything but the VM gateway would do.
        try:
            self._server = _BridgeServer((self.host, 0), str(self.unix_socket_path))
        except OSError as error:
            raise RuntimeError(
                f"Cannot expose the sandbox database on the VM gateway {self.host}: {error}. "
                "Make sure `container system start` is running and that its network uses this gateway."
            ) from error

        self.port = int(self._server.server_address[1])
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self.host, self.port

    def stop(self) -> None:
        """Stop accepting connections and release the port."""
        if self._server is None:
            return
        with contextlib.suppress(OSError):
            self._server.shutdown()
        with contextlib.suppress(OSError):
            self._server.server_close()
        self._server = None


def _start_bridge_with_retry(
    bridge: _UnixSocketTCPBridge, cancelled: threading.Event, report_after: float = BRIDGE_READY_TIMEOUT
) -> tuple[str, int] | None:
    """Retry `bridge.start()` until the VM gateway exists; return None if `cancelled` is set first.

    The very first attempt is expected to fail: nothing has attached to the network yet
    when this is called, since the container that will is the one still being assembled.
    A failure that lasts longer than `report_after` seconds is logged, once.
    """
    report_at = time.monotonic() + report_after
    reported = False
    while True:
        try:
            return bridge.start()
        except RuntimeError as error:
            if not reported and time.monotonic() >= report_at:
                logger.error(f"The sandbox database bridge is still not up: {error}")
                reported = True
        if cancelled.wait(BRIDGE_RETRY_INTERVAL):
            return None


def _bridge_worker(bridge: _UnixSocketTCPBridge, env_file: Path, cancelled: threading.Event) -> None:
    """Bind `bridge` in the background and publish its address for the launcher to pick up.

    Runs concurrently with `container run`, which is what brings up the gateway address in
    the first place (see `_start_bridge_with_retry`). If `cancelled` is set by the time the
    bridge is up, the run has already ended (likely because the guest gave up waiting
    first, or was interrupted); stop it instead of publishing an address nothing will read.
    """
    address = _start_bridge_with_retry(bridge, cancelled)
    if address is None:
        return

    if cancelled.is_set():
        bridge.stop()
        return

    # The launcher sources the file as soon as it exists: give it its name once complete.
    partial_file = env_file.with_name(f"{env_file.name}.partial")
    host, port = address
    partial_file.write_text(f"export PGHOST={shlex.quote(host)}\nexport PGPORT={shlex.quote(str(port))}\n")
    partial_file.replace(env_file)


class AppleContainerSandbox(Sandbox):
    """macOS sandbox backend using Apple's `container` CLI (Linux microVMs)."""

    home_is_temporary = True
    """The VM's home is not kept: what the agent leaves outside the mounted folders is lost at the end of the run."""

    _postgres: ContainerPostgresSandbox | None = None
    """The ephemeral PostgreSQL of the run, which knows the password of the agent."""

    def __init__(self, *args: object, image: str | None = None, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)
        self.image = image or _configured_image()

    @classmethod
    def check_support(cls) -> tuple[bool, str]:
        """Return whether the `container` CLI, its API server and the sandbox image are available."""
        return _check_container_support()

    supported_clis = ("claude", "copilot", "opencode-cli")
    """The agent CLIs the image installs."""

    def create_postgres(self) -> ContainerPostgresSandbox:
        """Return an ephemeral PostgreSQL that gives the agent no way out of the VM."""
        self._postgres = ContainerPostgresSandbox(headless=self.headless)
        return self._postgres

    @staticmethod
    def _write_secrets(sandbox_tmp: Path, secrets: list[tuple[str, str]]) -> Path | None:
        """Write secrets to a 0600 env file inside `sandbox_tmp`, for the launcher to source.

        Keeping them in a file the launcher sources - rather than on the sandbox's argv or in
        its environment - keeps them out of `ps` listings. Returns None, writing nothing, when there
        are no secrets to pass.
        """
        if not secrets:
            return None

        env_file = sandbox_tmp / "secrets.env"
        body_lines = [f"export {key}={shlex.quote(value)}" for key, value in secrets]
        # Create the file as 0600 from the start: write_text() then chmod() would leave a window
        # in which the secrets are readable with the process' default umask.
        env_file.unlink(missing_ok=True)
        file_descriptor = os.open(env_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, stat.S_IRUSR | stat.S_IWUSR)
        with os.fdopen(file_descriptor, "w") as secrets_file:
            secrets_file.write("\n".join(body_lines) + "\n")
        return env_file

    def _platform_note(self) -> str:
        """Tell the user, before the agent starts, what the macOS microVM isolates and what it shares."""
        return (
            "On macOS, the Apple Container backend runs the agent inside an isolated Linux "
            "microVM (Virtualization.framework). Your Keychain, ~/.ssh, ~/.aws and local PostgreSQL "
            "(port 5432) do NOT exist inside the VM, and its home, at the same path as yours, is a "
            "temporary one: only the folders listed below, two caches and the ephemeral test "
            "database are accessible. The caches, "
            f"~/{SANDBOX_UV_CACHE} (downloaded wheels) and ~/.cache/odev/sandbox-venvs (the Python "
            "environments), are read-write and shared by all sessions. So are the agent's own "
            "configuration folders, such as ~/.claude, whose hooks also run on your Mac."
        )

    def _without_host_only_mounts(self, spec: ExecutionSpec, host_home: Path) -> ExecutionSpec:
        """Return `spec` without the folders that only make sense, or are only safe, outside the VM."""
        # The skills are mounted read-only further down, where their links point.
        host_only = {(host_home / name).resolve() for name in HOST_ONLY_HOME_DIRS}
        host_only.add(skills_clone_path(self.odev).resolve())
        # The host's Python environments: macOS binaries, which the agent must not be able to rewrite.
        host_environments = {Path(sys.prefix).resolve(), self.odev.venvs_path.resolve()}
        return dataclasses.replace(
            spec,
            agent_dirs=[path for path in spec.agent_dirs if path.resolve() not in host_only],
            final_binds=[bind for bind in spec.final_binds if bind[3] or bind[0].resolve() not in host_environments],
        )

    @staticmethod
    def _is_odev_cli_repo(root: Path) -> bool:
        """Return True if `root` is the `odev` CLI repository itself."""
        return (root / "main.py").is_file() and (root / "odev" / "__init__.py").is_file()

    @staticmethod
    def _is_odoo_source(root: Path) -> bool:
        """Return True if `root` is a checkout of Odoo itself."""
        return (root / "odoo" / "release.py").is_file()

    def _database_worktree(self, spec: ExecutionSpec) -> Path | None:
        """Return the Odoo source of the version the database of the session runs on, if it has a worktree."""
        if not spec.database:
            return None
        database = LocalDatabase(spec.database)
        if not database.exists or not (version := database.version):
            return None
        worktree = (self.odev.worktrees_path / str(version) / "odoo").resolve()
        return worktree if self._is_odoo_source(worktree) else None

    def _find_odoo_root(self, spec: ExecutionSpec) -> tuple[Path, Path] | None:
        """Return the `(host_path, container_path)` of the Odoo source the session is about, or None.

        A single one: several versions may be mounted, whose requirements exclude each other. In decreasing
        order of how much it says about the session: what the agent works in, be it Odoo or the folder of a
        version, which holds it in `odoo`; the version of the database; any other source.
        """
        working_dirs = {Path(path).resolve() for path in spec.primary_dirs or []}
        binds = [(Path(source).resolve(), Path(destination)) for source, destination, *_ in spec.final_binds]

        for source, destination in binds:
            if source not in working_dirs:
                continue
            for root, container_root in ((source, destination), (source / "odoo", destination / "odoo")):
                if self._is_odoo_source(root):
                    return root, container_root

        if (worktree := self._database_worktree(spec)) is not None:
            for source, destination in binds:
                if worktree.is_relative_to(source):
                    return worktree, destination / worktree.relative_to(source)

        return next((bind for bind in binds if self._is_odoo_source(bind[0])), None)

    def _get_target_roots(self, spec: ExecutionSpec) -> list[tuple[Path, Path]]:
        """Return the `(host_path, container_path)` roots whose requirements the agent needs, Odoo's first.

        After it come the active `primary_dirs`, excluding the `odev` CLI repository itself
        so its dependencies (e.g. `jinja2>=3.1.5`) do not collide with Odoo's pinned
        `requirements.txt`.
        """
        odoo_root = self._find_odoo_root(spec)
        roots = [odoo_root] if odoo_root is not None else []
        working_dirs = {Path(path).resolve() for path in spec.primary_dirs or []}
        seen = {host_root for host_root, _ in roots}

        for source, destination, *_ in spec.final_binds:
            host_root = Path(source).resolve()
            if host_root in seen or host_root not in working_dirs:
                continue
            seen.add(host_root)
            if not self._is_odev_cli_repo(host_root) and not self._is_odoo_source(host_root):
                roots.append((host_root, Path(destination)))

        return roots

    def _detect_python_version(self, spec: ExecutionSpec) -> str:
        """Return the Python version of the Odoo source the session is about."""
        odoo_root = self._find_odoo_root(spec)
        if odoo_root is None:
            return ODOO_PYTHON
        release = (odoo_root[0] / "odoo" / "release.py").read_text(errors="ignore")
        # The major version of an intermediate one is a string, such as 'saas~16'.
        match = re.search(r"version_info\s*=\s*\(\s*['\"]?(?:saas~)?(\d+)", release)
        return OLD_ODOO_PYTHON if match and int(match.group(1)) <= LAST_PY310_ODOO_MAJOR else ODOO_PYTHON

    @staticmethod
    def _describe_environment(python_version: str, roots: list[tuple[Path, Path]]) -> tuple[str, list[Path]]:
        """Return the cache key of an environment, and the requirements files of `roots` to fill it with.

        The key is a hash of the Python version and of the contents of these files.
        """
        hasher = hashlib.sha256(f"py={python_version}\n".encode())
        requirements: list[Path] = []
        for host_root, container_root in roots:
            host_requirements = host_root / "requirements.txt"
            if host_requirements.is_file():
                hasher.update(host_requirements.read_bytes())
                requirements.append(container_root / "requirements.txt")
        return f"py{python_version}-{hasher.hexdigest()[:12]}", requirements

    def _agent_environments(self, spec: ExecutionSpec, python_version: str) -> dict[str, list[Path]]:
        """Return the environments the agent can work in, the most complete first, by cache key.

        Any requirement may fail to install: those of a project clash with Odoo's, those of an old Odoo no longer
        build. The next environment does without them, down to one that only has pytest: the agent can still work,
        and `odev` creates environments of its own.
        """
        roots = self._get_target_roots(spec)
        odoo_only = [root for root in roots if self._is_odoo_source(root[0])]
        return dict(self._describe_environment(python_version, tier) for tier in (roots, odoo_only, []))

    def _setup_chrome_wrapper(self, sandbox_tmp: Path) -> Path:
        """Create a Linux Chromium wrapper inside `sandbox_tmp` for Odoo tour tests."""
        wrapper = sandbox_tmp / "odoo-chrome-wrapper"
        wrapper.write_text(
            "#!/bin/bash\n"
            "for bin in chromium chromium-browser google-chrome; do\n"
            '    if command -v "$bin" >/dev/null 2>&1; then\n'
            '        exec "$bin" \\\n'
            "            --no-sandbox \\\n"
            "            --headless=new \\\n"
            "            --disable-gpu \\\n"
            "            --font-render-hinting=none \\\n"
            "            --force-device-scale-factor=1 \\\n"
            "            --disable-font-subpixel-positioning \\\n"
            "            --hide-scrollbars \\\n"
            "            --window-size=1366,768 \\\n"
            '            "$@"\n'
            "    fi\n"
            "done\n"
            'echo "Chromium not found in container image" >&2\n'
            "exit 1\n"
        )
        wrapper.chmod(0o755)
        return wrapper

    @staticmethod
    def _trusted_dirs(spec: ExecutionSpec, host_home: Path) -> list[str]:
        """Return the working folders the agent is told to trust.

        Read-only references are left out: trusting a folder also turns on its hooks and project settings.
        """
        return [str(dst) for src, dst, _ro, primary in spec.final_binds if primary and Path(src).resolve() != host_home]

    def _stage_agent_files(
        self, sandbox_tmp: Path, agent_files: list[Path], mounted: list[Path]
    ) -> list[tuple[Path, Path]]:
        """Copy individual config files (e.g. ~/.gitconfig) into a directory mount.

        Those inside a `mounted` folder are already there, and copying them would rewrite the host's.
        """
        staged_dir = sandbox_tmp / "staged_files"
        staged_dir.mkdir(parents=True, exist_ok=True)
        mappings: list[tuple[Path, Path]] = []

        for index, source in enumerate(agent_files):
            if not source.is_file() or any(source.resolve().is_relative_to(folder) for folder in mounted):
                continue
            staged_copy = staged_dir / f"{index}_{source.name}"
            shutil.copy2(source, staged_copy)
            mappings.append((staged_copy, source))

        return mappings

    def _odev_requirements(self) -> tuple[str, list[Path]]:
        """Return the cache key of odev's environment in the VM, and the requirements files to fill it with.

        Those of odev and of its plugins, kept apart from Odoo's, which pin some of the same packages.
        """
        candidates = [self.odev.path / "requirements.txt"]
        if self.odev.plugins_path.is_dir():
            candidates.extend(plugin / "requirements.txt" for plugin in sorted(self.odev.plugins_path.iterdir()))

        hasher = hashlib.sha256()
        requirements = [path for path in candidates if path.is_file()]
        for path in requirements:
            hasher.update(path.read_bytes())

        return f"odev-py{ODEV_PYTHON}-{hasher.hexdigest()[:12]}", requirements

    def _write_odev_command(self, playground: Path, venv_key: str) -> None:
        """Put an `odev` command in the agent's home, running the mounted sources in their environment."""
        command = playground / ".local" / "bin" / "odev"
        command.parent.mkdir(parents=True, exist_ok=True)
        python = CONTAINER_VENVS_ROOT / venv_key / "bin" / "python"
        command.write_text(
            f'#!/bin/sh\nexec {shlex.quote(str(python))} {shlex.quote(str(self.odev.path / "main.py"))} "$@"\n'
        )
        command.chmod(0o755)

    @staticmethod
    def _disable_odev_updates(playground: Path) -> None:
        """Stop the odev of the VM from updating sources mounted read-only."""
        config_file = playground / ".config" / "odev" / "odev.cfg"
        if not config_file.is_file():
            return

        parser = ConfigParser()
        parser.read(config_file)
        if not parser.has_section("update"):
            parser.add_section("update")
        parser.set("update", "mode", "never")
        with config_file.open("w") as config:
            parser.write(config)

    @staticmethod
    def _drop_privileges_lines(home: Path) -> list[str]:
        """Return the launcher lines that restart it as the host user's id, odev refusing to run as root."""
        uid, gid = os.getuid(), os.getgid()
        entry = shlex.quote(f"{home.name}:x:{uid}:{gid}::{home}:/bin/bash")
        return [
            'if [ "$(id -u)" = 0 ]; then',
            f"    echo {entry} >> /etc/passwd",
            f'    exec setpriv --reuid={uid} --regid={gid} --clear-groups /bin/bash "$0" "$@"',
            "fi",
        ]

    @staticmethod
    def _provision_lines(venv_key: str, python_version: str, install_args: str) -> list[str]:
        """Return the launcher lines that build the environment `venv_key`, unless it is already there.

        A lock would not do: each run is a kernel of its own, and `flock` is not shared between them
        over a mounted folder. So each builds in a directory of its own, and the first to finish gives
        its own the name of the key in one step. The others drop theirs: replacing the link would take
        the environment away from an agent already using it, whose VM still remembers the old link.
        A link to an environment that is no longer complete is replaced. The marker tells a finished
        environment from an interrupted one, `uv venv` creating `bin/python` before anything is installed.
        """
        venv = CONTAINER_VENVS_ROOT / venv_key
        venv_q = shlex.quote(str(venv))
        ready_q = shlex.quote(str(venv / ".odev-ready"))
        python_q = shlex.quote(python_version)
        return [
            f"if [ ! -f {ready_q} ]; then",
            f'  echo "[odev-sandbox] Provisioning Linux Python {python_version} environment ({venv_key})..." >&2',
            f"  build=$(mktemp -d {shlex.quote(f'{venv}.XXXXXX')})",
            f'  uv venv --python {python_q} "$build" || {{ rm -rf "$build"; exit 1; }}',
            f'  uv pip install --python "$build/bin/python" {install_args} || {{ rm -rf "$build"; exit 1; }}',
            '  touch "$build/.odev-ready"',
            f"  [ -L {venv_q} ] || rm -rf {venv_q}",
            f'  if ! ln -sT "$(basename "$build")" {venv_q} 2>/dev/null; then',
            f"    if [ -f {ready_q} ]; then",
            '      rm -rf "$build"',
            "    else",
            '      ln -s "$(basename "$build")" "$build.link"',
            f'      mv -T "$build.link" {venv_q}',
            "    fi",
            "  fi",
            "fi",
        ]

    def _agent_environment_lines(self, python_version: str, environments: dict[str, list[Path]]) -> list[str]:
        """Return the launcher lines setting `VIRTUAL_ENV` to the first of `environments` that can be built.

        One that could not be is tried again by the next run: the network may have been down.
        """
        # Ctrl-C while an environment is built ends the run, rather than going on with the next one.
        lines = ["unset VIRTUAL_ENV", "trap 'exit 130' INT"]
        for venv_key, requirements in environments.items():
            requirement_arguments = " ".join(f"-r {shlex.quote(str(path))}" for path in requirements)
            provision = self._provision_lines(venv_key, python_version, f"{requirement_arguments} pytest".strip())
            # In a shell of its own: `set -e` has no effect in what an `if` tests.
            script = shlex.quote("\n".join(provision))
            message = f"[odev-sandbox] Could not build the environment {venv_key}, see above."
            if requirements:
                message += f" Doing without {requirements[-1]}: what it lists may be missing."
            lines.extend(
                [
                    'if [ -z "${VIRTUAL_ENV:-}" ]; then',
                    f"  if /bin/bash -ec {script}; then",
                    f"    export VIRTUAL_ENV={shlex.quote(str(CONTAINER_VENVS_ROOT / venv_key))}",
                    "  else",
                    f"    echo {shlex.quote(message)} >&2",
                    "  fi",
                    "fi",
                ]
            )
        return [*lines, "trap - INT", '[ -n "${VIRTUAL_ENV:-}" ] || exit 1']

    @staticmethod
    def _staged_file_lines(staged_files: list[tuple[Path, Path]]) -> list[str]:
        """Return the launcher lines copying the single files (e.g. .gitconfig) into the home of the agent."""
        return [
            f"mkdir -p {shlex.quote(str(destination.parent))} "
            f"&& cp -f {shlex.quote(str(staged_copy))} {shlex.quote(str(destination))}"
            for staged_copy, destination in staged_files
        ]

    @staticmethod
    def _secrets_lines(secrets_file: Path, debug: bool) -> list[str]:
        """Return the launcher lines loading and deleting the secrets, which a debug trace must not show."""
        quoted_secrets = shlex.quote(str(secrets_file))
        lines = [f". {quoted_secrets}", f"rm -f {quoted_secrets}"]
        return ["{ set +x; } 2>/dev/null", *lines, "set -x"] if debug else lines

    @staticmethod
    def _bridge_wait_lines(pg_bridge_env_file: Path) -> list[str]:
        """Return the launcher lines that wait for and source the deferred database bridge address.

        Kept separate from `_write_launcher` so it can be exercised on its own: the rest of the
        launcher needs `uv` and `flock`, which a plain test environment does not have.
        """
        bridge_env_q = shlex.quote(str(pg_bridge_env_file))
        attempts = max(1, int(BRIDGE_READY_TIMEOUT / BRIDGE_RETRY_INTERVAL))
        return [
            f"for _odev_i in $(seq 1 {attempts}); do",
            f"    [ -f {bridge_env_q} ] && break",
            f"    sleep {BRIDGE_RETRY_INTERVAL}",
            "done",
            f"if [ -f {bridge_env_q} ]; then",
            f"    . {bridge_env_q}",
            "else",
            '    echo "[odev-sandbox] The database bridge never came up; aborting." >&2',
            "    exit 1",
            "fi",
        ]

    def _write_launcher(  # noqa: PLR0913 - every input is a distinct piece of launcher state
        self,
        sandbox_tmp: Path,
        secrets_file: Path | None,
        staged_files: list[tuple[Path, Path]],
        env: dict[str, str],
        cwd: str,
        python_version: str,
        environments: dict[str, list[Path]],
        pg_bridge_env_file: Path | None = None,
        odev_venv: tuple[str, list[Path]] | None = None,
    ) -> Path:
        """Write the in-container POSIX entrypoint script with `uv` venv provisioning."""
        launcher = sandbox_tmp / "launcher.sh"
        debug = os.environ.get("ODEV_AI_SANDBOX_DEBUG") == "1"

        lines: list[str] = ["#!/bin/bash", "set -e"]
        if debug:
            lines.append("set -x")

        host_home = Path.home().resolve()
        lines.extend(self._drop_privileges_lines(host_home))

        lines.extend(self._staged_file_lines(staged_files))
        # Without the PATH of the host, whose folders are those of macOS.
        lines.extend(f"export {key}={shlex.quote(value)}" for key, value in env.items() if key != "PATH")

        lines.append(f"mkdir -p {shlex.quote(str(CONTAINER_VENVS_ROOT))}")
        if odev_venv is not None:
            odev_key, odev_requirements = odev_venv
            odev_arguments = " ".join(f"-r {shlex.quote(str(path))}" for path in odev_requirements)
            lines.extend(self._provision_lines(odev_key, ODEV_PYTHON, odev_arguments))
        lines.extend(self._agent_environment_lines(python_version, environments))
        lines.append(f'export PATH="$VIRTUAL_ENV/bin:{host_home}/.local/bin:$PATH"')

        # Late enough for the address to be known: this very container brings up the network it is bound to.
        if pg_bridge_env_file is not None:
            lines.extend(self._bridge_wait_lines(pg_bridge_env_file))
        # Last, so that nothing but the agent gets them.
        if secrets_file is not None:
            lines.extend(self._secrets_lines(secrets_file, debug))

        lines.append(f"cd {shlex.quote(cwd)}")
        if debug:
            lines.append('echo "[odev-sandbox] launching: $*" >&2')
        lines.append(f": > {shlex.quote(str(sandbox_tmp / AGENT_STARTED_MARKER))}")
        lines.append('exec "$@"')

        launcher.write_text("\n".join(lines) + "\n")
        launcher.chmod(0o700)
        return launcher

    def _collect_volume_args(self, spec: ExecutionSpec, host_home: Path) -> list[str]:
        """Build `-v src:dst[:ro]` flags for Apple `container run`."""
        mounts: dict[str, tuple[str, bool]] = {}

        def _add(source: Path, destination: Path, read_only: bool = False) -> None:
            resolved_source = source.resolve()
            if not resolved_source.exists() or not resolved_source.is_dir():
                return
            destination_path = str(destination)
            if ":" in f"{resolved_source}{destination_path}":
                # `-v src:dst[:ro]` cannot express a path that contains a colon.
                logger.warning(
                    f"Not mounting {resolved_source} on {destination_path}: a path with a colon cannot be mounted."
                )
                return
            if destination_path not in mounts:
                mounts[destination_path] = (str(resolved_source), read_only)
                return
            previous_source, previous_read_only = mounts[destination_path]
            if previous_source == str(resolved_source):
                mounts[destination_path] = (previous_source, previous_read_only and read_only)
            else:
                # Do not apply the access mode of one directory to another one.
                logger.warning(
                    f"{destination_path} is already mounted from {previous_source}, ignoring {resolved_source}."
                )

        _add(spec.sandbox_tmp, spec.sandbox_tmp, read_only=False)
        # The home of the agent, at the path it has on the host so that odev, git and the agent find there
        # what they recorded. Temporary, and looked into afterwards.
        _add(spec.playground, host_home, read_only=False)

        # Persistent caches for `uv` wheels and built Linux venvs, that nothing on the host uses
        venvs_cache = host_home / ".cache" / "odev" / "sandbox-venvs"
        uv_cache = host_home / SANDBOX_UV_CACHE
        venvs_cache.mkdir(parents=True, exist_ok=True)
        uv_cache.mkdir(parents=True, exist_ok=True)
        _add(venvs_cache, CONTAINER_VENVS_ROOT, read_only=False)
        _add(uv_cache, uv_cache, read_only=False)

        for source, destination, read_only, _primary in spec.final_binds:
            if Path(source).resolve() == host_home:
                continue
            _add(source, destination, read_only=read_only)

        # odev's environments are Linux ones in the VM, kept from one run to the next.
        odev_environments = venvs_cache / "odev-virtualenvs"
        odev_environments.mkdir(exist_ok=True)
        self.odev.venvs_path.mkdir(parents=True, exist_ok=True)
        _add(odev_environments, self.odev.venvs_path, read_only=False)

        # Same shared Odoo data folder as the other backends: the filestore of a cloned database lives there.
        if spec.odoo_filestore is not None:
            _add(spec.odoo_filestore, spec.odoo_filestore, read_only=False)

        for agent_dir in spec.agent_dirs:
            agent_dir.mkdir(parents=True, exist_ok=True)
            _add(agent_dir, agent_dir, read_only=False)

        # The skills are symlinks into the clone, which the agent reads but must not rewrite.
        skills_clone = skills_clone_path(self.odev)
        _add(skills_clone, skills_clone, read_only=True)

        volume_args: list[str] = []
        for destination_path, (source_path, read_only) in mounts.items():
            suffix = ":ro" if read_only else ""
            volume_args.extend(["-v", f"{source_path}:{destination_path}{suffix}"])
        return volume_args

    @staticmethod
    def _stop_container(container_bin: str, name: str) -> None:
        """Best-effort removal of a microVM that outlived an interrupted `container run`.

        Ctrl-C only ends the `container` client: the VM, with its mounts, may keep running
        in the background, or stay behind stopped when it was still starting, `--rm` being
        the client's work. Once the VM is gone (the usual case) the commands simply fail.
        """
        for arguments in (["stop", name], ["delete", "--force", name]):
            with contextlib.suppress(OSError, subprocess.SubprocessError):
                subprocess.run(  # noqa: S603 - fixed argv
                    [container_bin, *arguments],
                    capture_output=True,
                    timeout=CONTAINER_STOP_TIMEOUT,
                    check=False,
                )

    def execute(self, spec: ExecutionSpec) -> bool:  # noqa: PLR0912,PLR0915 - sequential VM assembly, mirrors the other backends
        """Boot an ephemeral Linux microVM via `container run --rm` and run the agent."""
        container_bin = find_container_bin()
        if not container_bin:
            console.print("[bold red]`container` CLI not found on PATH.[/]")
            return False

        host_home = Path.home().resolve()
        spec = self._without_host_only_mounts(spec, host_home)
        pg_bridge: _UnixSocketTCPBridge | None = None
        pg_bridge_env_file: Path | None = None
        bridge_cancelled = threading.Event()
        bridge_thread: threading.Thread | None = None
        secrets_file: Path | None = None
        container_name: str | None = None
        interrupted = False
        returncode = 1
        home_before: set[Path] = set()

        # Everything that allocates a resource (bridge thread, secrets file, ...) sits inside this
        # `try`, so that a failure at any step still reaches the cleanup in `finally`.
        try:
            chrome_wrapper = self._setup_chrome_wrapper(spec.sandbox_tmp)

            env = dict(spec.env)
            env["HOME"] = str(host_home)
            env["UV_CACHE_DIR"] = str(host_home / SANDBOX_UV_CACHE)
            env["ODOO_BROWSER_BIN"] = str(chrome_wrapper)

            if spec.pg_process is not None:
                pg_port = int(env.get("PGPORT", str(DEFAULT_POSTGRES_PORT)))
                pg_bridge = _UnixSocketTCPBridge(spec.proxy_dir, pg_port=pg_port, host=_vm_gateway_ip(container_bin))
                # The VM gateway this must bind only exists once our own container has attached to
                # the network, so it cannot be started yet: _bridge_worker races it against
                # `container run` below instead, and the launcher waits for the result (see
                # _write_launcher). Only PGUSER/PGDATABASE, which do not depend on it, are known now.
                pg_bridge_env_file = spec.sandbox_tmp / "pg-bridge.env"
                # ContainerPostgresSandbox creates the agent's role and default DB
                # using the macOS host username (`Path.home().name`), not `root`.
                env.setdefault("PGUSER", spec.db_user or host_home.name)
                env.setdefault("PGDATABASE", spec.database or host_home.name)

            self._prepare_odev_config(spec.playground, host_home)
            self._disable_odev_updates(spec.playground)
            odev_venv = self._odev_requirements()
            self._write_odev_command(spec.playground, odev_venv[0])
            self._prepare_agent_config(spec.playground, self._trusted_dirs(spec, host_home), host_home)

            python_version = self._detect_python_version(spec)
            environments = self._agent_environments(spec, python_version)

            mounted = [Path(src).resolve() for src, *_ in spec.final_binds] + [
                path.resolve() for path in spec.agent_dirs
            ]
            staged_files = self._stage_agent_files(spec.sandbox_tmp, spec.agent_files, mounted)
            agent_secrets = list(spec.secrets)
            if spec.pg_process is not None and self._postgres is not None:
                agent_secrets.append(("PGPASSWORD", self._postgres.agent_password))
            secrets_file = self._write_secrets(spec.sandbox_tmp, agent_secrets)
            launcher = self._write_launcher(
                spec.sandbox_tmp,
                secrets_file,
                staged_files,
                env,
                spec.cwd,
                python_version,
                environments,
                pg_bridge_env_file,
                odev_venv,
            )

            if not self._display_sandbox_warning(
                binds=spec.final_binds,
                agent_dirs=spec.agent_dirs,
                agent_files=spec.agent_files,
                database=spec.database,
                db_user=spec.db_user,
                ephemeral_pg=spec.pg_process is not None,
                active_venv_path=spec.active_venv_path,
                odoo_filestore=spec.odoo_filestore,
                primary_dirs=spec.primary_dirs,
                mcp_servers=spec.mcp_servers,
            ):
                return False

            if not self.headless:
                logger.info(
                    f"Starting microVM AI execution ({self.cli}) [image={self.image}, env={next(iter(environments))}]"
                )

            volume_args = self._collect_volume_args(spec, host_home)
            tty_flags = ["-i"] if self.headless else ["-i", "-t"]

            # Normalize host agent binary path (e.g. /opt/homebrew/bin/claude -> claude)
            # so the Linux microVM resolves it from its own PATH (/usr/local/bin).
            agent_cmd = [str(x) for x in spec.agent_cmd]
            if agent_cmd:
                agent_cmd[0] = Path(agent_cmd[0]).name

            container_name = f"odev-ai-{uuid.uuid4().hex[:8]}"
            container_command = [
                container_bin,
                "run",
                "--rm",
                "--name",
                container_name,
                "--cpus",
                self.config.ai_macos.container_cpus,
                "--memory",
                self.config.ai_macos.container_memory,
                *tty_flags,
                *volume_args,
                "-w",
                str(spec.cwd),
                self.image,
                "/bin/bash",
                str(launcher),
                *agent_cmd,
            ]
            quoted_command = " ".join(shlex.quote(str(argument)) for argument in container_command)
            logger.debug("Running container sandbox command: %s", quoted_command)

            from odev.common import bash  # noqa: PLC0415 - deferred, importing it at module level cycles through odev

            if pg_bridge is not None and pg_bridge_env_file is not None:
                bridge_thread = threading.Thread(
                    target=_bridge_worker,
                    args=(pg_bridge, pg_bridge_env_file, bridge_cancelled),
                    daemon=True,
                )
                bridge_thread.start()

            # What is in the home now, or copied there by the launcher, is not the agent's work.
            home_before = self._snapshot_files(spec.playground)
            home_before.update(
                path.relative_to(host_home) for _, path in staged_files if path.is_relative_to(host_home)
            )

            returncode = 0
            bash.run(quoted_command)
        except subprocess.CalledProcessError as error:
            returncode = error.returncode
        except KeyboardInterrupt:
            returncode = 130
            interrupted = True
        except SystemExit:
            # How odev itself ends on Ctrl-C or a termination signal: its handler exits.
            interrupted = True
            raise
        except Exception as error:  # noqa: BLE001 - whatever the agent died of, the cleanup below still has to run
            logger.error(f"Failed to run {self.cli} in container: {error}")
            returncode = 1
            interrupted = True
        finally:
            # Tell the bridge worker to give up early and join it briefly, so an interrupted or
            # already-failed run does not sit here for the rest of its (generous) bind timeout.
            bridge_cancelled.set()
            if bridge_thread is not None:
                bridge_thread.join(timeout=BRIDGE_JOIN_TIMEOUT)
            if interrupted and container_name is not None:
                self._stop_container(container_bin, container_name)
            if pg_bridge is not None:
                pg_bridge.stop()
            if secrets_file is not None:
                with contextlib.suppress(OSError):
                    secrets_file.unlink(missing_ok=True)
            # A run the user declined, or that failed before the agent, has nothing of its own to keep:
            # saving then would replace what an earlier session saved with a fresh copy.
            if (spec.sandbox_tmp / AGENT_STARTED_MARKER).exists():
                self._end_pg(spec)
                try:
                    self._rescue_home_files(spec.playground, home_before)
                except Exception as error:  # noqa: BLE001 - a failed rescue must not keep the cleanup from running
                    logger.warning(f"Could not look for files left in the temporary home of the agent: {error}")
            else:
                self._terminate_pg(spec.pg_process)
            self._cleanup_paths([spec.playground, spec.sandbox_tmp, spec.proxy_dir, spec.pg_data_dir])

        if returncode != 0:
            console.print(f"\n[bold red]AI agent exited with code {returncode} inside microVM ({self.image}).[/]")
            if os.environ.get("ODEV_AI_SANDBOX_DEBUG") != "1":
                console.print("Run again with ODEV_AI_SANDBOX_DEBUG=1 to trace the startup script.")

        return returncode == 0


__all__ = ["AppleContainerSandbox"]
