"""macOS sandbox backend backed by Apple's `container` CLI (Linux microVMs).

Runs the coding agent inside a dedicated Linux ARM64 microVM via
`Virtualization.framework` (`container run --rm`), providing true filesystem,
PID, and network namespace isolation on macOS 26+ Apple Silicon hosts - a
stronger boundary than Seatbelt, which shares the host's filesystem namespace
and can only deny writes, not hide paths.

Multi-Odoo-version support:
- Uses a single base OCI image (`odev-ai-sandbox:latest`) with `uv` preinstalled.
- Detects the Odoo version from the mounted Odoo source (`odoo/release.py`) and
  hashes its `requirements.txt` (plus any primary project `requirements.txt`,
  excluding the `odev` CLI repository itself so its dependencies do not
  collide with Odoo's pinned packages).
- Builds and caches a matching Linux `.venv` under `~/.cache/odev/sandbox-venvs/`
  (mounted at `/opt/odev-venvs`) on first run, then reuses it immediately on
  subsequent runs.

The VM cannot reach the host's PostgreSQL, so the ephemeral database the agent uses is served over a
TCP bridge bound to the VM gateway only (`_UnixSocketTCPBridge` and the helpers around it).
"""

import contextlib
import functools
import hashlib
import os
import re
import shlex
import shutil
import socket
import socketserver
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import cast

from odev import common as _common
from odev.common.console import console
from odev.common.logging import logging

from .base import ExecutionSpec, Sandbox


logger = logging.getLogger(__name__)

INSTALL_HINT = (
    "`container` CLI not found. Install it on macOS 26+ (Apple Silicon) with:\n"
    "  brew install container && container system start\n"
    "and answer yes when asked to install the default kernel."
)
VM_GATEWAY_IP = "192.168.64.1"
BRIDGE_READY_TIMEOUT = 20.0
"""How long the host retries binding the VM gateway, and the guest waits for the result.

The gateway address only exists once a container is attached to the network - usually the
very container this bridge serves - so the first attempts, made while that container is
still booting, are expected to fail. Both sides share this timeout so neither gives up
first with a confusing error while the other is still waiting.
"""
BRIDGE_RETRY_INTERVAL = 0.2
RELAY_CHUNK_SIZE = 64 * 1024
"""How many bytes the database bridge reads from a connection at a time."""
CONTAINER_VENVS_ROOT = Path("/opt/odev-venvs")
CONTAINER_UV_CACHE = Path("/root/.cache/uv")
LAST_PY310_ODOO_MAJOR = 16
"""Odoo versions up to this major run on Python 3.10, later ones on Python 3.12."""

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
        res = _run_container(container_bin, "system", "status", timeout=5)
    except (OSError, subprocess.TimeoutExpired) as e:
        return f"Failed to query `container system status`: {e}"

    # "not running" contains "running": a bare substring test would take a stopped server for a live one.
    output = f"{res.stdout}\n{res.stderr}".lower()
    if res.returncode == 0 and "not running" not in output and "running" in output:
        return None

    try:
        res = _run_container(container_bin, "system", "start", timeout=15)
    except (OSError, subprocess.TimeoutExpired) as e:
        return _apiserver_start_failure(str(e))
    return _apiserver_start_failure(res.stderr.strip()) if res.returncode != 0 else None


def _apiserver_start_failure(details: str) -> str:
    """Build the message shown when the API server is down and could not be started."""
    return (
        "`container-apiserver` is not running and failed to auto-start.\n"
        f"Run `container system start` manually. Details: {details}"
    )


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
    if not _is_default_image(image) or not sys.stdin.isatty():
        return False

    build_args = _build_command(container_bin, image, _dockerfile_path())

    if not console.confirm(
        f"The sandbox image `{image}` does not exist yet. Build it now? This takes several minutes.",
        default=True,
    ):
        return False

    try:
        built = subprocess.run(build_args, check=False).returncode == 0  # noqa: S603 - fixed argv
    except (OSError, KeyboardInterrupt) as e:
        logger.error(f"Could not build the sandbox image: {e}")
        built = False
    # The builder VM keeps its memory until stopped.
    with contextlib.suppress(OSError, subprocess.SubprocessError):
        _run_container(build_args[0], "builder", "stop", timeout=30)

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
        res = _run_container(container_bin, "image", "inspect", image, timeout=10)
    except (OSError, subprocess.TimeoutExpired) as e:
        return False, f"Failed to query `container image inspect {image}`: {e}"

    if res.returncode == 0:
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
    VirtioFS. This bridge listens on `192.168.64.1:<ephemeral_port>` and
    forwards connections strictly to `.s.PGSQL.<port>` inside `proxy_dir`,
    keeping host PostgreSQL (`5432`) unreachable.
    """

    def __init__(self, proxy_dir: Path, pg_port: int = 5432, host: str = VM_GATEWAY_IP) -> None:
        self.unix_socket_path = proxy_dir / f".s.PGSQL.{pg_port}"
        self.host = host
        self.port: int = 0
        self._server: _BridgeServer | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> tuple[str, int]:
        """Listen on the VM gateway and return the `(host, port)` the VM must connect to."""
        # Never fall back to a wider address: the database has no authentication, so listening
        # on anything but the VM gateway would expose it to the whole local network.
        try:
            self._server = _BridgeServer((self.host, 0), str(self.unix_socket_path))
        except OSError as e:
            raise RuntimeError(
                f"Cannot expose the sandbox database on the VM gateway {self.host}: {e}. "
                "Make sure `container system start` is running and that its network uses this gateway."
            ) from e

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
    bridge: _UnixSocketTCPBridge,
    timeout: float = BRIDGE_READY_TIMEOUT,
    cancelled: threading.Event | None = None,
) -> tuple[str, int]:
    """Retry `bridge.start()` until the VM gateway exists, or re-raise once `timeout` is up.

    The very first attempt is expected to fail: nothing has attached to the network yet
    when this is called, since the container that will is the one still being assembled.
    Stops early, with the same last error, once `cancelled` is set.
    """
    deadline = time.monotonic() + timeout
    while True:
        try:
            return bridge.start()
        except RuntimeError:
            if time.monotonic() >= deadline or (cancelled is not None and cancelled.is_set()):
                raise
            time.sleep(BRIDGE_RETRY_INTERVAL)


def _bridge_worker(bridge: _UnixSocketTCPBridge, env_file: Path, cancelled: threading.Event, timeout: float) -> None:
    """Bind `bridge` in the background and publish its address for the launcher to pick up.

    Runs concurrently with `container run`, which is what brings up the gateway address in
    the first place (see `_start_bridge_with_retry`). If `cancelled` is set by the time the
    bridge is up, the run has already ended (likely because the guest gave up waiting
    first, or was interrupted); stop it instead of publishing an address nothing will read.
    """
    try:
        host, port = _start_bridge_with_retry(bridge, timeout, cancelled)
    except RuntimeError as e:
        if not cancelled.is_set():
            logger.error(f"The sandbox database bridge never came up: {e}")
        return

    if cancelled.is_set():
        bridge.stop()
        return

    env_file.write_text(f"export PGHOST={shlex.quote(host)}\nexport PGPORT={shlex.quote(str(port))}\n")


class AppleContainerSandbox(Sandbox):
    """macOS sandbox backend using Apple's `container` CLI (Linux microVMs)."""

    home_is_temporary = True
    """The VM's home is not kept: what the agent leaves outside the mounted folders is lost at the end of the run."""

    def __init__(self, *args: object, image: str | None = None, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)
        self.image = image or _configured_image()

    @classmethod
    def check_support(cls) -> tuple[bool, str]:
        """Return whether the `container` CLI, its API server and the sandbox image are available."""
        return _check_container_support()

    def _platform_note(self) -> str:
        """Tell the user, before the agent starts, what the macOS microVM isolates and what it shares."""
        return (
            "On macOS, the Apple Container backend runs the agent inside an isolated Linux "
            "microVM (Virtualization.framework). Your macOS $HOME, Keychain, ~/.ssh, ~/.aws, "
            "and local PostgreSQL (port 5432) do NOT exist inside the VM—only explicitly "
            "mounted workspace paths and the ephemeral test database are accessible. "
            "Two caches are mounted read-write and shared by all sessions: ~/.cache/uv (downloaded "
            "wheels) and ~/.cache/odev/sandbox-venvs (the Python environments). Whatever the agent "
            "changes there is used by later sessions."
        )

    # --- helpers -------------------------------------------------------------

    @staticmethod
    def _is_odev_cli_repo(root: Path) -> bool:
        """Return True if `root` is the `odev` CLI repository itself."""
        return (root / "main.py").is_file() and (root / "odev" / "__init__.py").is_file()

    def _get_target_roots(self, spec: ExecutionSpec) -> list[tuple[Path, Path]]:
        """Return `(host_path, container_path)` roots for Odoo & project dependencies.

        Includes Odoo core (`odoo/release.py`) and active `primary_dirs`, while
        excluding the `odev` CLI repository itself so its dependencies (e.g.
        `jinja2>=3.1.5`) do not collide with Odoo's pinned `requirements.txt`.
        """
        primary_resolved = {Path(p).resolve() for p in spec.primary_dirs or []}
        roots: list[tuple[Path, Path]] = []
        seen: set[Path] = set()

        for src, dst, _ro, _primary in spec.final_binds:
            src_resolved = Path(src).resolve()
            if src_resolved in seen or self._is_odev_cli_repo(src_resolved):
                continue
            seen.add(src_resolved)

            is_odoo_core = (src_resolved / "odoo" / "release.py").is_file()
            is_primary = src_resolved in primary_resolved
            if is_odoo_core or is_primary:
                roots.append((src_resolved, Path(dst)))

        return roots

    def _detect_python_and_requirements(self, spec: ExecutionSpec) -> tuple[str, list[Path]]:
        """Choose the target Python version and collect Odoo/project `requirements.txt` files."""
        python_version = "3.12"
        req_files: list[Path] = []
        seen_req: set[Path] = set()

        for host_root, container_root in self._get_target_roots(spec):
            release_py = host_root / "odoo" / "release.py"
            if release_py.is_file():
                text = release_py.read_text(errors="ignore")
                match = re.search(r"version_info\s*=\s*\(\s*(\d+)\s*,\s*(\d+)", text)
                if match:
                    major = int(match.group(1))
                    python_version = "3.10" if major <= LAST_PY310_ODOO_MAJOR else "3.12"

            host_req = host_root / "requirements.txt"
            if host_req.is_file():
                resolved = host_req.resolve()
                if resolved not in seen_req:
                    seen_req.add(resolved)
                    req_files.append(container_root / "requirements.txt")

        return python_version, req_files

    def _compute_venv_key(self, spec: ExecutionSpec, python_version: str) -> str:
        """Hash Python version + contents of Odoo/project `requirements.txt` files."""
        hasher = hashlib.sha256()
        hasher.update(f"py={python_version}\n".encode())

        for host_root, _container_root in self._get_target_roots(spec):
            host_req = host_root / "requirements.txt"
            if host_req.is_file():
                hasher.update(host_req.read_bytes())

        return f"py{python_version}-{hasher.hexdigest()[:12]}"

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
    def _guest_path(path: Path, host_home: Path) -> Path:
        """Return where a host path is seen in the VM: under `/root` for the home, unchanged otherwise."""
        try:
            return Path("/root") / path.resolve().relative_to(host_home)
        except ValueError:
            return path

    @staticmethod
    def _trusted_dirs(spec: ExecutionSpec, host_home: Path) -> list[str]:
        """Return the working folders the agent is told to trust.

        Read-only references are left out: trusting a folder also turns on its hooks and project settings.
        """
        return [str(dst) for src, dst, _ro, primary in spec.final_binds if primary and Path(src).resolve() != host_home]

    def _stage_agent_files(
        self, sandbox_tmp: Path, agent_files: list[Path], host_home: Path
    ) -> list[tuple[Path, Path]]:
        """Copy individual config files (e.g. ~/.gitconfig) into a directory mount."""
        staged_dir = sandbox_tmp / "staged_files"
        staged_dir.mkdir(parents=True, exist_ok=True)
        mappings: list[tuple[Path, Path]] = []

        for idx, src in enumerate(agent_files):
            if not src.is_file():
                continue
            staged_copy = staged_dir / f"{idx}_{src.name}"
            shutil.copy2(src, staged_copy)
            mappings.append((staged_copy, self._guest_path(src, host_home)))

        return mappings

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

    def _write_launcher(  # noqa: PLR0913,PLR0917 - every input is a distinct piece of launcher state
        self,
        sandbox_tmp: Path,
        secrets_file: Path | None,
        staged_files: list[tuple[Path, Path]],
        env: dict[str, str],
        cwd: str,
        python_version: str,
        venv_key: str,
        req_files: list[Path],
        pg_bridge_env_file: Path | None = None,
    ) -> Path:
        """Write the in-container POSIX entrypoint script with `uv` venv provisioning."""
        launcher = sandbox_tmp / "launcher.sh"
        debug = os.environ.get("ODEV_AI_SANDBOX_DEBUG") == "1"
        venv_dir = CONTAINER_VENVS_ROOT / venv_key
        venv_dir_q = shlex.quote(str(venv_dir))
        venv_python_q = shlex.quote(str(venv_dir / "bin" / "python"))

        lines: list[str] = ["#!/bin/bash", "set -e"]
        if debug:
            lines.append("set -x")

        # 1. Place any staged single files (e.g. .gitconfig) into the container $HOME
        for staged_src, container_dst in staged_files:
            parent = shlex.quote(str(container_dst.parent))
            src_q = shlex.quote(str(staged_src))
            dst_q = shlex.quote(str(container_dst))
            lines.append(f"mkdir -p {parent} && cp -f {src_q} {dst_q}")

        # 2. Export environment variables (skipping host macOS PATH)
        for key, val in env.items():
            if key == "PATH":
                continue
            lines.append(f"export {key}={shlex.quote(val)}")

        # 3. Provision or reuse cached Linux virtualenv via `uv`
        pip_req_args = " ".join(f"-r {shlex.quote(str(r))}" for r in req_files)
        install_cmd = (
            f"uv pip install --python {venv_python_q} {pip_req_args} pytest"
            if pip_req_args
            else f"uv pip install --python {venv_python_q} pytest"
        )
        # `uv venv` creates bin/python before the packages are installed, so that file cannot tell a
        # finished environment from an interrupted one: a marker is written last instead. The lock
        # keeps two runs with the same key from building in the same directory.
        venv_ready_q = shlex.quote(str(venv_dir / ".odev-ready"))
        lock_q = shlex.quote(str(CONTAINER_VENVS_ROOT / f"{venv_key}.lock"))
        lines.extend(
            [
                f"mkdir -p {shlex.quote(str(CONTAINER_VENVS_ROOT))}",
                "(",
                " flock 9 2>/dev/null || true",
                f" if [ ! -f {venv_ready_q} ]; then",
                f'  echo "[odev-sandbox] Provisioning Linux Python {python_version} environment ({venv_key})..." >&2',
                f"  rm -rf {venv_dir_q}",
                f"  uv venv --python {shlex.quote(python_version)} {venv_dir_q}",
                f"  {install_cmd}",
                f"  touch {venv_ready_q}",
                " fi",
                f") 9>{lock_q}",
                f"export VIRTUAL_ENV={venv_dir_q}",
                f'export PATH="{venv_dir}/bin:$PATH"',
            ]
        )

        # 4. Wait for the host bridge to the ephemeral database: its address is only known once
        #    this very container has brought up the VM's network interface (see execute()).
        if pg_bridge_env_file is not None:
            lines.extend(self._bridge_wait_lines(pg_bridge_env_file))

        # 5. Load and unlink secrets before exec
        if secrets_file is not None:
            quoted_secrets = shlex.quote(str(secrets_file))
            if debug:
                lines.append("{ set +x; } 2>/dev/null")
            lines.extend(
                [
                    f". {quoted_secrets}",
                    f"rm -f {quoted_secrets}",
                ]
            )
            if debug:
                lines.append("set -x")

        lines.append(f"cd {shlex.quote(cwd)}")
        if debug:
            lines.append('echo "[odev-sandbox] launching: $*" >&2')
        lines.append('exec "$@"')

        launcher.write_text("\n".join(lines) + "\n")
        launcher.chmod(0o700)
        return launcher

    def _collect_volume_args(self, spec: ExecutionSpec, host_home: Path) -> list[str]:
        """Build `-v src:dst[:ro]` flags for Apple `container run`."""
        mounts: dict[str, tuple[str, bool]] = {}

        def _add(src: Path, dst: Path, ro: bool = False) -> None:
            src_resolved = src.resolve()
            if not src_resolved.exists() or not src_resolved.is_dir():
                return
            dst_str = str(dst)
            if ":" in f"{src_resolved}{dst_str}":
                # `-v src:dst[:ro]` cannot express a path that contains a colon.
                logger.warning(f"Not mounting {src_resolved} on {dst_str}: a path with a colon cannot be mounted.")
                return
            if dst_str not in mounts:
                mounts[dst_str] = (str(src_resolved), ro)
                return
            prev_src, prev_ro = mounts[dst_str]
            if prev_src == str(src_resolved):
                mounts[dst_str] = (prev_src, prev_ro and ro)
            else:
                # Do not apply the access mode of one directory to another one.
                logger.warning(f"{dst_str} is already mounted from {prev_src}, ignoring {src_resolved}.")

        _add(spec.sandbox_tmp, spec.sandbox_tmp, ro=False)
        _add(spec.playground, spec.playground, ro=False)

        # Persistent host caches for `uv` wheels and built Linux venvs
        venvs_cache = host_home / ".cache" / "odev" / "sandbox-venvs"
        uv_cache = host_home / ".cache" / "uv"
        venvs_cache.mkdir(parents=True, exist_ok=True)
        uv_cache.mkdir(parents=True, exist_ok=True)
        _add(venvs_cache, CONTAINER_VENVS_ROOT, ro=False)
        _add(uv_cache, CONTAINER_UV_CACHE, ro=False)

        for src, dst, ro, _primary in spec.final_binds:
            if Path(src).resolve() == host_home:
                continue
            _add(src, dst, ro=ro)

        # Same shared Odoo data folder as the other backends: the filestore of a cloned database lives there.
        if spec.odoo_filestore is not None:
            _add(spec.odoo_filestore, self._guest_path(spec.odoo_filestore, host_home), ro=False)

        for agent_dir in spec.agent_dirs:
            agent_dir.mkdir(parents=True, exist_ok=True)
            _add(agent_dir, self._guest_path(agent_dir, host_home), ro=False)

        vol_args: list[str] = []
        for dst_str, (src_str, ro) in mounts.items():
            suffix = ":ro" if ro else ""
            vol_args.extend(["-v", f"{src_str}:{dst_str}{suffix}"])
        return vol_args

    @staticmethod
    def _stop_container(container_bin: str, name: str) -> None:
        """Best-effort stop of a microVM that outlived an interrupted `container run`.

        Ctrl-C only ends the `container` client: the VM, with its mounts, may keep running
        in the background. Once the VM is gone (the usual case) the command simply fails.
        """
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            subprocess.run(  # noqa: S603 - fixed argv
                [container_bin, "stop", name],
                capture_output=True,
                timeout=20,
                check=False,
            )

    # --- main entry ----------------------------------------------------------

    def execute(self, spec: ExecutionSpec) -> bool:  # noqa: PLR0912,PLR0915 - sequential VM assembly, mirrors the other backends
        """Boot an ephemeral Linux microVM via `container run --rm` and run the agent."""
        container_bin = find_container_bin()
        if not container_bin:
            console.print("[bold red]`container` CLI not found on PATH.[/]")
            return False

        host_home = Path.home().resolve()
        pg_bridge: _UnixSocketTCPBridge | None = None
        pg_bridge_env_file: Path | None = None
        bridge_cancelled = threading.Event()
        bridge_thread: threading.Thread | None = None
        secrets_file: Path | None = None
        container_name: str | None = None
        interrupted = False
        returncode = 1

        # Everything that allocates a resource (bridge thread, secrets file, ...) sits inside this
        # `try`, so that a failure at any step still reaches the cleanup in `finally`.
        try:
            chrome_wrapper = self._setup_chrome_wrapper(spec.sandbox_tmp)

            env = dict(spec.env)
            env["HOME"] = "/root"
            env["ODOO_BROWSER_BIN"] = str(chrome_wrapper)

            if spec.pg_process is not None:
                pg_port = int(env.get("PGPORT", "5432"))
                pg_bridge = _UnixSocketTCPBridge(spec.proxy_dir, pg_port=pg_port)
                # The VM gateway this must bind only exists once our own container has attached to
                # the network, so it cannot be started yet: _bridge_worker races it against
                # `container run` below instead, and the launcher waits for the result (see
                # _write_launcher). Only PGUSER/PGDATABASE, which do not depend on it, are known now.
                pg_bridge_env_file = spec.sandbox_tmp / "pg-bridge.env"
                # `initdb` in PostgresSandbox creates the superuser and default DB
                # using the macOS host username (`Path.home().name`), not `root`.
                env.setdefault("PGUSER", spec.db_user or host_home.name)
                env.setdefault("PGDATABASE", spec.database or host_home.name)

            self._prepare_odev_config(spec.playground, host_home)
            self._prepare_agent_config(spec.playground, self._trusted_dirs(spec, host_home), host_home)

            python_version, req_files = self._detect_python_and_requirements(spec)
            venv_key = self._compute_venv_key(spec, python_version)

            staged_files = self._stage_agent_files(spec.sandbox_tmp, spec.agent_files, host_home)
            secrets_file = self._write_secrets(spec.sandbox_tmp, spec.secrets)
            launcher = self._write_launcher(
                spec.sandbox_tmp,
                secrets_file,
                staged_files,
                env,
                spec.cwd,
                python_version,
                venv_key,
                req_files,
                pg_bridge_env_file,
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
                logger.info(f"Starting microVM AI execution ({self.cli}) [image={self.image}, env={venv_key}]")

            vol_args = self._collect_volume_args(spec, host_home)
            tty_flags = ["-i"] if self.headless else ["-i", "-t"]

            # Normalize host agent binary path (e.g. /opt/homebrew/bin/claude -> claude)
            # so the Linux microVM resolves it from its own PATH (/usr/local/bin).
            agent_cmd = [str(x) for x in spec.agent_cmd]
            if agent_cmd:
                agent_cmd[0] = Path(agent_cmd[0]).name

            container_name = f"odev-ai-{uuid.uuid4().hex[:8]}"
            cmd = [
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
                *vol_args,
                "-w",
                str(spec.cwd),
                self.image,
                "/bin/bash",
                str(launcher),
                *agent_cmd,
            ]
            full_cmd = " ".join(shlex.quote(str(x)) for x in cmd)
            logger.debug("Running container sandbox command: %s", full_cmd)

            from odev.common import bash  # noqa: PLC0415 - deferred, importing it at module level cycles through odev

            if pg_bridge is not None and pg_bridge_env_file is not None:
                bridge_thread = threading.Thread(
                    target=_bridge_worker,
                    args=(pg_bridge, pg_bridge_env_file, bridge_cancelled, BRIDGE_READY_TIMEOUT),
                    daemon=True,
                )
                bridge_thread.start()

            returncode = 0
            bash.run(full_cmd)
        except subprocess.CalledProcessError as error:
            returncode = error.returncode
        except KeyboardInterrupt:
            returncode = 130
            interrupted = True
        except Exception as e:  # noqa: BLE001 - whatever the agent died of, the cleanup below still has to run
            logger.error(f"Failed to run {self.cli} in container: {e}")
            returncode = 1
            interrupted = True
        finally:
            # Tell the bridge worker to give up early and join it briefly, so an interrupted or
            # already-failed run does not sit here for the rest of its (generous) bind timeout.
            bridge_cancelled.set()
            if bridge_thread is not None:
                bridge_thread.join(timeout=1)
            if interrupted and container_name is not None:
                self._stop_container(container_bin, container_name)
            if pg_bridge is not None:
                pg_bridge.stop()
            if secrets_file is not None:
                with contextlib.suppress(OSError):
                    secrets_file.unlink(missing_ok=True)
            self._end_pg(spec)
            self._cleanup_paths([spec.playground, spec.sandbox_tmp, spec.proxy_dir, spec.pg_data_dir])

        if returncode != 0:
            console.print(f"\n[bold red]AI agent exited with code {returncode} inside microVM ({self.image}).[/]")
            if os.environ.get("ODEV_AI_SANDBOX_DEBUG") != "1":
                console.print("Run again with ODEV_AI_SANDBOX_DEBUG=1 to trace the startup script.")

        return returncode == 0


__all__ = ["AppleContainerSandbox"]
