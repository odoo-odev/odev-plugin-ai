"""Linux sandbox backend backed by bwrap (bubblewrap).

Translates an `ExecutionSpec` into a bwrap argv (with bind mounts, namespace
flags, env, and secrets injected via FD 3 to keep them out of `ps`), then
hands off to the configured shell via `bash.run` for raw-TTY support.
"""

import functools
import os
import re
import shlex
import shutil
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace

from odev.common.browsers import Chrome
from odev.common.console import console
from odev.common.logging import logging

from odev.plugins.odev_plugin_ai.common.handlers.base import WRAPPER_MAX_SIZE

from . import seccomp
from .base import (
    ExecutionSpec,
    Sandbox,
    collect_git_protection_binds,
    collect_protected_config_masks,
    pre_commit_cache,
    seed_pre_commit_home,
    shielded_pre_commit_cache,
)
from .git_aftercare import protected_git_dirs


logger = logging.getLogger(__name__)

WRAPPER_EXEC_PATTERN = re.compile(rb"^\s*exec\s+[\"']?(/[^\s\"']+)", re.MULTILINE)
"""The absolute path a launcher script hands over to with `exec`.

Distribution packages may install an agent outside of `/usr` and put a launcher on PATH
instead, e.g. Arch's `claude-code`: `/usr/bin/claude` runs `exec /opt/claude-code/bin/claude`.
"""

SANDBOX_VISIBLE_ROOTS = (Path("/usr"),)
"""Host directories the sandbox already exposes as they are, whatever is installed under them."""


def agent_install_paths(executable: str, host_home: Path) -> list[Path]:
    """Return the host paths the agent runs from that the sandbox does not expose already.

    The agent is reached through a symbolic link, or a launcher script, on PATH; the program
    they lead to lives wherever its package put it, often `/opt`, which is not part of the
    sandbox. Its installation directory, the one above `bin` when it sits in one, has to be
    bound for the agent to start at all; the program alone when that directory is a top-level
    one. Paths under the home are left out: the home is replaced by the playground, and what of
    it the agent needs is bound on purpose.

    :param executable: The command the sandbox runs, a name looked up on PATH or a path.
    :param host_home: The home directory of the user on the host.
    :return: The paths to bind read-only, in the order they were found.
    """
    found = shutil.which(executable)
    if found is None:
        return []

    targets = [Path(found).resolve()]
    try:
        if targets[0].stat().st_size <= WRAPPER_MAX_SIZE:
            content = targets[0].read_bytes()
            if content.startswith(b"#!"):
                targets += [Path(os.fsdecode(match)).resolve() for match in WRAPPER_EXEC_PATTERN.findall(content)]
    except OSError as error:
        logger.debug(f"Could not read the agent launcher {targets[0]}: {error}")

    paths: list[Path] = []
    for target in targets:
        # Never a top-level directory such as `/opt` as a whole, only what belongs to the agent
        candidates = (target.parent.parent if target.parent.name == "bin" else None, target.parent, target)
        path = next((candidate for candidate in candidates if candidate and len(candidate.parts) > 2), None)  # noqa: PLR2004
        if (
            path is not None
            and path not in paths
            and path.exists()
            and not path.is_relative_to(host_home)
            and not any(path.is_relative_to(root) for root in SANDBOX_VISIBLE_ROOTS)
        ):
            paths.append(path)
    return paths


def _check_bwrap_support() -> tuple[bool, str]:
    """Check if bwrap can run with unprivileged user namespaces.
    Specifically targets Ubuntu 24.04+ restrictions.
    """
    if not shutil.which("bwrap"):
        return False, (
            "bwrap is not installed. Install it via your package manager:\n"
            "  Debian/Ubuntu: sudo apt install bubblewrap\n"
            "  Fedora/RHEL:   sudo dnf install bubblewrap\n"
            "  Arch:          sudo pacman -S bubblewrap"
        )
    try:
        # Actually create a user namespace: bwrap exits on `--version` *before* unsharing,
        # so pairing it with `--unshare-user` never exercises the restriction we are probing
        # for. Binding `/` read-only gives the trivial `true` command a filesystem to run in,
        # which forces bwrap all the way through the uid-map setup that AppArmor blocks.
        subprocess.run(
            ["bwrap", "--unshare-user", "--ro-bind", "/", "/", "true"],  # noqa: S607 - found on PATH, /usr/bin or /bin by distro
            capture_output=True,
            check=True,
            timeout=5,
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as e:
        stderr = getattr(e, "stderr", b"").decode()
        if "Permission denied" in stderr or "setting up uid map" in stderr:
            # Check for Ubuntu-specific sysctl
            apparmor_restrict_path = Path("/proc/sys/kernel/apparmor_restrict_unprivileged_userns")
            if apparmor_restrict_path.exists() and apparmor_restrict_path.read_text().strip() == "1":
                return False, (
                    "Your system (Ubuntu 24.04+) is restricting unprivileged user namespaces via AppArmor.\n"
                    "This prevents the AI sandbox from starting.\n\n"
                    "To fix this, run:\n"
                    "  sudo sysctl -w kernel.apparmor_restrict_unprivileged_userns=0\n\n"
                    "To make it permanent:\n"
                    "  echo 'kernel.apparmor_restrict_unprivileged_userns = 0' | sudo tee /etc/sysctl.d/60-apparmor-namespace.conf"
                )
        return False, f"Sandbox initialization failed: {stderr or str(e)}"
    else:
        return True, ""


@functools.cache
def _can_overlay(directory: Path) -> bool:
    """Whether bwrap can lay a throwaway overlay on `directory` (bwrap 0.10+, a recent kernel)."""
    try:
        subprocess.run(  # noqa: S603 - fixed argv, no shell
            [  # noqa: S607 - found on PATH, as in _check_bwrap_support
                "bwrap",
                "--unshare-user",
                "--ro-bind",
                "/",
                "/",
                "--overlay-src",
                str(directory),
                "--tmp-overlay",
                str(directory),
                "true",
            ],
            capture_output=True,
            check=True,
            timeout=5,
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError):
        return False
    return True


@functools.cache
def _can_disable_userns() -> bool:
    """Whether this bwrap (0.8+) can stop the sandbox from creating user namespaces of its own.

    Inside one, the agent is root of a new namespace, which opens kernel interfaces (nftables,
    mounts…) behind many local privilege escalations; nothing it runs needs one (Chrome is
    started with --no-sandbox).
    """
    try:
        subprocess.run(
            ["bwrap", "--unshare-user", "--disable-userns", "--ro-bind", "/", "/", "true"],  # noqa: S607 - found on PATH, as in _check_bwrap_support
            capture_output=True,
            check=True,
            timeout=5,
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError):
        return False
    return True


class BwrapSandbox(Sandbox):
    """Linux sandbox backend using bwrap (bubblewrap)."""

    # The playground is mounted over $HOME, and deleted with the rest after the run.
    home_is_temporary = True

    @classmethod
    def check_support(cls) -> tuple[bool, str]:
        return _check_bwrap_support()

    # --- profile / argv builders --------------------------------------------

    def _add_runtime_binds(self, cmd: list[str]) -> None:
        """Bind the runtime folder, and the display's sockets when `ai.display` is on."""
        uid = os.getuid()
        runtime_dir = Path(f"/run/user/{uid}")
        host_home = Path.home().resolve()
        if runtime_dir.exists():
            cmd.extend(["--dir", str(runtime_dir)])
        # No editor's sockets (VS Code, Cursor...): they drive the editor running on the host,
        # which opens, installs and runs what it is told, outside the sandbox. Nor, unless
        # `ai.display` asks for it, the display: a program reaching it reads and writes the
        # clipboard, sees the screen and types into the user's windows. Browsers run headless.
        if not self._display_allowed():
            return
        if runtime_dir.exists():
            wayland_display = os.environ.get("WAYLAND_DISPLAY")
            # A socket name only: a path (`../bus`, `/run/user/1000/gnupg/...`) would bind another
            # of the user's sockets, the D-Bus session or odev's own approval socket among them.
            if wayland_display and Path(wayland_display).name == wayland_display and wayland_display != "..":
                wayland_socket = runtime_dir / wayland_display
                if wayland_socket.exists():
                    cmd.extend(["--bind-try", str(wayland_socket), str(wayland_socket)])
                    cmd.extend(["--setenv", "WAYLAND_DISPLAY", wayland_display])

        # Bind X11 authority and environment variables if DISPLAY is available
        if "DISPLAY" in os.environ:
            cmd.extend(["--setenv", "DISPLAY", os.environ["DISPLAY"]])

            xauth = os.environ.get("XAUTHORITY")
            if not xauth:
                default_xauth = host_home / ".Xauthority"
                if default_xauth.exists():
                    xauth = str(default_xauth)

            if xauth:
                xauth_path = Path(xauth)
                if xauth_path.exists():
                    parent_dir = xauth_path.parent
                    cmd.extend(["--dir", str(parent_dir)])
                    cmd.extend(["--ro-bind-try", str(xauth_path), str(xauth_path)])
                    cmd.extend(["--setenv", "XAUTHORITY", str(xauth_path)])

    def _display_allowed(self) -> bool:
        """Whether `ai.display` lets the sandbox reach the user's display (off unless set)."""
        return self.odev is not None and self.odev.config.ai.display == "on"

    @staticmethod
    def _shield_pre_commit_cache(cmd: list[str], writable: list[Path], host_home: Path, sandbox_tmp: Path) -> None:
        """Give the sandbox a throwaway copy of the host's pre-commit cache (see `pre_commit_cache`).

        An overlay on a memory-backed layer: the sandbox sees every environment already
        installed and adds or changes what it wants, gone when it ends. Without overlays (an
        older bwrap), the cache is read-only and pre-commit installs into the guest's /tmp.
        """
        cache = shielded_pre_commit_cache(host_home, writable)
        if cache is None:
            return
        if _can_overlay(cache):
            cmd.extend(["--overlay-src", str(cache), "--tmp-overlay", str(cache)])
            return
        seed_pre_commit_home(cache, sandbox_tmp / "pre-commit")
        guest_home = "/tmp/pre-commit"  # noqa: S108 - sandbox_tmp, as the guest sees it
        cmd.extend(["--ro-bind", str(cache), str(cache), "--setenv", "PRE_COMMIT_HOME", guest_home])

    def _add_system_binds(  # noqa: PLR0913 - the parts of the spec the system binds depend on
        self,
        cmd: list[str],
        host_home: Path,
        sandbox_tmp: Path,
        cwd: str,
        odoo_filestore: Path | None = None,
        filtered: bool = False,
    ) -> None:
        """Add standard system and network-related binds to the command.

        When ``odoo_filestore`` is set (a database was specified and approved), only
        that single database's filestore is bound read-write; the rest of the Odoo
        data_dir (other databases' filestores, ``sessions/``, ``addons/``) stays
        ephemeral inside the playground. When it is ``None``, no host filestore is
        exposed at all.
        """
        chrome = Chrome(self.odev)
        chrome_exe = chrome.provision()
        chrome_guest_bin = None
        chrome_bound = False
        if chrome_exe:
            # Bind the Chrome installation to /opt/google/chrome in the sandbox
            # We bind the directory containing the binary and its paks/libs
            chrome_dir = chrome_exe.parent
            cmd.extend(["--ro-bind", str(chrome_dir), "/opt/google/chrome"])
            chrome_guest_bin = "/opt/google/chrome/chrome"
            chrome_bound = True

        # Use the Chrome utility to generate a wrapper in the guest /tmp
        try:
            # `Chrome.get_wrapper` writes to `{odev.home_path}/tmp/odoo-chrome-wrapper`, and the
            # wrapper this needs points at the *guest* binary - so it cannot be written to the
            # shared odev home, where it would overwrite the host's own wrapper with a path that
            # only resolves inside a sandbox. `home_path` is a read-only property on the
            # framework, so the destination is redirected by handing Chrome an object that
            # answers `home_path` with the sandbox tmp instead of assigning to the property.
            # Chrome reads nothing else off it, and provisioning already happened above.
            sandbox_chrome = Chrome(SimpleNamespace(home_path=sandbox_tmp))
            sandbox_chrome.get_wrapper(chrome_bin=chrome_guest_bin)

            # Point ODOO_BROWSER_BIN at the wrapper inside the guest's /tmp
            # Since sandbox_tmp is bound to /tmp, the file is at /tmp/tmp/odoo-chrome-wrapper
            cmd.extend(["--setenv", "ODOO_BROWSER_BIN", "/tmp/tmp/odoo-chrome-wrapper"])  # noqa: S108
        except Exception as e:  # noqa: BLE001 - tours are optional, a missing wrapper is not fatal
            logger.warning(f"Failed to setup Chrome wrapper: {e}")
        self._add_runtime_binds(cmd)
        if not chrome_bound:
            cmd.extend(["--ro-bind-try", "/opt/google/chrome", "/opt/google/chrome"])
        # Name resolution: never the folder of systemd-resolved, whose socket answers lookups
        # whatever the network namespace, a way out the proxy would not see. With the proxy,
        # nothing (it resolves the names itself); without it, the resolver's file alone.
        resolv_conf = Path("/etc/resolv.conf").resolve()
        if not filtered and resolv_conf.is_file():
            cmd.extend(["--ro-bind", str(resolv_conf), "/etc/resolv.conf"])
        cmd.extend(
            [
                "--ro-bind",
                "/etc/hosts",
                "/etc/hosts",
                "--ro-bind",
                "/etc/ssl",
                "/etc/ssl",
                "--ro-bind-try",
                "/etc/pki",
                "/etc/pki",
                "--ro-bind-try",
                "/etc/ca-certificates",
                "/etc/ca-certificates",
                "--ro-bind-try",
                "/etc/crypto-policies",
                "/etc/crypto-policies",
                "--ro-bind-try",
                "/etc/alternatives",
                "/etc/alternatives",
                "--ro-bind-try",
                "/snap",
                "/snap",
                "--ro-bind-try",
                "/etc/fonts",
                "/etc/fonts",
                "--ro-bind-try",
                str(host_home / ".fonts"),
                str(host_home / ".fonts"),
                "--ro-bind-try",
                str(host_home / ".local/share/fonts"),
                str(host_home / ".local/share/fonts"),
                "--ro-bind",
                "/usr",
                "/usr",
                "--symlink",
                "usr/bin",
                "/bin",
                "--symlink",
                "usr/sbin",
                "/sbin",
                "--symlink",
                "usr/lib",
                "/lib",
                "--symlink",
                "usr/lib64",
                "/lib64",
                "--dev",
                "/dev",
                "--proc",
                "/proc",
                "--bind",
                str(sandbox_tmp),
                "/tmp",  # noqa: S108 - the guest's /tmp, bound from sandbox_tmp
            ]
        )
        if "DISPLAY" in os.environ and self._display_allowed():
            cmd.extend(["--bind-try", "/tmp/.X11-unix", "/tmp/.X11-unix"])  # noqa: S108 - the X socket, as the host has it
        cmd.extend(
            [
                "--ro-bind-try",
                "/etc/machine-id",
                "/etc/machine-id",
                "--ro-bind-try",
                "/etc/ld.so.cache",
                "/etc/ld.so.cache",
                "--ro-bind-try",
                "/etc/mime.types",
                "/etc/mime.types",
                # Read-only: git on the host runs the commands it names (core.sshCommand…).
                "--ro-bind-try",
                str(host_home / ".gitconfig"),
                str(host_home / ".gitconfig"),
                "--ro-bind-try",
                str(host_home / ".npm-global"),
                str(host_home / ".npm-global"),
                "--ro-bind-try",
                str(host_home / ".local/bin"),
                str(host_home / ".local/bin"),
                # opencode's own installer puts it here; read-only like the other binaries.
                "--ro-bind-try",
                str(host_home / ".opencode/bin"),
                str(host_home / ".opencode/bin"),
                # Rust toolchain (rustup), read-only: only the binaries of ~/.cargo, not its
                # config or credentials. Cargo's own cache is under ~/.cache (see AgentCLI).
                "--ro-bind-try",
                str(host_home / ".rustup"),
                str(host_home / ".rustup"),
                "--ro-bind-try",
                str(host_home / ".cargo/bin"),
                str(host_home / ".cargo/bin"),
                "--chdir",
                cwd,
                "--unshare-all",
                *(["--unshare-user", "--disable-userns"] if _can_disable_userns() else []),
                "--die-with-parent",
                "--ro-bind-try",
                str(host_home / ".local/share/claude"),
                str(host_home / ".local/share/claude"),
                "--ro-bind",
                "/etc/passwd",
                "/etc/passwd",
            ]
        )

        # Only the approved database's filestore is exposed, the live one of the host: the
        # agent works on a copy of the database, so what it adds or deletes there goes to a
        # throwaway layer (read-only where bwrap cannot lay one: attachments are read, not
        # added). Everything else under the Odoo data_dir stays ephemeral in the playground.
        if odoo_filestore is not None and odoo_filestore.is_dir():
            if _can_overlay(odoo_filestore):
                cmd.extend(["--overlay-src", str(odoo_filestore), "--tmp-overlay", str(odoo_filestore)])
            else:
                cmd.extend(["--ro-bind", str(odoo_filestore), str(odoo_filestore)])

    def _add_agent_install_binds(self, cmd: list[str], executable: str, host_home: Path) -> None:
        """Expose the installation of the agent program, when the sandbox does not already."""
        for path in agent_install_paths(executable, host_home):
            logger.debug(f"Binding the installation of {self.cli} at {path}")
            cmd.extend(["--ro-bind-try", str(path), str(path)])

    def _apply_home_binds(self, cmd: list[str], spec: ExecutionSpec, host_home: Path, ensure_dst) -> None:
        """Mount the agent's folders of the home: throwaway layers, read-only, then read-write."""
        cache = host_home / ".cache"
        for d in spec.agent_overlay_dirs:
            if not d.is_dir():
                continue
            ensure_dst(d)
            if _can_overlay(d):
                cmd.extend(["--overlay-src", str(d), "--tmp-overlay", str(d)])
            elif d != cache:
                cmd.extend(["--ro-bind", str(d), str(d)])
            # Without a throwaway layer, the cache stays the empty one of the temporary home:
            # read-only, every tool writing to it would fail. pre-commit gets its own below.
        if not (cache.is_dir() and _can_overlay(cache)):
            if pre_commit := pre_commit_cache(host_home):
                ensure_dst(pre_commit)
            self._shield_pre_commit_cache(cmd, [cache], host_home, spec.sandbox_tmp)
        for d in spec.agent_ro_dirs:
            if d.is_dir():
                ensure_dst(d)
                cmd.extend(["--ro-bind", str(d), str(d)])
            elif d.is_file():  # Claude's --settings file
                ensure_dst(d, is_dir=False)
                cmd.extend(["--ro-bind", str(d), str(d)])
        for d in spec.agent_dirs:
            ensure_dst(d)
            cmd.extend(["--bind-try", str(d), str(d)])

    def _apply_final_bindings(self, cmd: list[str], spec: ExecutionSpec, host_home: Path) -> None:
        """Apply the agent's folders of the home, then the workspace and infrastructure binds."""
        playground = spec.playground

        def ensure_dst(dst, is_dir=True):
            try:
                if str(dst).startswith(str(host_home)):
                    rel = dst.relative_to(host_home)
                    dst_in_playground = playground / rel
                    if is_dir:
                        dst_in_playground.mkdir(parents=True, exist_ok=True)
                    else:
                        dst_in_playground.parent.mkdir(parents=True, exist_ok=True)
                        dst_in_playground.touch(exist_ok=True)
            except Exception as e:  # noqa: BLE001 - bwrap creates what it can, a missing bind point is its problem
                logger.debug(f"Could not pre-create destination path for {dst}: {e}")

        self._apply_home_binds(cmd, spec, host_home, ensure_dst)

        overlays = set(spec.overlay_binds)
        for src, dst, ro, _is_primary in spec.final_binds:
            ensure_dst(dst, is_dir=src.is_dir())
            if ro and src in overlays and src.is_dir() and _can_overlay(src):
                cmd.extend(["--overlay-src", str(src), "--tmp-overlay", str(dst)])
            else:
                cmd.extend(["--ro-bind-try" if ro else "--bind-try", str(src), str(dst)])

        # Layer .git protection on top of all writable workspace binds so hooks and
        # repository configs cannot be altered to execute code outside the sandbox.
        protection = collect_git_protection_binds(spec.final_binds)
        for src, dst, ro in protection:
            cmd.extend(["--ro-bind-try" if ro else "--bind-try", str(src), str(dst)])
        self._git_protected = protected_git_dirs(protection)

        # Mask Odesk's own config/storage if any writable bind would expose it.
        for masked_dst in collect_protected_config_masks(spec.final_binds, host_home):
            cmd.extend(["--tmpfs", str(masked_dst)])

    def _add_postgres_socket_binds(self, cmd: list[str], proxy_dir: Path) -> None:
        """Expose the ephemeral PG socket dir where every libpq build looks for it.

        Debian and the psycopg2 wheels default to /var/run/postgresql, Arch and Fedora to
        /run/postgresql, and some builds to /tmp. In the guest /var/run is a plain directory,
        not the host's symlink to /run, so both paths are bound.
        """
        cmd.extend(
            [
                "--bind",
                str(proxy_dir),
                "/var/run/postgresql",
                "--bind",
                str(proxy_dir),
                "/run/postgresql",
                "--symlink",
                "/var/run/postgresql/.s.PGSQL.5432",
                "/tmp/.s.PGSQL.5432",  # noqa: S108 - where libpq looks for the socket, in the guest
            ]
        )

    # --- main entry ----------------------------------------------------------

    def execute(self, spec: ExecutionSpec) -> bool:  # noqa: PLR0912, PLR0915 - sequential argv assembly, splitting it would obscure the isolation logic
        """Translate the spec into a bwrap argv and execute the agent."""
        host_home = Path.home().resolve()

        # Pre-create system bind points in playground
        for path_suffix in [
            ".fonts",
            ".local/share/fonts",
            ".npm-global",
            ".local/bin",
            ".opencode/bin",
            ".rustup",
            ".cargo/bin",
            ".local/share/Odoo",
            ".local/share/claude",
        ]:
            (spec.playground / path_suffix).mkdir(parents=True, exist_ok=True)

        # Pre-create the mount point for the approved database's filestore so the
        # nested --bind-try target exists inside the playground.
        if spec.odoo_filestore is not None:
            (spec.playground / spec.odoo_filestore.relative_to(host_home)).mkdir(parents=True, exist_ok=True)

        cmd: list[str] = [
            "bwrap",
            "--dir",
            "/home",
            "--dir",
            str(host_home),
            "--bind",
            str(spec.playground),
            str(host_home),
        ]

        # Env (Linux gets XDG_RUNTIME_DIR for IDE IPC)
        env = dict(spec.env)
        env.setdefault("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")
        for key, val in env.items():
            cmd.extend(["--setenv", key, val])

        # Pre-create top-level dirs needed for arbitrary binds (e.g. /opt, /srv)
        top_dirs = {
            "/home",
            "/tmp",  # noqa: S108 - a bind point to pre-create in the guest, not a file to write
            "/dev",
            "/proc",
            "/sys",
            "/run",
            "/etc",
            "/var",
            "/usr",
            "/bin",
            "/sbin",
            "/lib",
            "/lib64",
        }
        for _, dst, _, _ in spec.final_binds:
            if dst.is_absolute():
                td = f"/{dst.parts[1]}"
                if td not in top_dirs:
                    cmd.extend(["--dir", td])
                    top_dirs.add(td)

        self._prepare_odev_config(spec.playground, host_home)
        self._add_system_binds(
            cmd, host_home, spec.sandbox_tmp, spec.cwd, spec.odoo_filestore, filtered=spec.net is not None
        )
        if spec.net is None:
            cmd.append("--share-net")
        else:
            # A network namespace of its own: the relay in front of the agent, through the
            # sockets of this folder, is its only way out (see common.netproxy).
            cmd.extend(["--bind", str(spec.net.shared_dir), str(spec.net.shared_dir)])
            cmd.extend(["--info-fd", "4"])

        # Postgres socket exposure (proxy_dir is created and populated by PostgresSandbox)
        if spec.pg_process is not None:
            self._add_postgres_socket_binds(cmd, spec.proxy_dir)

        self._add_agent_install_binds(cmd, spec.agent_program or spec.agent_cmd[0], host_home)
        self._apply_final_bindings(cmd, spec, host_home)
        self._prepare_agent_config(
            spec.playground,
            # The working folders only (read-write, primary): trusting a folder also turns on
            # its hooks and project settings, which the read-only references must not have.
            [str(dst) for src, dst, _, primary in spec.final_binds if src != host_home and primary],
            host_home,
        )

        cmd.extend(["--", *spec.agent_cmd])

        if not self._display_sandbox_warning(
            binds=spec.final_binds,
            agent_dirs=spec.agent_dirs,
            agent_ro_dirs=spec.agent_ro_dirs,
            agent_overlay_dirs=spec.agent_overlay_dirs,
            overlay_binds=spec.overlay_binds,
            database=spec.database,
            db_user=spec.db_user,
            ephemeral_pg=spec.pg_process is not None,
            active_venv_path=spec.active_venv_path,
            odoo_filestore=spec.odoo_filestore,
            primary_dirs=spec.primary_dirs,
            mcp_servers=spec.mcp_servers,
        ):
            self._terminate_pg(spec.pg_process)
            self._cleanup_paths([spec.playground, spec.sandbox_tmp, spec.proxy_dir, spec.pg_data_dir])
            return False

        if not self.headless:
            logger.info(f"Starting Project-wide AI execution ({self.cli})")

        from odev.common import bash  # noqa: PLC0415 - deferred, importing it at module level cycles through odev

        returncode = 0
        home_before = self._snapshot_files(spec.playground)
        try:
            # To prevent secrets (like API keys) from appearing in process listings (ps),
            # we write the bwrap arguments to a temporary protected file and pass them
            # to bwrap via a file descriptor using shell redirection.
            with (
                tempfile.NamedTemporaryFile(mode="wb", prefix="odev-ai-args-", delete=True) as f,
                tempfile.NamedTemporaryFile(mode="wb", prefix="odev-ai-seccomp-", delete=True) as filter_file,
            ):
                os.chmod(f.name, 0o600)
                # bwrap --args expects null-separated arguments.
                # We ONLY put secrets in the FD to avoid "usage: bwrap" errors
                # on complex option sets (e.g. including --), while still keeping
                # secrets out of 'ps' listings.
                for key, val in spec.secrets:
                    f.write(f"--setenv\0{key}\0{val}\0".encode())
                f.flush()

                cmd_str = " ".join(shlex.quote(str(x)) for x in cmd[1:])
                # We use FD 3 for the arguments.
                # --clearenv first: the agent gets the environment built for it, not the user's.
                head, redirects = "bwrap --clearenv", f" 3<{shlex.quote(f.name)}"
                if seccomp.supported():
                    # No typing into the user's terminal (see `seccomp`): bwrap reads the filter on FD 5.
                    filter_file.write(seccomp.tty_injection_filter())
                    filter_file.flush()
                    head += " --seccomp 5"
                    redirects += f" 5<{shlex.quote(filter_file.name)}"
                full_cmd = f"{head} --args 3 {cmd_str}{redirects}"
                if spec.net is not None:
                    # bwrap writes the sandbox's pid there: the proxy reads its listening ports.
                    full_cmd += f" 4>{shlex.quote(str(spec.net.info_file))}"
                logger.debug(f"Running sandbox command: {full_cmd}")

                self._follow_logins(spec.playground, host_home)
                bash.run(full_cmd)
        except subprocess.CalledProcessError as error:
            returncode = error.returncode
            supported, message = _check_bwrap_support()
            if not supported:
                console.print(f"\n[bold red]Error:[/] {message}")
                returncode = 1
        except Exception as e:  # noqa: BLE001 - whatever the agent died of, the cleanup below still has to run
            logger.error(f"Failed to run {self.cli}: {e}")
            returncode = 1
        finally:
            self._after_session(spec, host_home, home_before)

        return returncode == 0


__all__ = ["BwrapSandbox"]
