"""macOS sandbox backend backed by Seatbelt (`sandbox-exec`).

Generates an SBPL profile from the `ExecutionSpec` and runs the agent through
`sandbox-exec -f profile.sb`. Secrets are passed via a 0600 env file sourced by a
tiny launcher script, mirroring how the bwrap backend keeps secrets out of `ps`.

Profile model: FILES AND NETWORK DENIED BY DEFAULT, the rest allowed.

- Files: nothing is read or written unless listed: the system, the tools the
  agent runs (read-only), the folders of the run, the session's temporary home
  and scratch folder. ``HOME`` is the temporary home, as on Linux: the agent's
  configuration is a copy there, its conversations are links to their folder.
- Network: only the session's proxy, on the host's loopback with a password of
  its own (see ``NetSession(loopback=True)``), the PostgreSQL socket of the
  session, and the loopback (an Odoo the agent starts, and Chrome reaching it).

Caveats vs. bwrap:
- Seatbelt cannot HIDE files; metadata (names, sizes) stays readable everywhere,
  as path lookups need it.
- No namespaces: the loopback is the host's. A service listening there is
  reachable from the sandbox.
- Other operations (mach lookups, IPC) stay allowed: Cocoa/Foundation deadlock
  silently on `mach_msg` to system daemons rather than failing fast. A daemon
  reached that way could act outside the profile (the Keychain does, for logins).

Not run until it has been checked on a Mac: see `SeatbeltSandbox.check_support`.
"""

import contextlib
import os
import shlex
import shutil
import stat
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlsplit

from odev.common.console import console
from odev.common.logging import logging

from .base import (
    PROTECTED_DESK_DIRS_RELATIVE,
    ExecutionSpec,
    Sandbox,
    collect_git_protection_binds,
)
from .git_aftercare import protected_git_dirs


logger = logging.getLogger(__name__)


SANDBOX_EXEC = "/usr/bin/sandbox-exec"

MACOS_NOT_CONFINED = (
    "The AI sandbox is not available on macOS yet: its protection of your files and network has "
    "not been checked on a Mac. Use a Linux computer meanwhile."
)

TRY_ENV = "ODEV_AI_MACOS_SANDBOX_TRY"
"""Set to 1 to run the macOS sandbox while it is being checked (see the README)."""

SIGABRT_EXIT_CODE = 134
"""Exit code of an agent killed by SIGABRT.

On macOS this is what a profile too strict for the dynamic linker looks like from the
outside: the process aborts before `main()`, so nothing it would have printed is there
to read.
"""


# ---------------------------------------------------------------------------
# Sandbox policy — keep these lists self-explanatory; they ARE the policy.
# ---------------------------------------------------------------------------

#: System paths the agent reads (never writes): the OS, its frameworks and tools, and the
#: package managers' prefixes (Homebrew, MacPorts).
READ_SYSTEM_SUBPATHS: tuple[str, ...] = (
    "/System",
    "/Library",
    "/usr",
    "/bin",
    "/sbin",
    "/Applications",
    "/opt",
    "/private/etc",
    "/private/var/db/timezone",
    "/private/var/db/dyld",
    "/private/var/select",
    "/dev",
)

#: Single system files read through a link (``/etc`` is ``/private/etc``).
READ_SYSTEM_LITERALS: tuple[str, ...] = ("/", "/etc", "/var", "/tmp", "/private", "/private/var")  # noqa: S108

#: The user's tools, read-only: what Linux binds read-only into the sandbox's home.
READ_HOME_RELATIVE: tuple[str, ...] = (
    ".gitconfig",
    ".npm-global",
    ".local/bin",
    ".local/share/claude",
    ".opencode/bin",
    ".rustup",
    ".cargo/bin",
)

#: Paths under $HOME that hold credentials, browsing history, or private
#: communications: never read nor written, whatever folder of the run holds them.
#:
#: NOTE: ~/Library/Keychains is not readable either: the agents log in through
#: the Keychain daemon (securityd), which the profile lets them reach.
DENY_USER_SECRETS_RELATIVE: tuple[str, ...] = (
    ".ssh",
    ".aws",
    ".gnupg",
    ".docker",
    ".kube",
    ".netrc",
    ".pypirc",
    ".npmrc",
    "Library/Cookies",
    "Library/Keychains",
    "Library/Mail",
    "Library/Messages",
    "Library/Safari",
    *PROTECTED_DESK_DIRS_RELATIVE,
)

#: Literal device nodes / pipes the agent ALWAYS gets RW access to. Standard
#: POSIX tools redirect to these and break loudly if they're denied.
ALWAYS_RW_LITERALS: tuple[str, ...] = (
    "/dev/null",
    "/dev/zero",
    "/dev/random",
    "/dev/urandom",
    "/dev/dtracehelper",
    "/dev/tty",
    "/dev/stdin",
    "/dev/stdout",
    "/dev/stderr",
)


def _sbpl_quote(path: str) -> str:
    """Quote a path for safe inclusion in an SBPL string literal."""
    # SBPL strings are double-quoted; escape backslashes and quotes.
    escaped = path.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _expand_paths(paths: list[str | Path]) -> list[str]:
    """Expand each path into both its literal form AND its realpath.

    macOS `sandbox-exec` evaluates `subpath` rules against the canonicalized
    path, so a rule on `/var/folders/...` does NOT cover `/private/var/folders/...`
    (which is what the kernel actually sees). Emitting both forms keeps the
    rule effective regardless of which symlink form the agent uses at access
    time.
    """
    expanded: list[str] = []
    for p in paths:
        path_obj = Path(p)
        expanded.append(str(path_obj))
        try:
            resolved = str(path_obj.resolve())
            if resolved != str(path_obj):
                expanded.append(resolved)
        except OSError:
            pass
    return list(dict.fromkeys(expanded))


def _url_password(value: str) -> str | None:
    """The password of ``value`` when it is a URL holding one."""
    if "://" not in value:
        return None
    try:
        return urlsplit(value).password
    except ValueError:
        return None


def _check_seatbelt_support() -> tuple[bool, str]:
    """Verify that we can actually call sandbox-exec on this macOS host."""
    if not Path(SANDBOX_EXEC).exists():
        return False, (
            f"`sandbox-exec` not found at {SANDBOX_EXEC}. The AI sandbox requires the macOS\n"
            "Seatbelt sandbox tool, which ships with the OS."
        )
    try:
        # Run a no-op profile to verify sandbox-exec is functional.
        subprocess.run(  # noqa: S603 - a fixed argv, nothing of the caller's in it
            [SANDBOX_EXEC, "-p", "(version 1)(allow default)", "/usr/bin/true"],
            check=True,
            capture_output=True,
            timeout=2,
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as e:
        stderr = getattr(e, "stderr", b"").decode() if getattr(e, "stderr", None) else str(e)
        return False, f"sandbox-exec self-test failed: {stderr.strip()}"
    else:
        return True, ""


class SeatbeltSandbox(Sandbox):
    """macOS sandbox backend using Apple's `sandbox-exec` (Seatbelt)."""

    @classmethod
    def check_support(cls) -> tuple[bool, str]:
        # The profile denies by default, but has not been run on a Mac yet: a rule too wide would
        # go unseen. Off for everyone until then, but for whoever tries it on purpose.
        if os.environ.get(TRY_ENV) != "1":
            return False, MACOS_NOT_CONFINED
        return _check_seatbelt_support()

    @classmethod
    def check_seatbelt(cls) -> tuple[bool, str]:
        """Whether sandbox-exec works on this Mac, for the profile that will replace this one."""
        return _check_seatbelt_support()

    def _platform_note(self) -> str:
        return (
            "On macOS, the Seatbelt backend denies files and network by default: the agent reads the "
            "system, its tools and the folders of this run, writes only to those folders and its temporary "
            "home, and reaches the internet only through the network filter. Unlike on Linux, it can still "
            "reach the services listening on this machine's loopback, and see the names and sizes of files."
        )

    # --- helpers -------------------------------------------------------------

    def _setup_chrome_wrapper(self, sandbox_tmp: Path) -> Path:
        """Create a Chrome wrapper script that probes common macOS browser locations."""
        wrapper = sandbox_tmp / "odoo-chrome-wrapper"
        wrapper.write_text(
            "#!/bin/bash\n"
            "candidates=(\n"
            '    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"\n'
            '    "/Applications/Google Chrome Beta.app/Contents/MacOS/Google Chrome Beta"\n'
            '    "/Applications/Chromium.app/Contents/MacOS/Chromium"\n'
            '    "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge"\n'
            ")\n"
            'for real in "${candidates[@]}"; do\n'
            '    if [ -x "$real" ]; then\n'
            '        exec "$real" \\\n'
            "            --font-render-hinting=none \\\n"
            "            --force-device-scale-factor=1 \\\n"
            "            --disable-font-subpixel-positioning \\\n"
            "            --hide-scrollbars \\\n"
            "            --window-size=1366,768 \\\n"
            '            "$@"\n'
            "    fi\n"
            "done\n"
            'echo "Chrome not found" >&2\n'
            "exit 1\n"
        )
        wrapper.chmod(0o755)
        return wrapper

    def _collect_paths(self, spec: ExecutionSpec, host_home: Path) -> tuple[list[str], list[str], list[str]]:
        """Return what the agent reads only, what it reads and writes, and the device nodes it writes."""
        read: list[str | Path] = [
            *READ_SYSTEM_SUBPATHS,
            *(host_home / rel for rel in READ_HOME_RELATIVE),
            # odev's Python and the active virtualenv: the agent runs them.
            sys.prefix,
            *([spec.active_venv_path] if spec.active_venv_path else []),
            *spec.agent_ro_dirs,
            # No throwaway layer on macOS: read-only, except the cache (see `_link_home`).
            *(d for d in spec.agent_overlay_dirs if d != host_home / ".cache"),
            *([spec.odoo_filestore] if spec.odoo_filestore else []),
        ]
        if spec.net is not None:
            read.append(spec.net.shared_dir)  # its CA bundle
        if executable := shutil.which(str(spec.agent_cmd[0])) if spec.agent_cmd else None:
            read.append(Path(executable).resolve().parent)
        write: list[str | Path] = [spec.sandbox_tmp, spec.playground, *spec.agent_dirs]
        for src, dst, ro, _primary in spec.final_binds:
            (read if ro else write).extend([src, dst])
        if spec.pg_process is not None:
            # The socket's folder only: the data dir holds the cluster's configuration (pg_hba.conf,
            # archive_command...), which the postgres running on the host would obey.
            write.append(spec.proxy_dir)
        return _expand_paths(read), _expand_paths(write), _expand_paths(list(ALWAYS_RW_LITERALS))

    @staticmethod
    def _link_home(spec: ExecutionSpec, host_home: Path) -> None:
        """Link the agent's folders of the real home into its temporary one, where it looks for them.

        ``HOME`` is the temporary home: its conversations, the skills and the tools of the home
        (bound in place on Linux) are links to the real folders, which the profile allows.
        """
        cache = host_home / ".cache"
        for d in [*spec.agent_dirs, *spec.agent_ro_dirs, *spec.agent_overlay_dirs]:
            if d == cache or not d.is_relative_to(host_home):
                continue
            link = spec.playground / d.relative_to(host_home)
            if link.exists() or link.is_symlink():
                continue
            with contextlib.suppress(OSError):
                link.parent.mkdir(parents=True, exist_ok=True)
                link.symlink_to(d, target_is_directory=True)

    def _build_profile(self, spec: ExecutionSpec, host_home: Path) -> str:
        """Generate the SBPL profile for this execution (see the module docstring)."""
        read, write, devices = self._collect_paths(spec, host_home)
        secrets = _expand_paths([host_home / rel for rel in DENY_USER_SECRETS_RELATIVE])
        lines: list[str] = [
            "(version 1)",
            ";; Everything but files and the network: Apple's frameworks deadlock on a denied mach_msg.",
            "(allow default)",
            "(deny file-read* file-write*)",
            ";; Names and sizes, for path lookups (realpath, getcwd).",
            "(allow file-read-metadata)",
        ]
        lines.extend(f"(allow file-read* (literal {_sbpl_quote(p)}))" for p in READ_SYSTEM_LITERALS)
        lines.extend(f"(allow file-read* (subpath {_sbpl_quote(p)}))" for p in read)
        lines.extend(f"(allow file-read* file-write* (literal {_sbpl_quote(p)}))" for p in devices)
        lines.extend(f"(allow file-read* file-write* (subpath {_sbpl_quote(p)}))" for p in write)
        lines.append(";; Last: the last matching rule wins, no folder of the run lifts these.")
        lines.extend(f"(deny file-read* file-write* (subpath {_sbpl_quote(p)}))" for p in secrets)
        for src, dst, ro in collect_git_protection_binds(spec.final_binds):
            if ro:
                rule = "subpath" if src.is_dir() else "literal"
                lines.extend(f"(deny file-write* ({rule} {_sbpl_quote(p)}))" for p in _expand_paths([dst]))
        lines.extend(self._network_rules(spec))
        return "\n".join(lines) + "\n"

    @staticmethod
    def _network_rules(spec: ExecutionSpec) -> list[str]:
        """Without the filter, the network as the host has it; with it, the proxy and the loopback only."""
        if spec.net is None:
            return []
        rules = [
            "(deny network-outbound)",
            # The loopback: the proxy, an Odoo the agent starts and the Chrome of its tours.
            '(allow network-outbound (remote ip "localhost:*"))',
        ]
        if spec.pg_process is not None:
            rules.append(f"(allow network-outbound (remote unix-socket (subpath {_sbpl_quote(str(spec.proxy_dir))})))")
        return rules

    def _write_secrets(self, sandbox_tmp: Path, secrets: list[tuple[str, str]]) -> Path | None:
        """Write secrets to a 0600 env file. Returns the path or None if no secrets."""
        if not secrets:
            return None
        env_file = sandbox_tmp / "secrets.env"
        # Build content: KEY=VAL with single-quoted values (escape embedded single quotes)
        body_lines: list[str] = []
        for key, val in secrets:
            quoted = "'" + val.replace("'", "'\\''") + "'"
            body_lines.append(f"export {key}={quoted}")
        env_file.write_text("\n".join(body_lines) + "\n")
        env_file.chmod(stat.S_IRUSR | stat.S_IWUSR)
        return env_file

    def _write_launcher(
        self,
        sandbox_tmp: Path,
        secrets_file: Path | None,
        env: dict[str, str],
        cwd: str,
    ) -> Path:
        """Write a small POSIX shell launcher that loads secrets/env then execs the agent.

        Using a launcher keeps secrets off the sandbox-exec argv (which would be
        visible in `ps`). When `ODEV_AI_SANDBOX_DEBUG=1` is set, the launcher
        echoes each step so a hang can be located precisely.
        """
        launcher = sandbox_tmp / "launcher.sh"
        debug = os.environ.get("ODEV_AI_SANDBOX_DEBUG") == "1"
        lines: list[str] = ["#!/bin/bash", "set -e"]
        if debug:
            lines.append("set -x")

        for key, val in env.items():
            quoted = "'" + val.replace("'", "'\\''") + "'"
            lines.append(f"export {key}={quoted}")

        if secrets_file is not None:
            quoted_secrets = shlex.quote(str(secrets_file))
            # Disable xtrace around the secrets source so debug mode never
            # echoes API/GitHub tokens to the terminal.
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

    @staticmethod
    def _split_secret_env(env: dict[str, str], secrets: list[tuple[str, str]]) -> tuple[dict, list]:
        """Move the variables holding a password (the proxy URL's) from the plain env to the secrets.

        The launcher exports the plain env under ``set -x`` in debug mode, a trace people paste into
        bug reports; the secrets file is sourced with the trace off.
        """
        moved = {k: v for k, v in env.items() if _url_password(v)}
        plain = {k: v for k, v in env.items() if k not in moved}
        return plain, [*secrets, *moved.items()]

    @staticmethod
    def _temp_env(spec: ExecutionSpec) -> dict[str, str]:
        """The agent's temporary folder, in the run's scratch folder, which the profile lets it write.

        The profile does not open ``/tmp``: without these, tools fall back to it and fail (Claude
        Code: ``/tmp/claude-<uid>``). A subfolder, not the scratch folder itself, which also holds
        the launcher, the profile and the secrets file.
        """
        tmp = spec.sandbox_tmp / "tmp"
        tmp.mkdir(mode=0o700, exist_ok=True)
        return {"TMPDIR": str(tmp), "CLAUDE_CODE_TMPDIR": str(tmp)}

    # --- main entry ----------------------------------------------------------

    def execute(self, spec: ExecutionSpec) -> bool:  # noqa: PLR0915 - sequential profile assembly, splitting it would obscure the isolation logic
        """Generate a Seatbelt profile, then run the agent under sandbox-exec."""
        host_home = Path.home().resolve()

        # Set up wrappers and env
        chrome_wrapper = self._setup_chrome_wrapper(spec.sandbox_tmp)

        env = dict(spec.env)
        env["ODOO_BROWSER_BIN"] = str(chrome_wrapper)
        # Postgres ephemeral cluster: tell client tools where the socket lives
        if spec.pg_process is not None:
            env["PGHOST"] = str(spec.proxy_dir)

        # The temporary home, as on Linux: the configuration copied there, the rest linked.
        env["HOME"] = str(spec.playground)
        env.update(self._temp_env(spec))
        self._prepare_odev_config(spec.playground, host_home)
        self._prepare_agent_config(
            spec.playground,
            # The working folders only (read-write, primary): trusting a folder also turns on
            # its hooks and project settings, which the read-only references must not have.
            [str(dst) for src, dst, _, primary in spec.final_binds if src != host_home and primary],
            host_home,
        )

        self._link_home(spec, host_home)
        self._git_protected = protected_git_dirs(collect_git_protection_binds(spec.final_binds))

        env, secrets = self._split_secret_env(env, spec.secrets)
        secrets_file = self._write_secrets(spec.sandbox_tmp, secrets)
        launcher = self._write_launcher(spec.sandbox_tmp, secrets_file, env, spec.cwd)
        profile = self._build_profile(spec, host_home)
        profile_path = spec.sandbox_tmp / "profile.sb"
        profile_path.write_text(profile)
        profile_path.chmod(0o600)

        if not self._display_sandbox_warning(
            binds=spec.final_binds,
            agent_dirs=spec.agent_dirs,
            agent_ro_dirs=spec.agent_ro_dirs,
            agent_overlay_dirs=spec.agent_overlay_dirs,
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

        cmd = [
            SANDBOX_EXEC,
            "-f",
            str(profile_path),
            "/bin/bash",
            str(launcher),
            *[str(x) for x in spec.agent_cmd],
        ]
        full_cmd = " ".join(shlex.quote(str(x)) for x in cmd)
        logger.debug("Running sandbox command: %s", full_cmd)
        logger.debug("Profile: %s", profile_path)
        logger.debug("Launcher: %s", launcher)

        # Hand off to odev's bash.run helper, which already sets up a raw TTY
        # the way bwrap does on Linux — interactive TUIs (claude, agy) need
        # that to render correctly.
        from odev.common import bash  # noqa: PLC0415 - deferred, importing it at module level cycles through odev

        returncode = 0
        keep_artifacts = False
        home_before = self._snapshot_files(spec.playground)
        try:
            self._follow_logins(spec.playground, host_home)
            bash.run(full_cmd)
        except subprocess.CalledProcessError as error:
            returncode = error.returncode
        except KeyboardInterrupt:
            returncode = 130
        except Exception as e:  # noqa: BLE001 - whatever the agent died of, the cleanup below still has to run
            logger.error(f"Failed to run {self.cli}: {e}")
            returncode = 1

        if returncode != 0:
            # SIGABRT (134) usually means the SBPL profile is too restrictive
            # and the dynamic linker aborted before main(). Keep artifacts so
            # the user can re-run sandbox-exec manually for diagnostics.
            keep_artifacts = True
            console.print(
                f"\n[bold red]AI agent exited with code {returncode}.[/]\n"
                f"  Profile:  {profile_path}\n"
                f"  Launcher: {launcher}\n"
                f"Re-run manually to inspect: "
                f"sandbox-exec -f {shlex.quote(str(profile_path))} "
                f"/bin/bash {shlex.quote(str(launcher))} {shlex.quote(str(spec.agent_cmd[0])) if spec.agent_cmd else ''}"
            )
            if returncode == SIGABRT_EXIT_CODE:
                console.print(
                    f"[yellow]Exit {SIGABRT_EXIT_CODE} (SIGABRT) typically indicates the Seatbelt profile is too "
                    "strict for the dynamic linker. Try expanding the read-only allowlist.[/]"
                )

        # Best-effort: ensure secrets file is gone even if launcher didn't run.
        if secrets_file is not None:
            # The launcher unlinks it too, and a failure here must not mask the exit code
            # the agent came back with.
            with contextlib.suppress(OSError):
                secrets_file.unlink(missing_ok=True)
        # On a failure, sandbox_tmp (the profile, the launcher) is kept to re-run it by hand.
        self._after_session(spec, host_home, home_before, keep_scratch=keep_artifacts)

        return returncode == 0


__all__ = ["SeatbeltSandbox"]
