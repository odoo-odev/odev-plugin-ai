"""macOS sandbox backend backed by Seatbelt (`sandbox-exec`).

Generates an SBPL profile from the `ExecutionSpec` binds and runs the agent
through `sandbox-exec -f profile.sb`. Secrets are passed via a 0600 env file
sourced by a tiny launcher script, mirroring how the bwrap backend keeps
secrets out of `ps`.

Profile model: PERMISSIVE BASELINE WITH TARGETED DENIES (matches the model
used by Codex CLI / Claude Code on macOS). See `_build_profile` for the
exact policy.

Important caveats vs. bwrap:
- Seatbelt cannot HIDE files; it can only deny operations. Non-allowed paths
  return EPERM, but their existence/metadata may still be observable through
  parent-directory listings.
- There is no namespace unsharing: there's a single host filesystem with
  per-process MAC checks.
- A strict (deny default) allowlist for non-file primitives is impractical:
  Cocoa/Foundation apps deadlock silently on `mach_msg` to system daemons
  rather than failing fast. Non-file ops are therefore allowed broadly; the
  security boundary is enforced via file-write* deny rules.
"""

import contextlib
import os
import shlex
import stat
import subprocess
from pathlib import Path

from odev.common.console import console
from odev.common.logging import logging

from .base import (
    PROTECTED_DESK_DIRS_RELATIVE,
    ExecutionSpec,
    Sandbox,
    collect_git_protection_binds,
    seed_pre_commit_home,
    shielded_pre_commit_cache,
)


logger = logging.getLogger(__name__)


SANDBOX_EXEC = "/usr/bin/sandbox-exec"

MACOS_NOT_CONFINED = (
    "The AI sandbox does not protect your files on macOS yet: the agent could read all of them "
    "and reach any website. It is turned off until that is fixed. Use a Linux computer meanwhile."
)

SIGABRT_EXIT_CODE = 134
"""Exit code of an agent killed by SIGABRT.

On macOS this is what a profile too strict for the dynamic linker looks like from the
outside: the process aborts before `main()`, so nothing it would have printed is there
to read.
"""


# ---------------------------------------------------------------------------
# Sandbox policy — keep these lists self-explanatory; they ARE the policy.
# ---------------------------------------------------------------------------

#: Absolute paths the agent must never modify. Modifying any of these would
#: compromise the host OS (system binaries, frameworks, package managers).
DENY_SYSTEM_SUBPATHS: tuple[str, ...] = (
    "/System",
    "/Library",
    "/usr",
    "/bin",
    "/sbin",
    "/Applications",
    "/private/etc",
    "/private/var/db",
    "/private/var/log",
    "/opt",
)

#: Paths under $HOME that hold credentials, browsing history, or private
#: communications. Resolved relative to the running user's home dir.
#:
#: NOTE: ~/Library/Keychains is INTENTIONALLY NOT here. macOS apps (claude,
#: agy, …) authenticate to their LLM provider via Keychain; blocking
#: writes silently breaks /login flows. The Keychain has its own per-app
#: ACL system anyway.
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
    "Library/Mail",
    "Library/Messages",
    "Library/Safari",
    # Git's global config: git on the host runs the commands it names (core.sshCommand…).
    ".gitconfig",
    ".config/git",
    *PROTECTED_DESK_DIRS_RELATIVE,
)

#: Subpaths the agent ALWAYS gets RW access to, regardless of the spec.
ALWAYS_RW_SUBPATHS: tuple[str, ...] = (
    "/private/tmp",
    "/tmp",  # noqa: S108 - a subpath the profile allows writes to, not a file this writes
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
        # The profile still allows by default: the agent would read every file of the user and
        # reach any host. No run until it denies by default and has been checked on a Mac.
        return False, MACOS_NOT_CONFINED

    @classmethod
    def check_seatbelt(cls) -> tuple[bool, str]:
        """Whether sandbox-exec works on this Mac, for the profile that will replace this one."""
        return _check_seatbelt_support()

    def _platform_note(self) -> str:
        return (
            "On macOS, the Seatbelt backend uses a permissive baseline with targeted denies "
            "(matches Codex CLI's model). The agent CAN read your files and CAN write to "
            "most of $HOME. The agent CANNOT write to: the OS, /Applications, /opt/homebrew, "
            "~/.ssh, ~/.aws, ~/.gnupg, ~/.docker, ~/.kube, "
            "~/Library/{Cookies,Mail,Messages,Safari}, or .netrc/.pypirc/.npmrc."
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

    def _collect_rw_paths(
        self,
        spec: ExecutionSpec,
    ) -> tuple[list[str], list[str]]:
        """Compute the (rw_subpaths, rw_literals) the agent legitimately needs.

        Sourced from:
        - the always-RW constants (sandbox tmp scratch, devnodes);
        - the spec's RW binds (workspace + extra_bind_dirs the user passed);
        - agent state dirs/files (~/.claude, ~/.cache, …);
        - the ephemeral postgres socket + data dir, when applicable;
        """
        rw_raw: list[str | Path] = [
            spec.sandbox_tmp,
            spec.playground,
            *ALWAYS_RW_SUBPATHS,
        ]
        rw_literals: list[str | Path] = list(ALWAYS_RW_LITERALS)

        for src, dst, ro, _primary in spec.final_binds:
            if not ro:
                rw_raw.extend([dst, src])

        rw_raw.extend(spec.agent_dirs)
        rw_raw.extend(f for f in spec.agent_files if f.exists())

        if spec.pg_process is not None:
            # The socket's folder only: the data dir holds the cluster's configuration (pg_hba.conf,
            # archive_command...), which the postgres running on the host would obey.
            rw_raw.append(spec.proxy_dir)

        return _expand_paths(rw_raw), _expand_paths(rw_literals)

    def _build_profile(
        self,
        spec: ExecutionSpec,
        host_home: Path,
        chrome_wrapper: Path,
        secrets_file: Path | None,
        launcher: Path,
    ) -> str:
        """Generate the SBPL profile for this execution.

        See module docstring for the policy rationale and the module-level
        DENY_*/ALWAYS_RW_* constants for the actual policy lists.
        """
        rw_subpaths, rw_lit = self._collect_rw_paths(spec)
        deny_system = _expand_paths(list(DENY_SYSTEM_SUBPATHS))
        deny_secrets = _expand_paths([host_home / rel for rel in DENY_USER_SECRETS_RELATIVE])

        lines: list[str] = [
            "(version 1)",
            ";; Permissive baseline — everything allowed by default. Strictness",
            ";; comes from targeted (deny file-write* ...) rules below. This",
            ";; matches the model used by Codex CLI / Claude Code on macOS.",
            "(allow default)",
            "",
            ";; --- Block writes to the OS itself --------------------------",
        ]
        lines.extend(f"(deny file-write* (subpath {_sbpl_quote(p)}))" for p in deny_system)

        lines.append("")
        lines.append(";; --- Re-allow writes the agent legitimately needs -----------")
        lines.append(";; (these override the broader denies above for paths inside them)")
        lines.extend(f"(allow file-write* (literal {_sbpl_quote(lit)}))" for lit in rw_lit)
        lines.extend(f"(allow file-write* (subpath {_sbpl_quote(p)}))" for p in rw_subpaths)

        lines.append("")
        lines.append(";; --- Block writes to user credentials & private comms -------")
        lines.append(";; (after the allows: the last matching rule wins, so a writable parent")
        lines.append(";; folder, the home or ~/.config, can never lift them)")
        lines.extend(f"(deny file-write* (subpath {_sbpl_quote(p)}))" for p in deny_secrets)
        if pre_commit := shielded_pre_commit_cache(host_home, spec.agent_dirs):
            # Its hook environments run on the host at the next commit: the agent uses a copy.
            lines.extend(f"(deny file-write* (subpath {_sbpl_quote(p)}))" for p in _expand_paths([pre_commit]))

        git_ro_binds = [(src, dst) for src, dst, ro in collect_git_protection_binds(spec.final_binds) if ro]
        if git_ro_binds:
            lines.append("")
            lines.append(";; --- Block writes to git hooks and config ------------------")
            for src, dst in git_ro_binds:
                rule = "subpath" if src.is_dir() else "literal"
                lines.extend(
                    f"(deny file-write* ({rule} {_sbpl_quote(expanded)}))" for expanded in _expand_paths([dst])
                )

        return "\n".join(lines) + "\n"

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

        if pre_commit := shielded_pre_commit_cache(host_home, spec.agent_dirs):
            # Read-only below (see `_build_profile`): a throwaway cache of its own, in sandbox_tmp.
            env["PRE_COMMIT_HOME"] = str(seed_pre_commit_home(pre_commit, spec.sandbox_tmp / "pre-commit"))

        self._prepare_odev_config(spec.playground, host_home)
        self._prepare_agent_config(
            spec.playground,
            # The working folders only (read-write, primary): trusting a folder also turns on
            # its hooks and project settings, which the read-only references must not have.
            [str(dst) for src, dst, _, primary in spec.final_binds if src != host_home and primary],
            host_home,
        )

        secrets_file = self._write_secrets(spec.sandbox_tmp, spec.secrets)
        launcher = self._write_launcher(spec.sandbox_tmp, secrets_file, env, spec.cwd)
        profile = self._build_profile(spec, host_home, chrome_wrapper, secrets_file, launcher)
        profile_path = spec.sandbox_tmp / "profile.sb"
        profile_path.write_text(profile)
        profile_path.chmod(0o600)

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
        try:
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
        self._end_pg(spec)
        if keep_artifacts:
            # Drop everything except sandbox_tmp (where profile/launcher live).
            self._cleanup_paths([spec.playground, spec.proxy_dir, spec.pg_data_dir])
        else:
            self._cleanup_paths([spec.playground, spec.sandbox_tmp, spec.proxy_dir, spec.pg_data_dir])

        return returncode == 0


__all__ = ["SeatbeltSandbox"]
