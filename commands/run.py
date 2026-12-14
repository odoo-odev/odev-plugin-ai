import contextlib
import os
import sys
from pathlib import Path

from odev.commands.database.run import RunCommand as BaseRunCommand
from odev.common import args
from odev.common.errors import CommandError
from odev.common.logging import logging

from odev.plugins.odev_plugin_ai.common.mixins import AICommandMixin


logger = logging.getLogger(__name__)

_SHOWN_CHANGES = 30
"""How many changed files are listed before asking to run them on the host."""

Snapshot = dict[Path, tuple[int, int, int, int]]
"""What each file was: its size, when it was written, when it last changed in any way, and its inode."""


def snapshot(folders: list[Path]) -> Snapshot:
    """Return what every file under ``folders`` is, links not followed.

    Its change time and inode with its size and date: a program can set a file's date back,
    not these. Every folder but ``.git`` is read, virtualenvs and caches too: what they hold
    runs like the rest.
    """
    files: Snapshot = {}
    for folder in folders:
        for dirpath, dirnames, filenames in os.walk(folder):
            dirnames[:] = [d for d in dirnames if d != ".git"]
            for name in filenames:
                path = Path(dirpath) / name
                with contextlib.suppress(OSError):
                    info = path.lstat()
                    files[path] = (info.st_size, info.st_mtime_ns, info.st_ctime_ns, info.st_ino)
    return files


def changed_files(before: Snapshot, after: Snapshot) -> list[tuple[Path, str]]:
    """Return the files added (+), changed (~) or removed (-) between two snapshots, by path."""
    changes = [(p, "+" if p not in before else "~") for p in after if before.get(p) != after[p]]
    changes += [(p, "-") for p in before if p not in after]
    return sorted(changes)


def drop_compiled(changes: list[tuple[Path, str]]) -> tuple[list[tuple[Path, str]], int]:
    """Delete the compiled Python files among ``changes``; return the other changes, and how many were deleted.

    Python runs a ``__pycache__/*.pyc`` in place of its source when it looks up to date, and
    nobody reviews one: Odoo compiles them again from the sources that were reviewed.
    """
    kept, dropped = [], 0
    for path, kind in changes:
        if kind != "-" and path.suffix == ".pyc" and path.parent.name == "__pycache__":
            with contextlib.suppress(OSError):
                path.unlink()
            dropped += 1
        else:
            kept.append((path, kind))
    return kept, dropped


class RunCommand(BaseRunCommand, AICommandMixin):
    """AI-enhanced run command."""

    _name = "run"

    ai = args.Flag(
        aliases=["--ai"],
        description="Use AI to run Odoo and fix issues if it fails.",
        default=False,
    )

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.run_buffer: list[str] = []

    def odoobin_progress(self, line: str):
        self.run_buffer.append(line)
        super().odoobin_progress(line)

    def _reset_cursor(self):
        """Move cursor to column 0 after PTY raw-mode streaming leaves it mid-line."""
        sys.stdout.write("\r\n")
        sys.stdout.flush()

    def _ensure_stop_after_init(self):
        """Inject --stop-after-init into odoo_args if not already present."""
        odoo_args = list(self.args.odoo_args or [])
        if "--stop-after-init" not in odoo_args and "--st" not in odoo_args:
            self.args.odoo_args = [*odoo_args, "--stop-after-init"]

    def _has_installation_errors(self) -> bool:
        """Return True if the buffer contains module installation errors despite a zero exit code."""
        return any("ERROR" in line or "CRITICAL" in line for line in self.run_buffer)

    def _build_cmd_to_run(self) -> str:
        """Build the odev run command string for use in AI prompts."""
        self._ensure_stop_after_init()
        argv = [a for a in self._argv if a not in ("--ai", "--stop-after-init", "--st")]
        return f"odev run {' '.join(argv)} --stop-after-init"

    def run(self):
        if not self.args.ai:
            return super().run()

        self._ensure_stop_after_init()

        has_demo = self._database_has_demo(self._database)
        is_neutralized = self._database_is_neutralized(self._database)

        if not has_demo or is_neutralized:
            # A "no" stops the agent: what it would change then runs against this very database.
            if not self._ensure_database_safety(self.database_name) and not self.args.yolo:
                logger.info("No AI agent on this database: running Odoo as usual.")
                super().run()
                return None
            self._run_ai_without_demo()
        else:
            self._run_ai_with_demo()
        return None

    def _run_ai_with_demo(self):
        """Demo data present: LLM can install and fix directly."""
        logger.info("Running Odoo locally before launching AI agent...")

        try:
            try:
                super().run()
            finally:
                self._reset_cursor()

            if self._has_installation_errors():
                logger.warning("Odoo exited cleanly but module errors detected. Launching AI agent...")
            else:
                logger.info("Odoo ran successfully! No AI intervention needed.")
                return
        except CommandError:
            logger.warning("Odoo failed. Capturing logs and launching AI agent...")

        cmd_to_run = self._build_cmd_to_run()
        log_file = Path(".odev-run-failures.log").resolve()
        log_file.write_text("\n".join(self.run_buffer))

        prompt = (
            f"I ran Odoo with the following command: `{cmd_to_run}`\n\n"
            f"The execution FAILED. I have captured the logs in the file: `{log_file.name}`\n\n"
            "Please:\n"
            f"1. Read `{log_file.name}` to understand why it failed (look for CRITICAL/ERROR/Traceback).\n"
            "2. Analyze the failures.\n"
            "   IMPORTANT: Your goal is to ensure the custom module(s) work correctly and integrate seamlessly with Odoo.\n"
            "   - If a failure is IN the custom module, fix it.\n"
            "   - If a standard Odoo core failure is caused by your changes or overrides in the custom module, "
            "you MUST fix it (e.g., by adapting the custom code or monkey-patching core logic within the custom module).\n"
            "   - If a standard Odoo core failure is UNRELATED to the custom module and NOT caused by your changes, "
            "DO NOT attempt to fix it.\n"
            "3. Fix the code for the custom module.\n"
            "4. Verify your fixes by running the command again (you can use --stop-after-init).\n"
            "5. Provide a summary of your changes."
        )

        self.run_ai_agent(prompt, database=self.database_name)

    def _run_ai_without_demo(self):
        """No demo data or neutralized (customer data): secure mode — only errors shared with LLM, loop until fixed."""
        logger.warning(
            "Customer data detected (no demo data or neutralized). Running in secure mode: "
            "only error logs will be shared with the AI agent."
        )

        cmd_to_run = self._build_cmd_to_run()

        iteration = 0
        while True:
            iteration += 1
            logger.info(f"Attempt {iteration}: Running Odoo...")
            self.run_buffer.clear()

            try:
                try:
                    super().run()
                finally:
                    self._reset_cursor()

                if self._has_installation_errors():
                    logger.warning(f"Attempt {iteration}: module errors detected despite clean exit.")
                else:
                    logger.info("Odoo ran successfully! No AI intervention needed.")
                    return
            except CommandError:
                logger.warning(f"Attempt {iteration} failed. Extracting errors for AI agent...")

            log_file = Path(".odev-run-errors.log").resolve()
            log_file.write_text("\n".join(self.run_buffer))

            prompt = (
                f"I ran Odoo with: `{cmd_to_run}` (attempt {iteration})\n\n"
                "SECURITY NOTICE: This database contains customer data (no demo data). "
                "Do NOT run odev or odoo-bin — the system will retry automatically after you finish.\n\n"
                f"Logs are in: `{log_file.name}`\n\n"
                "Please:\n"
                f"1. Read `{log_file.name}` and look for ERROR/CRITICAL/Traceback to understand the failure.\n"
                "2. Fix errors IN the custom module or caused by the custom module.\n"
                "   Do NOT fix unrelated Odoo core failures.\n"
                "3. Fix the code only. Do NOT run odev or odoo-bin.\n"
                "4. Provide a summary of your changes."
            )

            folders = [Path(d) for d in self._get_sandbox_dirs(None, self.args.version)]
            folders += [Path(d) for d in self.args.dirs]
            before = snapshot(folders)
            self.run_ai_agent(prompt, database=None, ephemeral_pg=False)

            # The next attempt runs the agent's code on this computer, against the customer's
            # database, outside the sandbox: never without showing what changed and asking.
            changes, compiled = drop_compiled(changed_files(before, snapshot(folders)))
            if compiled:
                logger.info(f"Removed {compiled} compiled Python file(s) the agent left: Odoo compiles them again.")
            if not changes:
                logger.info("The agent changed no file: not running Odoo again.")
                break
            shown = "\n".join(f"  {kind} {path}" for path, kind in changes[:_SHOWN_CHANGES])
            more = f"\n  … and {len(changes) - _SHOWN_CHANGES} more" if len(changes) > _SHOWN_CHANGES else ""
            logger.warning(
                f"The agent changed {len(changes)} file(s). Running Odoo again runs this code on your computer, "
                f"against the database {self.database_name!r}, outside the sandbox:\n{shown}{more}"
            )
            if not self.console.confirm("Review them first. Run Odoo again with these changes?", default=False):
                break
