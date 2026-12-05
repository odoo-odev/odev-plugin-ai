"""Scan folders and files for secrets, the way `odev ai` does before it starts an agent.

Usage::

    odev ai-scan                            # Scan the current directory
    odev ai-scan ~/project ~/Downloads/a.txt
    odev ai-scan ~/project --format json    # Print only the JSON report on stdout, logs go to stderr

Exit code: 0 nothing found, 1 secrets found, 2 gitleaks missing or a path could not be scanned.
"""

import contextlib
import json
import sys
from pathlib import Path

from odev.common import args
from odev.common.commands import Command
from odev.common.logging import logging

from odev.plugins.odev_plugin_ai.common.secret_scan import build_report


logger = logging.getLogger(__name__)

EXIT_CLEAN, EXIT_FINDINGS, EXIT_ERROR = 0, 1, 2


def exit_code(report: dict) -> int:
    """Return the exit code matching a report."""
    if report["status"] == "unavailable" or report["failed"]:
        return EXIT_ERROR

    return EXIT_FINDINGS if report["findings"] else EXIT_CLEAN


class AIScanCommand(Command):
    """Scan folders and files for secrets, without printing any secret value."""

    _name = "ai-scan"

    paths = args.String(description="Files or folders to scan, the current directory by default.", nargs="*")
    format = args.String(
        aliases=["--format"],
        description="'text' for people, 'json' for a script: only the report is printed on stdout.",
        default="text",
        choices=["text", "json"],
    )

    def run(self) -> None:
        as_json = self.args.format == "json"
        paths = [Path(path).expanduser().resolve() for path in self.args.paths or ["."]]

        # Logs are written on stdout by odev: keep stdout for the report alone.
        with contextlib.redirect_stdout(sys.stderr) if as_json else contextlib.nullcontext():
            report = build_report(paths)
            if not as_json:
                self._print_text(report)

        if as_json:
            sys.stdout.write(json.dumps(report, separators=(",", ":")) + "\n")

        if code := exit_code(report):
            sys.exit(code)

    @staticmethod
    def _print_text(report: dict) -> None:
        if report["status"] == "unavailable":
            logger.error("gitleaks is not installed (https://github.com/gitleaks/gitleaks#installing).")

        for path in report["failed"]:
            logger.error(f"Could not scan {path}.")

        for finding in report["findings"]:
            logger.warning(f"{finding['rule']}: {finding['file']}:{finding['line']}")

        if report["status"] == "clean":
            logger.info("No secret found.")
