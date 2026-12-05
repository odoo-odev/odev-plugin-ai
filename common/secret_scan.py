"""Scan what an agent is about to see for secrets, before it starts.

The scan is :command:`gitleaks` run on the working tree only (``--no-git``) with ``--redact``, and the
report keeps nothing but where a finding is and which rule matched: the secret itself, even masked,
never leaves this module.
"""

import json
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

from odev.common.logging import logging


logger = logging.getLogger(__name__)

REPORT_PREFIX = "ODEV_SECRET_SCAN"
"""Marker of the single stdout line carrying the machine-readable report."""

SCAN_TIMEOUT = 300
"""Seconds a scan of one path may take before it is given up on."""


@dataclass(frozen=True)
class Finding:
    """A suspected secret: which rule matched, and where. Never its value."""

    rule: str
    file: str
    line: int


class ScanError(Exception):
    """gitleaks could not scan a path."""


def gitleaks_available() -> bool:
    """Return True if the ``gitleaks`` executable can be found."""
    return shutil.which("gitleaks") is not None


def scan_path(path: str | Path) -> list[Finding]:
    """Scan one file or directory and return its findings, without any secret value."""
    command = [
        "gitleaks",
        "detect",
        "--no-git",
        "--redact",
        "--no-banner",
        "--log-level",
        "error",
        "--report-format",
        "json",
        "--report-path",
        "-",
        "--source",
        str(path),
    ]

    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=SCAN_TIMEOUT, check=False)  # noqa: S603
    except (OSError, subprocess.SubprocessError) as error:
        raise ScanError(f"{path}: {error}") from error

    # gitleaks exits 1 when it found leaks, which is a result and not a failure.
    if result.returncode not in (0, 1):
        raise ScanError(f"{path}: gitleaks exited with {result.returncode}")

    try:
        leaks = json.loads(result.stdout) if result.stdout.strip() else []
    except json.JSONDecodeError as error:
        raise ScanError(f"{path}: unreadable gitleaks report") from error

    return [
        Finding(rule=str(leak.get("RuleID", "")), file=str(leak.get("File", "")), line=int(leak.get("StartLine", 0)))
        for leak in leaks or []
    ]


def scan_paths(paths: list[str | Path]) -> tuple[list[Finding], list[str]]:
    """Scan every distinct existing path; return the findings and the paths that could not be scanned."""
    findings: list[Finding] = []
    failed: list[str] = []

    for path in dict.fromkeys(str(p) for p in paths):
        if not Path(path).exists():
            continue

        try:
            findings.extend(scan_path(path))
        except ScanError as error:
            logger.debug(error)
            failed.append(path)

    return findings, failed


def emit_report(status: str, scanned: list[str], findings: list[Finding], failed: list[str]) -> None:
    """Print the report as one ``ODEV_SECRET_SCAN {json}`` line on stdout, for a GUI to read.

    ``status`` is one of ``clean``, ``findings`` or ``unavailable`` (gitleaks is missing).
    """
    report = {
        "status": status,
        "scanned": scanned,
        "findings": [asdict(finding) for finding in findings],
        "failed": failed,
    }
    sys.stdout.write(f"{REPORT_PREFIX} {json.dumps(report, separators=(',', ':'))}\n")
    sys.stdout.flush()
