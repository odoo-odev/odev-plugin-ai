"""Scan what an agent is about to see for secrets, before it starts.

The scan is :command:`gitleaks` run on the working tree only (``--no-git``) with ``--redact``, and the
report keeps nothing but where a finding is and which rule matched: the secret itself, even masked,
never leaves this module.
"""

import json
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

from odev.common.logging import logging


logger = logging.getLogger(__name__)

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


def build_report(paths: list[str | Path]) -> dict:
    """Scan ``paths`` and return the report: what a command prints with ``--format json``.

    ``status`` is ``clean``, ``findings`` or ``unavailable`` (gitleaks is missing, nothing was scanned);
    ``failed`` lists the paths gitleaks could not scan.
    """
    scanned = list(dict.fromkeys(str(path) for path in paths if Path(path).exists()))

    if not gitleaks_available():
        return {"status": "unavailable", "scanned": [], "findings": [], "failed": []}

    findings, failed = scan_paths(scanned)
    return {
        "status": "findings" if findings else "clean",
        "scanned": scanned,
        "findings": [asdict(finding) for finding in findings],
        "failed": failed,
    }
