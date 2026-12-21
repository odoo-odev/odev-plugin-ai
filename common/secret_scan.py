"""Scan what an agent is about to see for secrets, before it starts.

The scan is :command:`gitleaks` run on the working tree only (``--no-git``) with ``--redact``, and the
report keeps nothing but where a finding is and which rule matched: the secret itself, even masked,
never leaves this module.
"""

import json
import os
import re
import shutil
import subprocess
import tempfile
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from odev.common.logging import logging


logger = logging.getLogger(__name__)

SCAN_TIMEOUT = 300
"""Seconds a scan of one path may take before it is given up on."""

MAX_TARGET_MEGABYTES = 5
"""Files larger than this (compiled binaries, archives, dumps) are skipped."""

SKIPPED_DIRS = (
    r"\.git",
    "node_modules",
    "target",
    "dist",
    "build",
    r"\.next",
    r"\.nuxt",
    r"\.turbo",
    r"\.parcel-cache",
    r"\.cache",
    r"\.venv",
    "venv",
    "__pycache__",
    r"\.tox",
    r"\.pytest_cache",
    r"\.mypy_cache",
    r"\.ruff_cache",
    r"\.code-review-graph",
    r"\.complexipy_cache",
    r"\.import_linter_cache",
    r"\.pyscn",
    "coverage",
)
"""Build and dependency directories skipped so gitleaks does not stall on compiled artifacts."""

DEFAULT_CONFIG_TOML = (
    f"[extend]\nuseDefault = true\n\n[allowlist]\npaths = [\n  '''(^|/)({'|'.join(SKIPPED_DIRS)})(/|$).*''',\n]\n"
)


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
        "--max-target-megabytes",
        str(MAX_TARGET_MEGABYTES),
        "--source",
        str(path),
    ]

    env = os.environ.copy()
    has_custom_config = (
        "GITLEAKS_CONFIG" in env or "GITLEAKS_CONFIG_TOML" in env or (Path(path) / ".gitleaks.toml").is_file()
    )
    if not has_custom_config:
        env["GITLEAKS_CONFIG_TOML"] = DEFAULT_CONFIG_TOML

    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=SCAN_TIMEOUT, check=False, env=env)  # noqa: S603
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


def _dedupe_paths(paths: list[str | Path]) -> list[str]:
    """Return existing distinct paths, dropping any path already covered by an ancestor directory."""
    resolved_dirs: list[Path] = []
    kept: list[str] = []

    candidates: list[tuple[int, str, Path]] = []
    seen_raw: set[str] = set()
    for p in paths:
        raw = str(p)
        if raw in seen_raw:
            continue
        seen_raw.add(raw)
        path_obj = Path(raw)
        if not path_obj.exists():
            continue
        resolved = path_obj.resolve()
        candidates.append((len(resolved.parts), raw, resolved))

    # Process shallower paths first so parent directories filter out their descendants.
    for _, raw, resolved in sorted(candidates, key=lambda item: item[0]):
        if any(resolved == parent or resolved.is_relative_to(parent) for parent in resolved_dirs):
            continue
        kept.append(raw)
        if resolved.is_dir():
            resolved_dirs.append(resolved)

    return kept


def _skipped(name: str) -> bool:
    """Whether a directory is one of the build and dependency directories the scan leaves out."""
    return any(re.fullmatch(pattern, name) for pattern in SKIPPED_DIRS)


ODOO_CORE_REPOS = (
    "odoo/odoo",
    "odoo/enterprise",
    "odoo/design-themes",
    "odoo/upgrade",
    "odoo/upgrade-util",
    "odoo/industry",
)
"""Odoo source repositories whose committed tree holds public/shared source, not user secrets."""


def trusted_scan_roots(odev: object) -> list[Path]:
    """Return the directories whose git checkouts only need uncommitted and ignored files scanned.

    Covers odev's Odoo worktrees and the core Odoo repositories (``odoo``, ``enterprise``…), so
    working directly in them finishes in under a second instead of minutes while still catching
    ``.env`` files, local keys and uncommitted edits.
    """
    roots: list[Path] = []
    if worktrees := getattr(odev, "worktrees_path", None):
        roots.append(Path(worktrees))
    paths = getattr(getattr(odev, "config", None), "paths", None)
    if repos := getattr(paths, "repositories", None):
        repo_root = Path(repos)
        roots.extend(repo_root / name for name in ODOO_CORE_REPOS)
    if upgrade := getattr(paths, "upgrade", None):
        roots.append(Path(upgrade))
    return roots


def _git_root(directory: Path) -> Path | None:
    """Return the enclosing git checkout root if ``directory`` is at or inside one, else None."""
    current = directory.resolve()
    for candidate in (current, *current.parents):
        if (candidate / ".git").exists():
            return candidate
    return None


def _git_uncommitted(repository: Path, scope: Path | None = None) -> Iterator[Path]:
    """Yield the files of a git checkout that differ from its last commit: changed, new or ignored.

    Ignored files are kept on purpose: a ``.env`` or a key file is precisely what a ``.gitignore``
    keeps out of the repository, and what this scan is for. When ``scope`` is a subdirectory of
    ``repository``, only files under it are yielded.
    """
    command = [
        "git",
        "-C",
        str(repository),
        "status",
        "--porcelain=v1",
        "-z",
        "--untracked-files=all",
        "--ignored=matching",
        "--no-renames",
    ]
    if scope is not None:
        rel_scope = scope.resolve().relative_to(repository.resolve())
        if rel_scope != Path("."):
            command.extend(["--", rel_scope.as_posix()])
    try:
        result = subprocess.run(command, capture_output=True, check=False, timeout=SCAN_TIMEOUT)  # noqa: S603
    except (OSError, subprocess.SubprocessError) as error:
        raise ScanError(f"{repository}: {error}") from error

    if result.returncode:
        raise ScanError(f"{repository}: git status exited with {result.returncode}")

    for entry in result.stdout.decode(errors="surrogateescape").split("\0"):
        relative = Path(entry[3:].rstrip("/"))
        path = repository / relative
        # "XY " precedes every path; the parts left out are what gitleaks skips in a full scan.
        if len(entry) <= 3 or path.is_symlink() or any(_skipped(part) for part in relative.parts):  # noqa: PLR2004
            continue
        if path.is_dir():  # an ignored directory, listed as a whole
            yield from _uncommitted_files(path)
        elif path.is_file():
            yield path


def _uncommitted_files(directory: Path) -> Iterator[Path]:
    """Yield the files under ``directory`` that are not committed in a git checkout it holds.

    A checkout (or a subdirectory inside one) contributes only what differs from its last commit;
    anything outside a checkout is yielded whole. Skipped build directories and symlinks are left
    out, as gitleaks does.
    """
    if repo := _git_root(directory):
        yield from _git_uncommitted(repo, scope=directory)
        return

    for child in sorted(directory.iterdir()):
        if child.is_symlink():
            continue
        if child.is_dir():
            if not _skipped(child.name):
                yield from _uncommitted_files(child)
        elif child.is_file():
            yield child


def scan_uncommitted(directory: str | Path) -> list[Finding]:
    """Scan only the files of ``directory`` that its git checkouts do not hold committed.

    For a tree of trusted checkouts such as odev's Odoo worktrees: their committed code is the
    Odoo source, gigabytes that take gitleaks minutes to read and hold none of the user's secrets,
    while what was added or changed in them is checked as usual. The files are copied to a
    temporary folder so a single gitleaks run covers them all, then reported at their real path.
    """
    root = Path(directory)
    files = [file for file in _uncommitted_files(root) if file.stat().st_size <= MAX_TARGET_MEGABYTES * 1024 * 1024]

    if not files:
        return []

    with tempfile.TemporaryDirectory(prefix="odev-secret-scan-") as temporary:
        copy = Path(temporary)
        for file in files:
            target = copy / file.relative_to(root)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(file, target)

        findings = scan_path(copy)

    return [
        replace(finding, file=str(root / Path(finding.file).relative_to(copy)))
        if Path(finding.file).is_relative_to(copy)
        else finding
        for finding in findings
    ]


def _is_trusted(path: Path, trusted: list[Path]) -> bool:
    """Whether ``path`` is a directory inside, or at, one of the ``trusted`` roots."""
    resolved = path.resolve()
    return resolved.is_dir() and any(resolved.is_relative_to(root.resolve()) for root in trusted)


def scan_paths(
    paths: list[str | Path],
    trusted: list[Path] | None = None,
    *,
    uncommitted_git: bool = False,
) -> tuple[list[Finding], list[str]]:
    """Scan every distinct existing path; return the findings and the paths that could not be scanned.

    Descendants of an already-included directory are dropped and the rest are scanned in parallel. A
    directory under one of the ``trusted`` roots (or any directory when ``uncommitted_git`` is set)
    is scanned for its uncommitted and ignored files inside git checkouts, see
    :func:`scan_uncommitted`.
    """
    unique = _dedupe_paths(paths)
    if not unique:
        return [], []

    findings: list[Finding] = []
    failed: list[str] = []

    def _scan_one(path: str) -> tuple[str, list[Finding] | None]:
        try:
            target = Path(path)
            if target.is_dir() and (uncommitted_git or (trusted and _is_trusted(target, trusted))):
                return path, scan_uncommitted(path)
            return path, scan_path(path)
        except (ScanError, OSError) as error:
            logger.debug(error)
            return path, None

    if len(unique) == 1:
        _, result = _scan_one(unique[0])
        if result is None:
            failed.append(unique[0])
        else:
            findings.extend(result)
        return findings, failed

    with ThreadPoolExecutor(max_workers=min(len(unique), 4)) as pool:
        for path, result in pool.map(_scan_one, unique):
            if result is None:
                failed.append(path)
            else:
                findings.extend(result)

    return findings, failed


def log_report(report: dict) -> None:
    """Log what a report holds that needs attention: a missing gitleaks, paths not scanned, findings.

    Findings are logged by rule, file and line only.
    """
    if report["status"] == "unavailable":
        logger.error(
            "gitleaks is not installed, nothing was scanned for secrets (https://github.com/gitleaks/gitleaks#installing)."
        )

    for path in report["failed"]:
        logger.error(f"Could not scan {path} for secrets.")

    for finding in report["findings"]:
        logger.warning(f"{finding['rule']}: {finding['file']}:{finding['line']}")


def build_report(
    paths: list[str | Path],
    trusted: list[Path] | None = None,
    *,
    uncommitted_git: bool = False,
) -> dict:
    """Scan ``paths`` and return the report: what a command prints with ``--format json``.

    ``status`` is ``findings``, ``error`` (a path could not be scanned: never taken for clean),
    ``clean`` or ``unavailable`` (gitleaks is missing, nothing was scanned); ``failed`` lists the
    paths gitleaks could not scan, which ``scanned`` leaves out. Directories under the ``trusted``
    roots (or every git checkout when ``uncommitted_git`` is True) are scanned for what their git
    checkouts do not hold committed, see :func:`scan_uncommitted`.
    """
    paths = _dedupe_paths(paths)

    if not gitleaks_available():
        return {"status": "unavailable", "scanned": [], "findings": [], "failed": []}

    findings, failed = scan_paths(paths, trusted, uncommitted_git=uncommitted_git)
    status = "findings" if findings else "error" if failed else "clean"
    return {
        "status": status,
        "scanned": [path for path in paths if path not in failed],
        "findings": [asdict(finding) for finding in findings],
        "failed": failed,
    }
