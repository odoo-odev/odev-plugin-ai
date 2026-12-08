"""Manage the global ``~/.agents/AGENTS.md`` instructions file and per-agent symlinks.

All supported AI CLIs read global user instructions from their own config directory, while
``~/.agents`` is mounted into the sandbox for every agent. Keeping one canonical
``~/.agents/AGENTS.md`` and symlinking each installed agent's instruction path to it lets
every CLI (and Odesk) share the same global instructions without drifting.

Existing user files are never overwritten or lost:
- If ``~/.agents/AGENTS.md`` does not exist yet and a single distinct real instruction file
  is found (for example ``~/.claude/CLAUDE.md``), it is migrated to ``~/.agents/AGENTS.md``
  and replaced with a symlink.
- If multiple real files exist with different contents, none of them are modified and a
  warning is logged so the user can merge them safely.
- When ``~/.agents/AGENTS.md`` already exists, any target holding a different, non-empty
  real file or a symlink to somewhere else is left untouched.
"""

from pathlib import Path

from odev.common.logging import logging


logger = logging.getLogger(__name__)


CANONICAL_PATH = ".agents/AGENTS.md"
"""Canonical global instructions file, relative to the user's home directory."""

AGENT_INSTRUCTION_TARGETS = (
    ".claude/CLAUDE.md",
    ".copilot/copilot-instructions.md",
    ".config/opencode/AGENTS.md",
    ".gemini/GEMINI.md",
)
"""Global instruction file path of each supported AI CLI, relative to the user's home."""


def _points_to(link: Path, canonical: Path) -> bool:
    """Whether ``link`` is a symlink resolving to ``canonical``."""
    try:
        return link.is_symlink() and link.resolve() == canonical.resolve()
    except OSError:
        return False


def _replace_with_symlink(target: Path, canonical: Path) -> None:
    """Replace an existing file at ``target`` with a symlink to ``canonical``."""
    target.unlink()
    target.symlink_to(canonical)


def _real_instruction_files(home: Path) -> list[tuple[Path, bytes]]:
    """The agents' own instruction files that are real, non-empty files, with their content."""
    real_files: list[tuple[Path, bytes]] = []
    for rel in AGENT_INSTRUCTION_TARGETS:
        path = home / rel
        if path.is_symlink() or not path.is_file():
            continue
        try:
            data = path.read_bytes()
        except OSError as e:
            logger.warning(f"Could not read {path}: {e}")
            continue
        if data:
            real_files.append((path, data))
    return real_files


def _migrate_to_canonical(home: Path, canonical: Path) -> bool:
    """Migrate a single unambiguous existing instruction file into ``canonical``.

    Returns True when ``canonical`` exists after this step (or was migrated), False when
    nothing could be migrated (either no real files exist, or conflicting real files do).
    """
    real_files = _real_instruction_files(home)
    if not real_files:
        return False

    distinct = {data for _, data in real_files}
    if len(distinct) > 1:
        names = ", ".join(str(p) for p, _ in real_files)
        logger.warning(
            f"Multiple distinct global instruction files exist ({names}); "
            f"leaving them untouched. Merge them into {canonical} to share one file."
        )
        return False

    content = real_files[0][1]
    canonical.parent.mkdir(parents=True, exist_ok=True)
    canonical.write_bytes(content)
    for path, _ in real_files:
        _replace_with_symlink(path, canonical)
    logger.info(f"Migrated global instructions to {canonical} and linked {', '.join(str(p) for p, _ in real_files)}.")
    return True


def ensure_agents_md(home: Path | None = None) -> None:
    """Ensure every installed agent's global instruction file links to ``~/.agents/AGENTS.md``.

    Only agents whose configuration directory already exists are linked. Existing non-symlink
    files with different contents and user-managed symlinks pointing elsewhere are never
    overwritten.
    """
    base = home or Path.home()
    canonical = base / CANONICAL_PATH

    try:
        if not canonical.exists():
            if canonical.is_symlink():
                logger.warning(f"{canonical} is a broken symlink, leaving it as-is.")
                return
            if not _migrate_to_canonical(base, canonical):
                return

        canonical_bytes = canonical.read_bytes()

        for rel in AGENT_INSTRUCTION_TARGETS:
            target = base / rel
            if not target.parent.is_dir():
                continue

            if target.is_symlink():
                if not _points_to(target, canonical):
                    logger.warning(f"{target} is a symlink to another location, leaving it as-is.")
                continue

            if target.exists():
                # An empty file holds nothing to lose (the migration above skips it too).
                if target.is_file() and target.read_bytes() in (canonical_bytes, b""):
                    _replace_with_symlink(target, canonical)
                else:
                    logger.warning(
                        f"{target} already exists with different content from {canonical}, leaving it as-is."
                    )
                continue

            target.symlink_to(canonical)
    except OSError as e:
        logger.warning(f"Could not sync global AGENTS.md symlinks: {e}")


SANDBOX_PATH = ".agents/SANDBOX.md"
"""What an agent is told about odev's sandbox, relative to the user's home.

Empty on the host: odev mounts the rules of its sandbox over it for the run, so the agents
that read ``AGENTS.md`` learn them inside the sandbox only.
"""

SANDBOX_IMPORT = "@~/.agents/SANDBOX.md"
"""The line of ``AGENTS.md`` importing ``SANDBOX.md``, for the agents that follow ``@`` imports."""

SANDBOX_BLOCK = (
    "In an odev sandbox, ~/.agents/SANDBOX.md describes the sandbox you run in: read it first, unless its "
    f"content follows this line. Outside one it is empty.\n{SANDBOX_IMPORT}\n"
)
"""Added to ``AGENTS.md``: the import, and a sentence for the agents that do not follow it."""


def has_sandbox_import(text: str) -> bool:
    """Whether the content of an ``AGENTS.md`` imports ``SANDBOX.md``."""
    return any(line.strip() == SANDBOX_IMPORT for line in text.splitlines())


def ensure_sandbox_md(home: Path | None = None) -> None:
    """Create an empty ``~/.agents/SANDBOX.md`` and import it from ``~/.agents/AGENTS.md``.

    Without a shared ``AGENTS.md``, one holding only the import is created when no agent has
    instructions of its own, then linked; when some have, they are left to the migration.
    """
    base = home or Path.home()
    canonical = base / CANONICAL_PATH
    sandbox = base / SANDBOX_PATH

    try:
        if canonical.is_file():
            text = canonical.read_text()
            if not has_sandbox_import(text):
                canonical.write_text(f"{text.rstrip()}\n\n{SANDBOX_BLOCK}" if text.strip() else SANDBOX_BLOCK)
        elif canonical.is_symlink() or canonical.exists() or _real_instruction_files(base):
            return
        else:
            canonical.parent.mkdir(parents=True, exist_ok=True)
            canonical.write_text(SANDBOX_BLOCK)
            ensure_agents_md(base)

        if not sandbox.exists() and not sandbox.is_symlink():
            sandbox.touch()
    except OSError as e:
        logger.warning(f"Could not import {sandbox} from {canonical}: {e}")


def sandbox_md_ready(home: Path, instructions_file: str | None) -> bool:
    """Whether an agent reading ``instructions_file`` (relative to ``home``) gets ``SANDBOX.md``.

    That is, the file is the shared ``AGENTS.md`` (through its link), which imports an existing
    ``SANDBOX.md`` to mount the rules over.
    """
    canonical = home / CANONICAL_PATH
    sandbox = home / SANDBOX_PATH
    if not instructions_file or not sandbox.is_file() or sandbox.is_symlink():
        return False
    try:
        return (home / instructions_file).samefile(canonical) and has_sandbox_import(canonical.read_text())
    except OSError:
        return False
