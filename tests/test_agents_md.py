"""Behaviours of global AGENTS.md migration and symlinking in ``common/agents_md.py``."""

from pathlib import Path

from odev.plugins.odev_plugin_ai.common.agents_md import (
    AGENT_INSTRUCTION_TARGETS,
    CANONICAL_PATH,
    ensure_agents_md,
)


def _setup_agent_dirs(home: Path, skip: tuple[str, ...] = ()) -> None:
    for rel in AGENT_INSTRUCTION_TARGETS:
        if any(rel.startswith(prefix) for prefix in skip):
            continue
        (home / rel).parent.mkdir(parents=True, exist_ok=True)


def test_noop_when_nothing_exists(tmp_path: Path) -> None:
    """No files created when neither canonical nor any agent instruction file exists."""
    _setup_agent_dirs(tmp_path)
    ensure_agents_md(tmp_path)
    assert not (tmp_path / CANONICAL_PATH).exists()
    for rel in AGENT_INSTRUCTION_TARGETS:
        assert not (tmp_path / rel).exists()


def test_migrates_single_claude_md_and_links_installed_agents(tmp_path: Path) -> None:
    """A single existing CLAUDE.md migrates to ~/.agents/AGENTS.md and links installed agents."""
    _setup_agent_dirs(tmp_path, skip=(".copilot",))
    claude_md = tmp_path / ".claude/CLAUDE.md"
    claude_md.write_text("# My global rules\n")

    ensure_agents_md(tmp_path)

    canonical = tmp_path / CANONICAL_PATH
    assert canonical.is_file()
    assert not canonical.is_symlink()
    assert canonical.read_text() == "# My global rules\n"

    for rel in (".claude/CLAUDE.md", ".config/opencode/AGENTS.md", ".gemini/GEMINI.md"):
        target = tmp_path / rel
        assert target.is_symlink()
        assert target.resolve() == canonical.resolve()

    # Uninstalled agent (copilot) is not touched.
    assert not (tmp_path / ".copilot").exists()


def test_migrates_when_multiple_targets_have_identical_content(tmp_path: Path) -> None:
    """Identical files across agents migrate cleanly without data loss."""
    _setup_agent_dirs(tmp_path)
    for rel in (".claude/CLAUDE.md", ".gemini/GEMINI.md"):
        (tmp_path / rel).write_text("Same rules\n")

    ensure_agents_md(tmp_path)

    canonical = tmp_path / CANONICAL_PATH
    assert canonical.read_text() == "Same rules\n"
    for rel in AGENT_INSTRUCTION_TARGETS:
        assert (tmp_path / rel).is_symlink()
        assert (tmp_path / rel).resolve() == canonical.resolve()


def test_never_overwrites_conflicting_files_during_migration(tmp_path: Path) -> None:
    """Conflicting real files are left completely untouched when canonical does not exist."""
    _setup_agent_dirs(tmp_path)
    claude_md = tmp_path / ".claude/CLAUDE.md"
    gemini_md = tmp_path / ".gemini/GEMINI.md"
    claude_md.write_text("Claude rules\n")
    gemini_md.write_text("Gemini rules\n")

    ensure_agents_md(tmp_path)

    assert not (tmp_path / CANONICAL_PATH).exists()
    assert not claude_md.is_symlink()
    assert claude_md.read_text() == "Claude rules\n"
    assert not gemini_md.is_symlink()
    assert gemini_md.read_text() == "Gemini rules\n"


def test_preserves_existing_canonical_and_separate_target_files(tmp_path: Path) -> None:
    """Existing canonical is linked to missing/identical targets; different real files survive."""
    _setup_agent_dirs(tmp_path)
    canonical = tmp_path / CANONICAL_PATH
    canonical.parent.mkdir(parents=True, exist_ok=True)
    canonical.write_text("Canonical rules\n")

    gemini_md = tmp_path / ".gemini/GEMINI.md"
    gemini_md.write_text("Custom Gemini rules\n")

    opencode_md = tmp_path / ".config/opencode/AGENTS.md"
    opencode_md.write_text("Canonical rules\n")

    ensure_agents_md(tmp_path)

    assert canonical.read_text() == "Canonical rules\n"
    assert (tmp_path / ".claude/CLAUDE.md").is_symlink()
    assert (tmp_path / ".copilot/copilot-instructions.md").is_symlink()
    assert opencode_md.is_symlink()
    # Different real file must survive untouched.
    assert not gemini_md.is_symlink()
    assert gemini_md.read_text() == "Custom Gemini rules\n"


def test_preserves_user_managed_symlink(tmp_path: Path) -> None:
    """A target symlink pointing elsewhere is never overwritten."""
    _setup_agent_dirs(tmp_path)
    canonical = tmp_path / CANONICAL_PATH
    canonical.parent.mkdir(parents=True, exist_ok=True)
    canonical.write_text("Canonical\n")

    custom = tmp_path / "my-custom.md"
    custom.write_text("Custom\n")
    claude_md = tmp_path / ".claude/CLAUDE.md"
    claude_md.symlink_to(custom)

    ensure_agents_md(tmp_path)

    assert claude_md.is_symlink()
    assert claude_md.resolve() == custom.resolve()


def test_leaves_broken_canonical_symlink_untouched(tmp_path: Path) -> None:
    """A broken symlink at ~/.agents/AGENTS.md is not clobbered."""
    _setup_agent_dirs(tmp_path)
    canonical = tmp_path / CANONICAL_PATH
    canonical.parent.mkdir(parents=True, exist_ok=True)
    canonical.symlink_to(tmp_path / "does-not-exist.md")

    claude_md = tmp_path / ".claude/CLAUDE.md"
    claude_md.write_text("Keep me\n")

    ensure_agents_md(tmp_path)

    assert canonical.is_symlink()
    assert not claude_md.is_symlink()
    assert claude_md.read_text() == "Keep me\n"


def test_links_an_empty_target(tmp_path: Path) -> None:
    """An empty instruction file holds nothing to keep: it is linked like a missing one."""
    _setup_agent_dirs(tmp_path)
    (tmp_path / ".claude/CLAUDE.md").write_text("# My global rules\n")
    gemini_md = tmp_path / ".gemini/GEMINI.md"
    gemini_md.write_text("")

    ensure_agents_md(tmp_path)

    assert gemini_md.is_symlink()
    assert gemini_md.resolve() == (tmp_path / CANONICAL_PATH).resolve()
