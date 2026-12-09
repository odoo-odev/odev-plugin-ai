"""The rules of the sandbox, in a ``SANDBOX.md`` that ``~/.agents/AGENTS.md`` imports, for every agent."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from odev.plugins.odev_plugin_ai.common.agent import AgentCLI
from odev.plugins.odev_plugin_ai.common.agents_md import (
    CANONICAL_PATH,
    SANDBOX_BLOCK,
    SANDBOX_IMPORT,
    SANDBOX_PATH,
    ensure_sandbox_md,
    sandbox_md_ready,
)
from odev.plugins.odev_plugin_ai.common.handlers.agy import AgyHandler
from odev.plugins.odev_plugin_ai.common.handlers.claude import ClaudeHandler


def _linked_home(home: Path, rules: str = "# My rules\n") -> Path:
    """A home whose GEMINI.md links to a shared AGENTS.md holding ``rules``."""
    canonical = home / CANONICAL_PATH
    canonical.parent.mkdir(parents=True)
    canonical.write_text(rules)
    gemini = home / ".gemini/GEMINI.md"
    gemini.parent.mkdir(parents=True)
    gemini.symlink_to(canonical)
    return home


# --- ensure_sandbox_md ---


def test_import_added_once_after_the_rules(tmp_path: Path) -> None:
    _linked_home(tmp_path)
    ensure_sandbox_md(tmp_path)
    ensure_sandbox_md(tmp_path)
    assert (tmp_path / CANONICAL_PATH).read_text() == f"# My rules\n\n{SANDBOX_BLOCK}"
    assert (tmp_path / SANDBOX_PATH).read_text() == ""


def test_existing_sandbox_md_is_kept(tmp_path: Path) -> None:
    _linked_home(tmp_path)
    (tmp_path / SANDBOX_PATH).write_text("mine")
    ensure_sandbox_md(tmp_path)
    assert (tmp_path / SANDBOX_PATH).read_text() == "mine"


def test_no_instructions_anywhere_creates_and_links_agents_md(tmp_path: Path) -> None:
    (tmp_path / ".gemini").mkdir()
    ensure_sandbox_md(tmp_path)
    assert (tmp_path / CANONICAL_PATH).read_text() == SANDBOX_BLOCK
    assert (tmp_path / ".gemini/GEMINI.md").resolve() == (tmp_path / CANONICAL_PATH).resolve()


def test_conflicting_instructions_are_left_to_the_user(tmp_path: Path) -> None:
    for rel, text in ((".claude/CLAUDE.md", "a"), (".gemini/GEMINI.md", "b")):
        (tmp_path / rel).parent.mkdir(parents=True)
        (tmp_path / rel).write_text(text)
    ensure_sandbox_md(tmp_path)
    assert not (tmp_path / CANONICAL_PATH).exists()
    assert not (tmp_path / SANDBOX_PATH).exists()


# --- sandbox_md_ready ---


def test_ready_when_the_agent_reads_the_importing_agents_md(tmp_path: Path) -> None:
    _linked_home(tmp_path)
    assert not sandbox_md_ready(tmp_path, ".gemini/GEMINI.md")
    ensure_sandbox_md(tmp_path)
    assert sandbox_md_ready(tmp_path, ".gemini/GEMINI.md")


def test_not_ready_for_an_agent_with_its_own_file(tmp_path: Path) -> None:
    _linked_home(tmp_path)
    ensure_sandbox_md(tmp_path)
    (tmp_path / ".copilot").mkdir()
    (tmp_path / ".copilot/copilot-instructions.md").write_text("own")
    assert not sandbox_md_ready(tmp_path, ".copilot/copilot-instructions.md")
    assert not sandbox_md_ready(tmp_path, None)


# --- what the agent is handed ---


@pytest.fixture
def agent(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("sys.platform", "linux")
    home = tmp_path / "home"
    _linked_home(home)
    ensure_sandbox_md(home)

    def make(handler_cls=AgyHandler):
        cli = AgentCLI.__new__(AgentCLI)
        cli.handler = handler_cls("x", home, odev=None)
        cli.sandbox = SimpleNamespace(home_is_temporary=True)
        return cli

    return make, home


def _hand(cli, home: Path, tmp_path: Path, cwd: Path, prompt: str | None = "Fix it"):
    binds = [(cwd, cwd, False, True)]
    prompt, args = cli._hand_environment_note(prompt, None, tmp_path / "pg", binds, None, str(cwd), home)
    return prompt, args, binds[1:]


def test_agy_gets_the_rules_mounted_not_in_its_prompt(agent, tmp_path: Path) -> None:
    make, home = agent
    prompt, args, [(src, dst, ro, primary)] = _hand(make(), home, tmp_path, tmp_path / "project")
    assert (prompt, args) == ("Fix it", [])
    assert (dst, ro, primary) == (home / SANDBOX_PATH, True, False)
    assert src.read_text().startswith("# odev sandbox\n")
    assert "HTTPS_PROXY" in src.read_text()
    assert (home / SANDBOX_PATH).read_text() == ""


def test_session_in_the_home_keeps_the_note_in_the_prompt(agent, tmp_path: Path) -> None:
    make, home = agent
    binds = [(tmp_path / "project", tmp_path / "project", False, True)]
    prompt, args = make()._hand_environment_note("Fix it", None, tmp_path / "pg", binds, None, str(home), home)
    assert prompt.startswith("(Environment: ")
    assert args == []
    assert len(binds) == 1


def test_without_the_import_the_note_goes_in_the_prompt(agent, tmp_path: Path) -> None:
    make, home = agent
    (home / CANONICAL_PATH).write_text("# My rules\n")
    prompt, args, extra = _hand(make(), home, tmp_path, tmp_path / "project")
    assert prompt.startswith("(Environment: ") and prompt.endswith("Fix it")
    assert (args, extra) == ([], [])


def test_macos_cannot_mount_over_a_file(agent, tmp_path: Path, monkeypatch) -> None:
    make, home = agent
    monkeypatch.setattr("sys.platform", "darwin")
    prompt, _, extra = _hand(make(), home, tmp_path, tmp_path / "project", prompt=None)
    assert prompt is None
    assert extra == []


def test_claude_reads_the_same_rules(agent, tmp_path: Path) -> None:
    make, home = agent
    (home / ".claude").mkdir()
    (home / ".claude/CLAUDE.md").symlink_to(home / CANONICAL_PATH)
    prompt, args, [(_, dst, _, _)] = _hand(make(ClaudeHandler), home, tmp_path, tmp_path / "project")
    assert (prompt, args) == ("Fix it", [])
    assert dst == home / SANDBOX_PATH


def test_claude_not_linked_falls_back_to_its_system_prompt(agent, tmp_path: Path) -> None:
    make, home = agent
    (home / ".claude").mkdir()
    (home / ".claude/CLAUDE.md").write_text("own rules")
    prompt, args, extra = _hand(make(ClaudeHandler), home, tmp_path, tmp_path / "project")
    assert prompt == "Fix it"
    assert args[0] == "--append-system-prompt"
    assert "odev sandbox" in args[1]
    assert extra == []
    assert SANDBOX_IMPORT in (home / CANONICAL_PATH).read_text()
