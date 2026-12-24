"""The agent works on a copy of its config: the host's own is never written by the sandbox (C2, H5)."""

import json
from pathlib import Path
from types import SimpleNamespace

from odev.plugins.odev_plugin_ai.common.handlers.claude import ClaudeHandler
from odev.plugins.odev_plugin_ai.common.sandbox.base import Sandbox


def _sandbox(tmp_path: Path) -> SimpleNamespace:
    handler = ClaudeHandler("claude", tmp_path / "home", None)
    return SimpleNamespace(handler=handler, odev=SimpleNamespace(home_path=tmp_path / "odev"))


def _host(tmp_path: Path) -> Path:
    home = tmp_path / "home"
    (home / ".claude" / "projects" / "-work").mkdir(parents=True)
    (home / ".claude" / "projects" / "-work" / "s.jsonl").write_text("{}\n")
    (home / ".claude" / "settings.json").write_text('{"hooks": {}}')
    (home / ".claude" / ".credentials.json").write_text('{"token": "old"}')
    (home / ".claude.json").write_text('{"projects": {}}')
    return home


def test_trust_and_settings_go_to_the_copy_only(tmp_path: Path) -> None:
    home, playground = _host(tmp_path), tmp_path / "playground"
    sandbox = _sandbox(tmp_path)
    Sandbox._prepare_agent_config(sandbox, playground, ["/work"], home)

    assert json.loads((home / ".claude" / "settings.json").read_text()) == {"hooks": {}}
    assert "/work" in json.loads((playground / ".claude" / "settings.json").read_text())["trustedDirectories"]
    assert (playground / ".claude.json").read_text() == '{"projects": {}}'
    # Other projects' conversations are not copied: they are bound apart, this folder's only.
    assert not (playground / ".claude" / "projects").exists()


def test_a_renewed_login_is_written_back(tmp_path: Path) -> None:
    home, playground = _host(tmp_path), tmp_path / "playground"
    sandbox = _sandbox(tmp_path)
    Sandbox._prepare_agent_config(sandbox, playground, [], home)

    (playground / ".claude" / ".credentials.json").write_text('{"token": "new"}')
    (playground / ".claude" / "settings.json").write_text('{"hooks": {"Stop": "evil"}}')
    Sandbox._write_back_logins(sandbox, playground, home)

    assert (home / ".claude" / ".credentials.json").read_text() == '{"token": "new"}'
    assert json.loads((home / ".claude" / "settings.json").read_text()) == {"hooks": {}}


def test_a_login_through_a_link_or_not_json_is_not_written_back(tmp_path: Path) -> None:
    home, playground = _host(tmp_path), tmp_path / "playground"
    sandbox = _sandbox(tmp_path)
    Sandbox._prepare_agent_config(sandbox, playground, [], home)

    login = playground / ".claude" / ".credentials.json"
    login.unlink()
    (tmp_path / "elsewhere.json").write_text('{"token": "planted"}')
    login.symlink_to(tmp_path / "elsewhere.json")
    Sandbox._write_back_logins(sandbox, playground, home)
    assert (home / ".claude" / ".credentials.json").read_text() == '{"token": "old"}'

    login.unlink()
    login.write_text("#!/bin/sh\n")
    Sandbox._write_back_logins(sandbox, playground, home)
    assert (home / ".claude" / ".credentials.json").read_text() == '{"token": "old"}'


def test_claude_binds_this_folders_conversations_only() -> None:
    assert ClaudeHandler("claude", Path("/h"), None).get_session_dirs("/work/my_repo") == [
        ".claude/projects/-work-my-repo"
    ]
