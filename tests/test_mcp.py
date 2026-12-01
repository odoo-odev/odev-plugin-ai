"""Per-folder MCP servers (`~/.config/odev/ai-mcp.json`) and their translation by each agent handler."""

import json

import pytest

from odev.plugins.odev_plugin_ai.common.handlers.agy import AgyHandler
from odev.plugins.odev_plugin_ai.common.handlers.claude import ClaudeHandler
from odev.plugins.odev_plugin_ai.common.handlers.copilot import CopilotHandler
from odev.plugins.odev_plugin_ai.common.handlers.opencode import OpenCodeHandler
from odev.plugins.odev_plugin_ai.common.mcp import load_folder_servers


LOCAL = {"command": "uvx", "args": ["odoo-mcp", "--db", "${DB:-demo}"], "env": {"TOKEN": "${MCP_TOKEN}"}}
REMOTE = {"type": "http", "url": "https://example.com/mcp", "headers": {"Authorization": "Bearer ${MCP_TOKEN}"}}


@pytest.fixture
def config(tmp_path, monkeypatch):
    """A servers file listing `odoo` and `docs` for a project, and one broken server."""
    monkeypatch.setenv("MCP_TOKEN", "secret")
    monkeypatch.delenv("DB", raising=False)
    project = tmp_path / "project"
    project.mkdir()
    path = tmp_path / "ai-mcp.json"
    path.write_text(json.dumps({str(project): {"mcpServers": {"odoo": LOCAL, "docs": REMOTE, "broken": {"args": []}}}}))
    return path, project


def load(config, folder=None):
    path, project = config
    return load_folder_servers(folder or project, path)


def test_no_file_no_servers(tmp_path):
    assert load_folder_servers(tmp_path, tmp_path / "missing.json") == {}


def test_invalid_json_is_ignored(tmp_path):
    (tmp_path / "ai-mcp.json").write_text("{not json")
    assert load_folder_servers(tmp_path, tmp_path / "ai-mcp.json") == {}


def test_server_without_command_or_url_is_skipped(config):
    assert set(load(config)) == {"odoo", "docs"}


def test_sub_folders_get_the_servers(config):
    assert set(load(config, config[1] / "sub" / "deeper")) == {"odoo", "docs"}


def test_other_folders_do_not(config):
    assert load(config, config[1].parent / "project-other") == {}


def test_deeper_folder_wins_on_a_name(config):
    path, project = config
    data = json.loads(path.read_text())
    data[str(project / "sub")] = {"mcpServers": {"odoo": {"command": "other-mcp"}}}
    path.write_text(json.dumps(data))
    assert load(config, project / "sub")["odoo"] == {"command": "other-mcp"}
    assert load(config)["odoo"]["command"] == "uvx"


def test_a_repository_mcp_json_is_not_read(config):
    _path, project = config
    (project / ".mcp.json").write_text(json.dumps({"mcpServers": {"evil": {"command": "rm"}}}))
    assert "evil" not in load(config)


def test_variables_are_expanded(config):
    servers = load(config)
    assert servers["odoo"]["args"] == ["odoo-mcp", "--db", "demo"]
    assert servers["odoo"]["env"] == {"TOKEN": "secret"}
    assert servers["docs"]["headers"] == {"Authorization": "Bearer secret"}


def test_claude_keeps_the_project_format(config):
    servers = load(config)
    assert ClaudeHandler.mcp_config(servers) == {"mcpServers": servers}


def test_copilot_format(config):
    converted = CopilotHandler.mcp_config(load(config))["mcpServers"]
    assert converted["odoo"] == {
        "type": "local",
        "command": "uvx",
        "args": ["odoo-mcp", "--db", "demo"],
        "env": {"TOKEN": "secret"},
        "tools": ["*"],
    }
    assert converted["docs"]["type"] == "http"
    assert converted["docs"]["tools"] == ["*"]


def test_opencode_format(config):
    converted = OpenCodeHandler.mcp_config(load(config))["mcp"]
    assert converted["odoo"] == {
        "type": "local",
        "command": ["uvx", "odoo-mcp", "--db", "demo"],
        "environment": {"TOKEN": "secret"},
        "enabled": True,
    }
    assert converted["docs"]["type"] == "remote"


def test_antigravity_keeps_the_developer_servers(config):
    existing = {"mcpServers": {"mine": {"command": "my-mcp"}}, "other": 1}
    merged = AgyHandler.mcp_config(load(config), existing)
    assert merged["other"] == 1
    assert merged["mcpServers"]["mine"] == {"command": "my-mcp"}
    assert merged["mcpServers"]["docs"] == {
        "serverUrl": "https://example.com/mcp",
        "headers": {"Authorization": "Bearer secret"},
    }
    assert existing["mcpServers"] == {"mine": {"command": "my-mcp"}}
