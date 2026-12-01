"""MCP servers of a folder, handed to whichever agent CLI runs.

The developer lists them per folder in ``~/.config/odev/ai-mcp.json`` (Odev Desk writes it
from a project's settings): ``{"<folder>": {"mcpServers": {name: {...}}}}``, a server in
the format Claude Code and VS Code share - a local one has a ``command``, ``args`` and
``env``; a remote one a ``url`` (``type`` ``http`` or ``sse``) and ``headers``. A folder's
servers also serve its sub-folders; on a name both have, the deeper folder's wins.

Only that file is read, never a repository's own ``.mcp.json``: what the agent may start
or reach is the developer's choice, not that of a repository someone else wrote. The file
is outside the sandbox, which never mounts it.

Each agent CLI reads its servers in its own format and place: the functions here translate
them, the agent handlers decide where they go. ``${VAR}`` and ``${VAR:-default}`` are
replaced from odev's environment, as the sandbox does not have the developer's variables:
a token given that way is readable by the agent, like the one handed to ``gh``.
"""

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from odev.common.config import CONFIG_DIR
from odev.common.logging import logging


logger = logging.getLogger(__name__)

SERVERS_FILE = CONFIG_DIR / "ai-mcp.json"
"""The developer's MCP servers, per folder."""

_VAR = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


@dataclass
class McpSetup:
    """What an agent handler needs to hand MCP servers to its CLI."""

    args: list[str] = field(default_factory=list)
    """Extra arguments of the agent command."""

    env: dict[str, str] = field(default_factory=dict)
    """Extra environment variables of the agent."""

    binds: list[tuple[Path, Path, bool, bool]] = field(default_factory=list)
    """Extra binds ``(source, destination, read-only, primary)``, mounted after the others."""


def _expand(value):
    """Replace ``${VAR}`` / ``${VAR:-default}`` in every string of ``value``."""
    if isinstance(value, str):
        return _VAR.sub(lambda m: os.environ.get(m.group(1), m.group(2) or ""), value)

    if isinstance(value, list):
        return [_expand(v) for v in value]

    if isinstance(value, dict):
        return {k: _expand(v) for k, v in value.items()}

    return value


def load_folder_servers(folder: Path | str | None, path: Path = SERVERS_FILE) -> dict:
    """Return the MCP servers configured for ``folder`` and its parent folders.

    A file that cannot be read, or a server with neither ``command`` nor ``url``, is
    skipped with a warning: a broken list must not keep the agent from starting.
    """
    if not folder or not path.is_file():
        return {}

    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError) as e:
        logger.warning(f"Ignoring {path}: {e}")
        return {}

    if not isinstance(data, dict):
        logger.warning(f"Ignoring {path}: it does not map folders to their servers.")
        return {}

    folder = str(Path(folder).expanduser().resolve())
    servers = {}

    # The shallower folders first: a deeper one's server of the same name wins.
    for configured in sorted(data, key=len):
        base = str(Path(configured).expanduser().resolve())

        if folder != base and not folder.startswith(f"{base.rstrip('/')}/"):
            continue

        listed = data[configured].get("mcpServers") if isinstance(data[configured], dict) else None

        if not isinstance(listed, dict):
            logger.warning(f"Ignoring the servers of {configured} in {path}: no 'mcpServers' object.")
            continue

        for name, server in listed.items():
            if not isinstance(server, dict) or not (server.get("command") or server.get("url")):
                logger.warning(f"Ignoring the MCP server {name!r} of {configured}: it has neither 'command' nor 'url'.")
                continue

            servers[name] = _expand(server)

    if servers:
        logger.debug(f"MCP servers of {folder}: {', '.join(servers)}")

    return servers


def is_remote(server: dict) -> bool:
    """Whether ``server`` is reached over HTTP rather than started as a local command."""
    return bool(server.get("url")) or server.get("type") in ("http", "sse")


def to_claude(servers: dict) -> dict:
    """Claude Code's ``--mcp-config`` file: the project format itself."""
    return {"mcpServers": servers}


def to_copilot(servers: dict) -> dict:
    """GitHub Copilot CLI's ``--additional-mcp-config`` file, every tool of a server allowed."""
    converted = {}

    for name, server in servers.items():
        if is_remote(server):
            converted[name] = {
                "type": "sse" if server.get("type") == "sse" else "http",
                "url": server["url"],
                "headers": server.get("headers", {}),
                "tools": ["*"],
            }
        else:
            converted[name] = {
                "type": "local",
                "command": server["command"],
                "args": server.get("args", []),
                "env": server.get("env", {}),
                "tools": ["*"],
            }

    return {"mcpServers": converted}


def to_opencode(servers: dict) -> dict:
    """An opencode config file holding only the servers, merged by opencode with its own."""
    converted = {}

    for name, server in servers.items():
        if is_remote(server):
            converted[name] = {"type": "remote", "url": server["url"], "headers": server.get("headers", {})}
        else:
            converted[name] = {
                "type": "local",
                "command": [server["command"], *server.get("args", [])],
                "environment": server.get("env", {}),
            }

        converted[name]["enabled"] = True

    return {"$schema": "https://opencode.ai/config.json", "mcp": converted}


def to_antigravity(servers: dict, existing: dict | None = None) -> dict:
    """Antigravity's ``mcp_config.json``: the developer's own servers, then the project's."""
    existing = existing if isinstance(existing, dict) else {}
    merged = dict(existing.get("mcpServers") or {})

    for name, server in servers.items():
        if is_remote(server):
            converted = {"serverUrl": server["url"]}

            if server.get("headers"):
                converted["headers"] = server["headers"]
        else:
            converted = {"command": server["command"], "args": server.get("args", [])}

            if server.get("env"):
                converted["env"] = server["env"]

        merged[name] = converted

    return {**existing, "mcpServers": merged}


def write_json(path: Path, data: dict) -> Path:
    """Write ``data`` to ``path`` (its folder created) and return the resolved path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2))
    return path.resolve()
