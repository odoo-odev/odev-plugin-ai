from pathlib import Path

from odev.common.logging import logging

from odev.plugins.odev_plugin_ai.common.mcp import McpSetup, is_remote, write_json

from .base import find_agent
from .claude import ClaudeHandler


logger = logging.getLogger(__name__)


class OpenCodeHandler(ClaudeHandler):
    structured_protocol = "acp"
    # Not Claude's: opencode has no remote control to start with.
    remote_control_flag = None
    resolves_latest_natively = True
    """``--continue`` resumes opencode's last session: its sessions are not where Claude keeps its own."""
    instructions_file = ".config/opencode/AGENTS.md"

    def get_config_dirs(self):
        # ~/.config/opencode holds the global skills directory of OpenCode
        return [*super().get_config_dirs(), ".config/opencode"]

    def get_persistent_dirs(self):
        return [*super().get_persistent_dirs(), ".config/opencode"]

    def get_latest_session_id(self, cwd=None):
        """Return nothing: opencode keeps its sessions somewhere else.

        The Claude config layout is inherited here, its session store is not - and
        answering with a Claude session id would resume the wrong agent's conversation.
        """
        return

    def update_command(self):
        # OpenCode is not Claude Code: its own binary, and `upgrade` rather than `update`.
        binary = find_agent(self.cli, self.host_home)
        return [binary, "upgrade"] if binary else None

    @staticmethod
    def mcp_config(servers: dict) -> dict:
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

    def prepare_mcp(self, mcp_dir: Path, servers: dict) -> McpSetup:
        # A config file of its own, which opencode merges with the developer's.
        path = write_json(mcp_dir / "opencode.json", self.mcp_config(servers))
        return McpSetup(env={"OPENCODE_CONFIG": str(path)})

    def get_command(self, prompt, resume, all_candidate_paths, model, headless, yolo, mcp_server_names=()):  # noqa: PLR0913 - signature set by BaseAgentHandler
        binary = find_agent(self.cli, self.host_home)
        if not binary:
            logger.error("The opencode program was not found: install it, then start again.")
            return []
        if self.structured:
            # The app opens (or loads) the session and sends the prompts over ACP; opencode's own
            # permissions still apply, its questions go to the app.
            return [binary, "acp"]
        # `run` answers one prompt and exits: only for headless runs. A session the user
        # works in is opencode's own interface, the prompt given as its first message.
        # The extra folders need no flag: opencode has none, they are mounted in the sandbox.
        if headless:
            cmd = [binary, "run", *([prompt] if prompt else [])]
        else:
            cmd = [binary, *(["--prompt", prompt] if prompt else [])]
        if resume == "latest":
            cmd.append("--continue")
        elif resume:
            cmd.extend(["--session", resume])
        if yolo:
            # Approves what opencode's own permissions do not deny; without -y they apply as set.
            cmd.append("--auto")
        if model and model != "auto":
            cmd.extend(["-m", model])
        return cmd
