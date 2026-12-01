from pathlib import Path

from odev.common.logging import logging

from odev.plugins.odev_plugin_ai.common.mcp import McpSetup, to_opencode, write_json

from .claude import ClaudeHandler


logger = logging.getLogger(__name__)


class OpenCodeHandler(ClaudeHandler):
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

    def prepare_mcp(self, mcp_dir: Path, servers: dict) -> McpSetup:
        # A config file of its own, which opencode merges with the developer's.
        path = write_json(mcp_dir / "opencode.json", to_opencode(servers))
        return McpSetup(env={"OPENCODE_CONFIG": str(path)})

    def get_command(self, prompt, resume, all_candidate_paths, model, headless, yolo, mcp_server_names=()):  # noqa: PLR0913 - signature set by BaseAgentHandler
        opencode_bin = self.host_home / ".opencode/bin/opencode"
        if not opencode_bin.exists():
            logger.error(f"opencode binary not found at {opencode_bin}")
            return []
        cmd = [str(opencode_bin), "run"]
        if prompt:
            cmd.append(prompt)
        if resume:
            cmd.extend(["--session", resume])
        if model and model != "auto":
            cmd.extend(["-m", model])
        for path in self._guest_paths(all_candidate_paths):
            cmd.extend(["--add-dir", path])
        return cmd
