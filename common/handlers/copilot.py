from pathlib import Path

from odev.plugins.odev_plugin_ai.common.mcp import McpSetup, is_remote, write_json

from .base import BaseAgentHandler


class CopilotHandler(BaseAgentHandler):
    # Copilot CLI prefers GH_TOKEN over its own login, and neither the fine-grained token nor the
    # proxy's placeholder can sign it in. `gh` gets the placeholder from a config of its own (see
    # `NetSession.env`): ~/.config/gh is not mounted, the token `gh` keeps there would be readable.
    exports_github_token = False

    def get_config_dirs(self):
        return [".copilot", ".config/github-copilot"]

    def get_persistent_dirs(self):
        return [".copilot", ".config/github-copilot"]

    def get_creds_files(self):
        return ["config.json", "hosts.json"]

    def get_agent_config_rel_path(self):
        return ".copilot"

    @staticmethod
    def mcp_config(servers: dict) -> dict:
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

    def prepare_mcp(self, mcp_dir: Path, servers: dict) -> McpSetup:
        # Added to the servers of ~/.copilot/mcp-config.json for this session only.
        path = write_json(mcp_dir / "copilot.json", self.mcp_config(servers))
        return McpSetup(args=["--additional-mcp-config", f"@{path}"])

    def get_command(self, prompt, resume, all_candidate_paths, model, headless, yolo, mcp_server_names=()):  # noqa: PLR0913 - signature set by BaseAgentHandler
        cmd = ["copilot"]
        if prompt:
            cmd.extend(["-p" if headless else "-i", prompt])
        if resume:
            cmd.append(f"--resume={resume}")
        if yolo:
            cmd.append("--yolo")
        else:
            cmd.extend(
                [
                    "--allow-tool=read",
                    "--allow-tool=write",
                    "--allow-tool=shell(rtk:*)",
                    "--allow-tool=shell(odev:*)",
                    "--allow-tool=shell(git:*)",
                    "--allow-tool=shell(pre-commit:*)",
                ]
            )
        if model and model != "auto":
            cmd.extend(["-m", model])
        for path in self._guest_paths(all_candidate_paths):
            cmd.extend(["--add-dir", path])
        return cmd
