import json
import sys
from pathlib import Path

from odev.common.logging import logging

from odev.plugins.odev_plugin_ai.common.mcp import McpSetup, is_remote, write_json

from .base import BaseAgentHandler


logger = logging.getLogger(__name__)

SAVED_LOGIN_SETTING = "storeTokenPlaintext"
"""The setting of Copilot CLI that keeps its login in `~/.copilot/config.json` rather than the system keyring."""


class CopilotHandler(BaseAgentHandler):
    structured_protocol = "acp"
    instructions_file = ".copilot/copilot-instructions.md"
    # Copilot CLI prefers GH_TOKEN over its own login, and neither the fine-grained token nor the
    # proxy's placeholder can sign it in. `gh` gets the placeholder from a config of its own (see
    # `NetSession.env`): ~/.config/gh is not mounted, the token `gh` keeps there would be readable.
    exports_github_token = False

    def prepare_login(self, console, config, headless: bool) -> None:
        """Offer to keep the Copilot login in `~/.copilot`, the only place the Linux sandbox can read it.

        Copilot keeps its login in the system keyring, reached over D-Bus, which the Linux
        sandbox does not let through: Copilot started there finds no login, and one made
        there is not saved, so every session starts signed out. With `storeTokenPlaintext`
        the login goes to `~/.copilot/config.json`, mounted in the sandbox, as Claude keeps
        its own in `~/.claude`. macOS needs nothing: the sandbox there reaches the Keychain.
        """
        if not sys.platform.startswith("linux") or headless or config.offer_copilot_saved_login == "never":
            return

        path = self.host_home / ".copilot" / "settings.json"
        settings = self._read_settings(path)
        if settings is None or SAVED_LOGIN_SETTING in settings:
            return  # unreadable, or the user already chose either way

        logger.info(
            """Copilot keeps your login in the system keyring, which the AI agent's sandbox cannot reach:
            in the sandbox, Copilot asks you to log in at every start.
            odev can have Copilot keep it in ~/.copilot instead, as Claude does in ~/.claude.
            The login is then a plain file of your home folder, readable by anything running as you."""
        )
        if not console.confirm("Keep the Copilot login in ~/.copilot?", default=True):
            config.offer_copilot_saved_login = "never"
            logger.info(
                "You will not be asked again. To be asked again: `odev config ai.offer_copilot_saved_login ask`."
            )
            return

        settings[SAVED_LOGIN_SETTING] = True
        try:
            write_json(path, settings)
        except OSError as e:
            logger.warning(f"Could not change the Copilot settings in {path}: {e}")
            return
        logger.info("Log in once with /login in Copilot: the login is then kept for the next sessions.")

    @staticmethod
    def _read_settings(path: Path) -> dict | None:
        """The Copilot settings in ``path``, empty when there are none yet, None when they cannot be read."""
        if not path.exists():
            return {}
        try:
            settings = json.loads(path.read_text())
        except (OSError, ValueError) as e:
            logger.debug(f"Could not read the Copilot settings in {path}, left as they are: {e}")
            return None
        return settings if isinstance(settings, dict) else None

    def get_config_dirs(self):
        return [".copilot", ".config/github-copilot"]

    def get_session_dirs(self, cwd: str) -> list[str]:
        return [".copilot/session-state"]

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
        if self.structured:
            # The app opens (or loads) the session and sends the prompts over ACP; the rules
            # below still decide what runs without asking, the rest is asked to the app.
            cmd.append("--acp")
        elif prompt:
            cmd.extend(["-p" if headless else "-i", prompt])
        if resume and not self.structured:
            cmd.append(f"--resume={resume}")
        if yolo:
            cmd.append("--yolo")
        else:
            cmd.extend(["--allow-tool=read", "--allow-tool=write"])
            # With content written by others in the prompt, no command runs unasked (see ClaudeHandler).
            if not self.untrusted_prompt:
                cmd.extend(
                    [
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
