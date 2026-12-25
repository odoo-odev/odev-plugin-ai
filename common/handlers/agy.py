import json
import shutil
import sys
from pathlib import Path

from odev.common.logging import logging

from odev.plugins.odev_plugin_ai.common.mcp import McpSetup, is_remote, write_json

from .base import BaseAgentHandler, which_agent


logger = logging.getLogger(__name__)


#: Antigravity's Agent Client Protocol server: the app opens or loads the conversation, sends the
#: prompts, picks the model and answers the permission questions over JSON-RPC on stdin/stdout.
STRUCTURED_COMMAND = ("agy", "acp")


class AgyHandler(BaseAgentHandler):
    structured_protocol = "acp"
    remote_control_flag = "--remote-control"
    instructions_file = ".gemini/GEMINI.md"
    # `agy --continue` reads Antigravity's own conversation store, which is the only
    # thing that knows which of its conversations is resumable.
    resolves_latest_natively = True

    def get_config_dirs(self):
        return [".antigravity", ".config/antigravity", ".gemini", ".config/gemini"]

    def get_persistent_dirs(self):
        return [".antigravity", ".config/antigravity", ".gemini", ".config/gemini"]

    def get_global_config_name(self):
        return ".antigravity.json"

    def get_config_files(self):
        return [".antigravity.json"]

    def get_creds_files(self):
        return ["antigravity-credentials.json", "gemini-credentials.json", "google_accounts.json", "oauth_creds.json"]

    def get_agent_config_rel_path(self):
        return ".antigravity"

    @classmethod
    def ensure_skills_discoverable(cls) -> None:
        """Make `~/.gemini/config/skills` resolve to the canonical Antigravity skills dir.

        The `skills` CLI installs Antigravity skills under `~/.gemini/antigravity/skills`,
        but Antigravity itself discovers global skills under `~/.gemini/config/skills`.
        Symlinking the latter to the former lets a single `skills add -g -a antigravity`
        satisfy both. If `~/.gemini/config/skills` already exists as a real directory
        (e.g. skills copied there manually), its contents are migrated into the
        canonical directory first.
        """
        home = Path.home()
        target = home / ".gemini" / "antigravity" / "skills"
        link = home / ".gemini" / "config" / "skills"

        try:
            if link.is_symlink():
                if link.resolve() != target.resolve():
                    logger.warning(f"{link} is a symlink to an unexpected location, leaving it as-is.")
                return

            if link.exists():
                target.mkdir(parents=True, exist_ok=True)
                for item in link.iterdir():
                    dest = target / item.name
                    if dest.exists():
                        logger.warning(f"Skipping migration of {item}, {dest} already exists.")
                        continue
                    shutil.move(str(item), str(dest))
                link.rmdir()

            link.parent.mkdir(parents=True, exist_ok=True)
            target.mkdir(parents=True, exist_ok=True)
            link.symlink_to(target, target_is_directory=True)
            logger.info(f"Linked {link} -> {target} so Antigravity can discover installed skills.")
        except OSError as e:
            logger.warning(f"Could not set up the Antigravity skills symlink: {e}")

    def update_command(self):
        # The real binary, not an installer's `odev ai` wrapper on PATH; `agy update`
        # updates the Antigravity CLI in place.
        return [which_agent("agy") or "agy", "update"]

    def get_command(self, prompt, resume, all_candidate_paths, model, headless, yolo, mcp_server_names=()):  # noqa: PLR0913 - signature set by BaseAgentHandler
        home = Path.home()
        agy_creds = home / ".antigravity" / "oauth_creds.json"
        gemini_creds = home / ".gemini" / "oauth_creds.json"

        if not agy_creds.exists() and gemini_creds.exists():
            try:
                (home / ".antigravity").mkdir(parents=True, exist_ok=True)
                shutil.copy2(gemini_creds, agy_creds)
                gemini_accts = home / ".gemini" / "google_accounts.json"
                if gemini_accts.exists():
                    shutil.copy2(gemini_accts, home / ".antigravity" / "google_accounts.json")
            except OSError as e:
                # Not fatal - agy asks for a login of its own. Said out loud all the same:
                # silently skipping the copy leaves the agent at a login prompt inside the
                # sandbox with nothing on screen to say why.
                logger.warning(f"Could not seed the Antigravity credentials from Gemini's: {e}")

        if self.structured:
            return self._structured_command(all_candidate_paths, yolo)

        cmd = ["agy"]
        if prompt:
            cmd.extend(["-p" if headless else "-i", prompt])
        if resume:
            if resume == "latest":
                cmd.append("--continue")
            else:
                cmd.extend(["--conversation", resume])
        if yolo:
            cmd.append("--dangerously-skip-permissions")
        if model and model != "auto":
            cmd.extend(["--model", model])
        for path in self._guest_paths(all_candidate_paths):
            cmd.extend(["--add-dir", path])
        return self._with_remote_control(cmd)

    def _structured_command(self, all_candidate_paths, yolo: bool) -> list[str]:
        """``agy acp``: no prompt, conversation nor model here, the app sends them over ACP; it also
        answers the questions of agy's default mode (edits, commands).
        """
        cmd = list(STRUCTURED_COMMAND)
        if yolo:
            cmd.append("--dangerously-skip-permissions")
        for path in self._guest_paths(all_candidate_paths):
            cmd.extend(["--add-dir", path])
        return cmd

    @staticmethod
    def mcp_config(servers: dict, existing: dict | None = None) -> dict:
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

    def prepare_mcp(self, mcp_dir: Path, servers: dict) -> McpSetup:
        """Mount, over Antigravity's own server list, that list plus the project's servers.

        Antigravity has no flag for extra servers: it reads ``~/.gemini/config/mcp_config.json``,
        which is the developer's own file in the sandbox (``.gemini`` is persistent). Writing
        the project's servers there would keep them for every later run; a merged copy
        mounted over it lasts for this run only. bwrap can mount over a file, the macOS
        sandbox cannot.
        """
        if sys.platform == "darwin":
            logger.warning(
                "Antigravity only reads its own MCP server list, which odev cannot swap on macOS: ignoring the project's."
            )
            return McpSetup()

        host_file = self.host_home / ".gemini" / "config" / "mcp_config.json"

        try:
            existing = json.loads(host_file.read_text()) if host_file.is_file() else {}
        except (OSError, ValueError) as e:
            logger.warning(f"Could not read {host_file}, the project's MCP servers replace its own for this run: {e}")
            existing = {}

        if not host_file.exists():
            # Something to mount over: the empty list Antigravity itself starts from.
            write_json(host_file, {"mcpServers": {}})

        path = write_json(mcp_dir / "antigravity.json", self.mcp_config(servers, existing))
        return McpSetup(binds=[(path, host_file, True, False)])
