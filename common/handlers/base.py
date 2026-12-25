import json
import os
import re
import shutil
from pathlib import Path
from typing import ClassVar

from odev.common.logging import logging

from odev.plugins.odev_plugin_ai.common.mcp import McpSetup


logger = logging.getLogger(__name__)

ODEV_WRAPPER_PATTERN = re.compile(rb"\bodev\s+ai\b")
"""What gives away a script that only hands the agent's name back to ``odev ai``.

Installers put such a wrapper on PATH under the agent's own name (``claude`` running
``odev ai -f``), so that typing the agent's name lands in the sandbox. Inside the
sandbox the same name must reach the real binary, or the wrapper starts odev again.
"""

WRAPPER_MAX_SIZE = 4096
"""Above this size a file on PATH is taken for a real binary and not read."""


def is_odev_wrapper(path: Path) -> bool:
    """Tell whether ``path`` is a small script that calls back into ``odev ai``."""
    try:
        if path.stat().st_size > WRAPPER_MAX_SIZE:
            return False
        content = path.read_bytes()
    except OSError:
        return False
    return content.startswith(b"#!") and bool(ODEV_WRAPPER_PATTERN.search(content))


def which_agent(name: str) -> str | None:
    """Return the absolute path of the agent CLI ``name``, skipping odev's own wrappers.

    :param name: The command name of the agent, as typed on a shell.
    :return: The first executable on PATH by that name that is not an odev wrapper, or
        None when there is none.
    """
    for directory in os.environ.get("PATH", os.defpath).split(os.pathsep):
        if not directory:
            continue
        found = shutil.which(name, path=directory)
        if found and not is_odev_wrapper(Path(found)):
            return str(Path(found).absolute())
    return None


AGENT_BINARIES: dict[str, tuple[str, str | None]] = {
    "opencode-cli": ("opencode", ".opencode/bin/opencode"),
}
"""The binary of an agent whose odev name is not its command, and where its installer puts it.

opencode's own installer drops it in ``~/.opencode/bin``, on PATH only for the shells whose
startup file it edits: a launcher (Odesk) started from the desktop does not have it.
"""


def find_agent(cli: str, home: Path | None = None) -> str | None:
    """Return the absolute path of the binary of the agent odev calls ``cli``, or None.

    :param cli: The agent as odev names it (``--cli``), which may differ from its command.
    :param home: The home to look for its default install in, the current user's by default.
    """
    name, default_install = AGENT_BINARIES.get(cli, (cli, None))
    if found := which_agent(name):
        return found
    if default_install:
        path = (home or Path.home()) / default_install
        if path.is_file() and os.access(path, os.X_OK):
            return str(path)
    return None


class BaseAgentHandler:
    resolves_latest_natively: bool = False
    """Whether the CLI resolves "the latest session" on its own.

    An agent that does gets the ask passed straight through to it, and is the better
    answer: it reads its own store, and knows which of its sessions is resumable.
    """

    exports_github_token: bool = True
    """Whether the GitHub token of the user is handed to the agent as `GITHUB_TOKEN` / `GH_TOKEN`.

    An agent that signs in with its own GitHub account must not get it: it would take the token
    over its login, and fail when the token lacks the rights the agent needs.
    """

    #: Environment variables this agent's CLI needs inside the sandbox, on top of the common ones.
    agent_env: ClassVar[dict[str, str]] = {}

    #: The flag adding text to the system prompt of this agent, if it has one. The note
    #: on the sandbox goes there when it can: it then reaches a session started without
    #: a prompt, and every resumed one. Otherwise it is prefixed to the prompt.
    system_prompt_flag: str | None = None

    #: The global instructions file of this agent, relative to the home. When it is the shared
    #: ``AGENTS.md``, the agent learns about the sandbox from the ``SANDBOX.md`` it imports.
    instructions_file: str | None = None

    #: Set by ``--structured``: the agent talks in JSON lines on stdin/stdout to the app showing
    #: the conversation, instead of drawing on a terminal.
    structured: bool = False

    #: The JSON lines an agent speaks with ``--structured``, for the app to read them: ``claude``
    #: (Claude Code's stream-json), ``acp`` (the Agent Client Protocol) or ``agy`` (Antigravity's
    #: stream-json). None when the agent has no such mode.
    structured_protocol: str | None = None

    #: Set by ``--remote-control``: the session can be followed and driven from another device
    #: (a phone), through the agent's own remote control.
    remote_control: bool = False

    #: What starts the agent with its remote control on. None when the agent has none to start with.
    remote_control_flag: str | None = None

    def _with_remote_control(self, cmd: list[str]) -> list[str]:
        """``cmd`` with the agent's remote control on, when asked: last, so that a flag taking an
        optional name (Claude's) does not take the prompt or a path for it.
        """
        if self.remote_control and self.remote_control_flag and not self.structured:
            cmd.append(self.remote_control_flag)
        return cmd

    def __init__(self, cli, host_home, odev):
        self.cli = cli
        self.host_home = host_home
        self.odev = odev
        #: A settings file of the agent passed to the session (Claude only, see ``--settings``).
        self.settings_file: Path | None = None

    def get_config_dirs(self):
        """Return relative paths of config directories for this agent."""
        return []

    def get_persistent_dirs(self):
        """Return which config directories should be persistent (bind-mounted)."""
        return []

    def get_config_files(self):
        """Return relative paths of host files that should be bind-mounted."""
        return []

    def get_creds_files(self):
        """Return names of credential files to copy if not persistent."""
        return []

    def get_agent_config_rel_path(self):
        """Return the relative path to the agent's main configuration directory."""
        return

    def get_global_config_name(self):
        """Return name of global config file (e.g. .claude.json)."""
        return

    def inject_trust(self, target_dir, trusted_paths):
        """Inject trusted paths into the agent's config."""
        try:
            # Standard trustedFolders.json supported by many odev-compatible agents
            trust_file = target_dir / "trustedFolders.json"
            trust_data = json.loads(trust_file.read_text()) if trust_file.exists() else {}
            for path in trusted_paths:
                trust_data[path] = "TRUST_FOLDER"
            trust_file.write_text(json.dumps(trust_data, indent=2))
        except (OSError, ValueError, AttributeError) as e:
            logger.debug(f"Failed to inject generic trust: {e}")

    def cleanup_junk(self, target_dir):
        """Clean up junk files that might cause leakage or crashes."""

    @classmethod
    def ensure_skills_discoverable(cls) -> None:
        """Reconcile where the `skills` CLI installs skills with where this agent looks for them.

        Called before suggesting a `skills add` command; override when this agent's global
        skills directory differs from what the `skills` npm package targets for it.
        """

    def get_latest_session_id(self, cwd=None):
        """Return the id of the most recent session of this agent, or None.

        Each CLI keeps its conversations in a store of its own shape, so the answer
        belongs to the handler rather than to :class:`AgentCLI`: a lookup written for
        one agent and applied to all of them is a lookup that finds nothing for the
        others, and reports it as "no previous session" rather than as "I do not know
        where this agent keeps them".

        :param cwd: The directory the resumed run works in. Sessions are per-directory
            for most agents, and the one to resume is the last one of *this* place.
        """
        return

    def update_command(self) -> list[str] | None:
        """Return the argv that updates this agent's CLI in place, to run on the host.

        The agent runs inside a network-isolated sandbox whose copy of the install is
        read-only, so it can never update itself there. odev runs this on the host before
        entering the sandbox instead. The default is None: this agent has no known in-place
        update command, so the check is skipped rather than guessed at.
        """
        return None

    def prepare_login(self, console, config, headless: bool) -> None:
        """Make sure the login of the agent can be read from inside the sandbox, on the host.

        Run before the sandbox starts, with odev's ``console`` to ask and its ``config`` to
        remember the answer. Default: nothing to do, the agent keeps its login in a file of
        a config dir that is mounted in the sandbox.
        """

    def get_command(self, prompt, resume, all_candidate_paths, model, headless, yolo, mcp_server_names=()):  # noqa: PLR0913 - every agent needs the full invocation context
        """Build the command line for the agent."""
        raise NotImplementedError

    def prepare_mcp(self, mcp_dir: Path, servers: dict) -> McpSetup:
        """Hand MCP ``servers`` (in the ``.mcp.json`` format, see `common.mcp`) to the agent.

        ``mcp_dir`` is a folder the agent reads at the same path inside the sandbox, where
        the handler writes the file its CLI expects; the returned setup says how the CLI
        finds it (arguments, environment, binds).

        Default: this agent CLI has no known way to take servers, so they are dropped
        with a warning instead of silently changing what the agent can do.
        """
        logger.warning(f"The {self.cli!r} CLI does not support MCP servers; ignoring the ones configured for it.")
        return McpSetup()

    def _guest_paths(self, all_candidate_paths: list[str]) -> list[str]:
        return all_candidate_paths
