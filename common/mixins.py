"""Common mixins for AI-related commands."""

from typing import TYPE_CHECKING, ClassVar


if TYPE_CHECKING:
    from odev.common.args import Namespace
    from odev.common.config import Config
    from odev.common.console import Console
    from odev.common.odev import Odev

import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from odev.common import args, progress
from odev.common.console import console
from odev.common.databases.local import LocalDatabase
from odev.common.logging import logging
from odev.common.odoobin import OdoobinProcess
from odev.common.version import OdooVersion

from odev.plugins.odev_plugin_ai.common.agent import AgentCLI
from odev.plugins.odev_plugin_ai.common.agents_md import ensure_agents_md, ensure_sandbox_md
from odev.plugins.odev_plugin_ai.common.clipboard import ClipboardFolderError, prepare_clipboard
from odev.plugins.odev_plugin_ai.common.handlers.base import find_agent
from odev.plugins.odev_plugin_ai.common.sandbox import get_sandbox_class
from odev.plugins.odev_plugin_ai.common.sandbox.base import (
    forget_git_entries,
    prefetch_git_entries,
)
from odev.plugins.odev_plugin_ai.common.secret_scan import build_report, log_report, trusted_scan_roots
from odev.plugins.odev_plugin_ai.common.skills import (
    SKILLS_REPO,
    ensure_skills,
    extra_skill_repositories,
    skills_clone_path,
)


logger = logging.getLogger(__name__)

_USER_DIR_LINE = re.compile(r'^\s*XDG_[A-Z_]+_DIR\s*=\s*"(?P<path>.*)"\s*$')
"""A line of the freedesktop ``user-dirs.dirs`` file, e.g. ``XDG_DOWNLOAD_DIR="$HOME/..."``."""


USUAL_USER_DIRS = (
    "Desktop",
    "Documents",
    "Downloads",
    "Library",
    "Movies",
    "Music",
    "Pictures",
    "Public",
    "Templates",
    "Videos",
)
"""The personal folders' usual names, for a home without ``user-dirs.dirs``."""

SYSTEM_DIRS = frozenset(
    Path(d)
    for d in (
        "/",
        "/Applications",
        "/Library",
        "/System",
        "/Users",
        "/Volumes",
        "/bin",
        "/boot",
        "/etc",
        "/home",
        "/lib",
        "/opt",
        "/private",
        # macOS: /etc, /tmp and /var are links to these, and the folder is compared resolved.
        "/private/etc",
        "/private/tmp",
        "/private/var",
        "/root",
        "/sbin",
        "/srv",
        "/usr",
        "/var",
    )
)
"""System folders, never a working directory (a project below ``/opt`` or ``/srv`` is fine)."""

SECRET_DIRS = (".aws", ".config/gh", ".config/odev", ".docker", ".gnupg", ".kube", ".password-store", ".ssh")
"""Folders of the home holding keys, tokens or odev's own settings, nothing inside them handed to an agent."""

SETTINGS_ROOTS = (".config", ".local", ".local/share")
"""Settings folders of the home, too broad as a whole."""


def is_sensitive_dir(target: Path, home: Path) -> bool:
    """Return whether ``target`` (resolved) is a system folder or holds the user's keys or settings."""
    return (
        target in SYSTEM_DIRS
        or any(target == home / d or home / d in target.parents for d in SECRET_DIRS)
        or any(target == home / d for d in SETTINGS_ROOTS)
    )


def home_root_folders(home: Path) -> set[Path]:
    """Return the personal top-level folders sitting directly under ``home``.

    These are the XDG user directories a desktop sets up - Documents, Downloads and the
    like. Their names are read from the freedesktop ``user-dirs.dirs`` config rather than
    hardcoded, so they are whatever the distribution and the user's language made them
    (``Téléchargements``, ``Images``, ``Bureau``...). An agent launched straight in one of
    them would be handed the whole folder, so the run falls back to the playground there;
    anything deeper opens in place, exposing only that subfolder.

    When the config is absent (macOS, WSL, a minimal Linux) the folders are not named anywhere
    but still hold the user's files: their usual names stand in.
    """
    config_home = Path(os.environ.get("XDG_CONFIG_HOME") or home / ".config")
    try:
        lines = (config_home / "user-dirs.dirs").read_text(encoding="utf-8").splitlines()
    except OSError:
        return {home / name for name in USUAL_USER_DIRS}

    folders: set[Path] = set()
    for line in lines:
        match = _USER_DIR_LINE.match(line)
        if not match:
            continue
        # Values are written relative to $HOME; an unset directory points at $HOME itself.
        expanded = match.group("path").replace("${HOME}", str(home)).replace("$HOME", str(home))
        try:
            path = Path(expanded).resolve()
        except OSError:
            continue
        # Keep only folders directly under home: a user dir pointing elsewhere - or at
        # home itself, meaning disabled - is not a top-level personal folder to guard.
        if path != home and path.parent == home:
            folders.add(path)
    return folders


CLI_UPDATE_TIMEOUT = 180
"""Seconds a host-side CLI update may take before it is given up on.

Downloading and installing a release can take a while on a slow connection, but it must
not hold a launch hostage: past this, the already-installed CLI runs as it is.
"""

GUIDELINES_SKILL = "odoo_coding_guidelines"
"""Skill carrying how Odoo code is written: module layout, per-language conventions, and
what a change is allowed to touch.

Needed by every command here, not only the ones that write code: each of them puts an
agent in front of a client's checkout, and the rule that a dev reformats nothing it was
not asked to reformat - and runs pre-commit only where the repository configures it -
holds whether the agent is scaffolding a module, fixing a test or reading the code.
"""


STRUCTURED_PROMPT_TYPE = "odev_prompt"
"""The type of the JSON line handing the app the prompt odev made, with ``--structured``."""


def write_structured_prompt(prompt: str, stream=None) -> None:
    """Write the prompt odev made to stdout as one JSON line, before the agent's own lines.

    With ``--structured`` the agent takes its messages from the app in front, not from its
    command line: a prompt odev composed (a command's preamble, the note naming a pasted task's
    file) would be lost. The app reads this line first and sends the prompt as the first message.
    """
    stream = stream or sys.stdout
    stream.write(json.dumps({"type": STRUCTURED_PROMPT_TYPE, "text": prompt}) + "\n")
    stream.flush()


class AICommandMixin:
    """Mixin for commands that use AI agents.

    Provides common arguments: cli, model, yolo.
    """

    if TYPE_CHECKING:
        odev: "Odev"
        args: "Namespace"
        config: "Config"
        console: "Console"
        _name: str

    sandbox_repository: Path | None = None
    """A checkout of the code the run is about, to work in ahead of anywhere else.

    Set by the command that knows how to find one - which is not this plugin: what
    links a task, a database and a repository together lives where tasks and hosted
    databases do. Here it is a path, taken on trust and bound into the sandbox.
    """

    sandbox_scope: str | None = None
    """Optional scope used by commands that isolate sandbox playground data."""

    required_skills: ClassVar[list[str]] = ["odev", GUIDELINES_SKILL]
    """Skills the agent needs to run this command, installed before it starts.

    Declared by the command rather than decided from its name: a command knows what
    method its prompt leans on, and a prompt that points at a skill the agent was never
    given is a prompt missing the half that was moved out of it. A command whose skills
    depend on the run appends to this before calling :meth:`run_ai_agent`.
    """

    cli = args.String(
        aliases=["--cli"],
        description="The CLI AI agent to use (claude, agy, copilot, or opencode-cli).",
        default=None,
        choices=["claude", "agy", "copilot", "opencode-cli"],
    )

    model = args.String(
        aliases=["--model"],
        description="The specific model to use for the chosen AI agent.",
        default=None,
    )
    settings = args.String(
        aliases=["--settings"],
        description="Claude only: a Claude Code settings file for the session (`claude --settings`), e.g. to "
        "use another inference server through its `env`. Defaults to the `ai.claude_settings` config value; "
        "`--settings=` starts without one.",
        default=None,
    )
    yolo = args.Flag(
        aliases=["-y", "--yolo"],
        description="Automatically accept all AI commands (YOLO mode).",
        default=False,
    )

    headless = args.Flag(
        aliases=["-H", "--headless"],
        description="Run the AI agent in non-interactive (headless) mode.",
        default=False,
    )

    structured = args.Flag(
        aliases=["--structured"],
        description="Talk to the agent in JSON lines on stdin/stdout instead of a terminal, for an app "
        "showing the conversation (Claude, Antigravity, Copilot and OpenCode). odev's own messages go to stderr.",
        default=False,
    )

    resume = args.String(
        aliases=["--resume"],
        description="Resume a previous AI session, by id or 'latest'. Defaults to the latest session, "
        "which is the last one held in the directory the run works in.",
        default=None,
        # A bare --resume means the latest session: it is the only one a developer can
        # name without going to look it up, and asking to resume without saying which
        # session has no other reading.
        nargs="?",
        const="latest",
    )

    edit = args.Flag(
        # -E rather than the -e this reads like: `scaffold` spends -e on --no-excalidraw,
        # and a second command registering the same letter is a parser that refuses to
        # build - the command stops existing rather than the flag being ignored.
        aliases=["-E", "--edit"],
        description="Open the prompt in $EDITOR before sending it; save it empty to abort the run.",
        default=False,
    )

    dirs = args.List(
        aliases=["-d", "--dirs"],
        description="Comma-separated list of extra directories to include in the sandbox (read-write).",
        default=[],
    )
    clipboard = args.String(
        aliases=["--clipboard"],
        description="""An empty folder Odesk relays the images the user pastes through (Linux): odev puts
        xclip, wl-paste and xsel stand-ins in it that serve only those images, read-only in the sandbox.""",
        default=None,
    )
    net_filter = args.String(
        aliases=["--net-filter"],
        description="""The network filter for this run only (Linux): `on` asks before any host outside the allowed
        ones, `off` gives the sandbox the network unfiltered. Defaults to `ai.net_filter`.""",
        default=None,
        choices=["on", "audit", "off"],
    )
    ro_dirs = args.List(
        aliases=["--ro-dirs"],
        description="""Comma-separated list of extra directories the sandbox reads but cannot change: tools or
        references a later session runs or trusts.""",
        default=[],
    )

    profile = args.String(
        aliases=["--profile"],
        description="""The profile to run as (e.g. odoo, perso): its own GitHub token and allowed hosts.
        Defaults to the ODESK_PROFILE environment variable, which Odesk sets.""",
        default=None,
    )
    sandbox = args.Flag(
        aliases=["--sandbox"],
        description="Force the agent to run in a throwaway playground instead of the current directory.",
        default=False,
    )

    allow_customer_data = args.Flag(
        aliases=["--allow-customer-data"],
        description="Clone the database into the sandbox even if it appears to contain customer data "
        "(for launchers like Odesk that already confirmed with the user).",
        default=False,
    )

    version = args.String(
        aliases=["-V", "--version"],
        description="""Launch the AI agent in the worktree directory of a specific Odoo version
        (e.g. 17.0, saas-17.2, master) instead of a database's linked repository. The worktree is
        created and updated automatically if needed. Takes precedence over a database's repository
        path if both a database and a version are given.""",
        default=None,
    )

    def _ensure_sandbox_supported(self) -> None:
        """Verify that this host can run the AI sandbox; raise otherwise.

        When the only thing standing in the way is the Ubuntu AppArmor restriction on
        unprivileged user namespaces, the plugin setup can install a bwrap profile that
        lifts it. Rather than leave the user to copy shell commands out of the error, we
        offer to run that setup in place and re-check.
        """
        try:
            sandbox_cls = get_sandbox_class()
        except RuntimeError as e:
            console.print(f"\n[bold red]Error:[/] {e}")
            raise self.error(str(e)) from e

        supported, message = sandbox_cls.check_support()
        if supported:
            return

        console.print(f"\n[bold red]Error:[/] {message}")

        if self._offer_bwrap_setup():
            supported, message = sandbox_cls.check_support()
            if supported:
                return
            console.print(f"\n[bold red]Error:[/] {message}")

        raise self.error("AI sandbox backend is not available on this host.")

    def _offer_bwrap_setup(self) -> bool:
        """Offer to run the plugin setup to repair a fixable bwrap AppArmor restriction.

        :return: Whether the setup was run (the caller should then re-check support).
        :rtype: bool
        """
        # Imported here: at module load it would be an import cycle.
        from odev.plugins.odev_plugin_ai import setup as plugin_setup  # noqa: PLC0415

        # The profile only helps when the AppArmor user-namespace restriction is actually
        # what is blocking bwrap; for anything else (e.g. bwrap not installed) setup is a no-op.
        if not plugin_setup._restriction_active() or not shutil.which("bwrap"):
            return False

        if not console.confirm(
            "This can be fixed by configuring the AppArmor profile for bwrap. "
            "Run the AI plugin setup now? (you may be prompted for your sudo password)",
            default=True,
        ):
            return False

        plugin_setup.setup(self.odev)
        return True

    def _ensure_cli_installed(self, final_cli: str) -> None:
        """Hard-fail with a helpful message if the chosen CLI isn't on PATH."""
        if find_agent(final_cli):
            return
        install_hints = {
            "claude": "  npm install -g @anthropic-ai/claude-code",
            "agy": "  curl -fsSL https://antigravity.google/cli/install.sh | bash",
            "copilot": "  gh extension install github/gh-copilot",
            "opencode-cli": "  curl -fsSL https://opencode.ai/install | bash",
        }
        hint = install_hints.get(final_cli, "")
        console.print(
            f"\n[bold red]Error:[/] AI CLI '{final_cli}' is not installed (not found in PATH).\n"
            + (f"Install it with:\n{hint}\n" if hint else "")
        )
        raise self.error(f"AI CLI '{final_cli}' is not installed.")

    def _resolve_cli(self) -> str:
        """Return the AI CLI to run, asking for a favorite the first time around."""
        all_clis = ["claude", "agy", "copilot", "opencode-cli"]
        chosen_cli = self.args.cli
        favorite_cli = self.config.ai.favorite_cli

        if not favorite_cli:
            available = [c for c in all_clis if find_agent(c)]
            if not available:
                logger.warning("No AI CLI tools found in PATH.")
                favorite_cli = "claude"
            elif len(available) == 1:
                favorite_cli = available[0]
                self.config.ai.favorite_cli = favorite_cli
                logger.info(f"Setting your only detected AI CLI '{favorite_cli}' as favorite.")
            else:
                if self.args.headless:
                    favorite_cli = available[0]
                else:
                    favorite_cli = self.console.select(
                        "Which AI CLI tool do you want to use as your favorite?",
                        choices=[(c, c) for c in available],
                    )
                self.config.ai.favorite_cli = favorite_cli
                logger.info(f"Setting '{favorite_cli}' as your favorite AI CLI.")

        # An explicit --cli is a one-off choice: it does not ask to replace the favorite, which
        # interrupted every start from a launcher (Odesk) passing --cli each time.
        return chosen_cli or favorite_cli or "claude"

    def _resolve_model(self) -> str:
        """Return the model to use, taken from the --model argument or defaulting to 'auto'."""
        return self.args.model or "auto"

    def get_ai_agent(self) -> AgentCLI:
        """Initialize and return an AgentCLI instance based on command arguments.

        Handles favorite CLI selection; the model comes from the --model argument.
        """
        self._ensure_sandbox_supported()

        if self.args.headless:
            self.console.bypass_prompt = True
        if self.args.structured:
            # stdout carries the agent's JSON stream: odev's own output must not mix into it, and
            # the app in front answers the questions odev would ask in a terminal.
            self.console.file = sys.stderr
            self.console.bypass_prompt = True

        final_cli = self._resolve_cli()
        self._ensure_cli_installed(final_cli)
        final_model = self._resolve_model()

        agent = AgentCLI(
            cli=final_cli,
            model=final_model,
            yolo=self.args.yolo,
            headless=self.args.headless,
            edit=self.args.edit,
            profile=self.args.profile or os.environ.get("ODESK_PROFILE") or None,
            settings=self._resolve_settings(final_cli),
            # A pasted task is written by others (a client, an e-mail): no GitHub write, no command unasked.
            untrusted_prompt=bool(getattr(self.args, "paste", False)),
            plan_first=bool(getattr(self.args, "plan", False)),
        )
        if self.args.structured:
            if not agent.handler.structured_protocol:
                raise self.error(f"--structured is not available with {final_cli}.")
            agent.handler.structured = True
        self._auto_update_cli(agent, final_cli)
        return agent

    def _resolve_settings(self, final_cli: str) -> Path | None:
        """The Claude settings file of the run: ``--settings``, else ``ai.claude_settings``, else none."""
        explicit = self.args.settings is not None
        value = self.args.settings if explicit else self.config.ai.claude_settings
        if not value:
            return None
        if final_cli != "claude":
            if explicit:
                raise self.error(f"--settings is for Claude only, not '{final_cli}'.")
            return None
        path = Path(value).expanduser().resolve()
        try:
            settings = json.loads(path.read_text())
        except (OSError, ValueError) as error:
            raise self.error(f"Cannot read the Claude settings file {path}: {error}") from error
        if not isinstance(settings, dict):
            raise self.error(f"The Claude settings file {path} is not a JSON object.")
        return path

    def _auto_update_cli(self, agent: AgentCLI, cli: str) -> None:
        """Update the agent CLI on the host before it runs sandboxed, when due.

        The sandbox has no network and its copy of the install is read-only, so the agent
        can never update itself from inside it. odev does it here instead - on the host,
        where the install and the network are - so a run always starts on the latest CLI.

        Throttled per CLI (see `ai.update_interval`) so a launch does not pay for a network
        round-trip every time, and best-effort: an update that is offline, slow or failing
        must never stop a run that the installed CLI can already serve.
        """
        if not self.config.ai.is_update_needed(cli):
            return

        cmd = agent.handler.update_command()
        if not cmd:
            return

        logger.info(f"Checking for a '{cli}' update (it cannot update itself inside the sandbox)...")
        try:
            result = subprocess.run(  # noqa: S603 - argv built from the handler, no shell
                cmd, capture_output=True, text=True, timeout=CLI_UPDATE_TIMEOUT, check=False
            )
        except (OSError, subprocess.SubprocessError) as e:
            # A missing binary, a crash or a timeout: the installed CLI still runs, so this
            # is noted and stepped over, not raised. The date is left untouched so the next
            # launch retries rather than waiting out the whole interval on a transient error.
            logger.debug(f"Could not check for a '{cli}' update: {e}")
            return

        # Record the attempt whether or not a new version was found: a check that ran and
        # reported "up to date" is still a check, and the throttle counts checks, not updates.
        self.config.ai.set_update_date(cli, datetime.now())

        output = (result.stdout or result.stderr or "").strip()
        if result.returncode != 0:
            logger.debug(f"The '{cli}' update check exited {result.returncode}: {output or '(no output)'}")
            return

        logger.debug(f"The '{cli}' update check reported: {output or '(no output)'}")

    def _database_has_demo(self, database_obj) -> bool:
        """Return True if the database has demo data installed."""
        try:
            # Standard Odoo way to check if demo data is loaded
            result = database_obj.query("SELECT COUNT(*) FROM ir_module_module WHERE demo = true")
            if result and result[0][0] > 0:
                return True

            # Fallback for older versions or specific configurations
            result = database_obj.query("SELECT COUNT(*) FROM ir_module_module_demo")
            return bool(result and result[0][0] > 0)
        except Exception:  # noqa: BLE001 - any query failure means we cannot tell, assume no demo data
            return False

    def _database_is_neutralized(self, database_obj) -> bool:
        """Return True if the database has been neutralized."""
        try:
            result = database_obj.query("SELECT value FROM ir_config_parameter WHERE key = 'database.is_neutralized'")
            return bool(result and result[0][0] == "true")
        except Exception:  # noqa: BLE001 - any query failure means we cannot tell, assume not neutralized
            return False

    def _ensure_database_safety(self, database_name: str | None) -> bool:
        """Check if the database contains customer data and ask for confirmation if it does.

        Returns True if the data should be cloned into the sandbox, False otherwise.
        """
        if not database_name:
            return False

        db = LocalDatabase(database_name)
        if not db.exists:
            return False

        has_demo = self._database_has_demo(db)
        is_neutralized = self._database_is_neutralized(db)

        # If it has NO demo data OR it IS neutralized, it likely has customer data.
        has_customer_data = not has_demo or is_neutralized

        if has_customer_data:
            reason = (
                "no demo data detected" if not has_demo else "database is neutralized (indicates a production copy)"
            )
            logger.warning(f"Database '{database_name}' appears to contain customer data ({reason}).")

            # Before --yolo: asking for the data explicitly wins over the default of leaving it out.
            if getattr(self.args, "allow_customer_data", False):
                return True

            if self.args.yolo:
                # YOLO: don't clone sensible data, but proceed
                return False

            if not self.console.confirm(
                f"Are you sure you want to proceed with AI operations on database '{database_name}'?",
                default=False,
            ):
                return False

        return True

    def _prepare_odoo_environment(self, versions: list[str]) -> dict[str, bool]:
        """Ensure required Odoo worktrees are present and up-to-date.

        For each version, clones the worktree if missing then pulls the latest.
        Returns a mapping of version → bool indicating whether the worktree is
        available after the attempt. Callers can use this to conditionally include
        source-code context in their AI prompt.
        """
        available: dict[str, bool] = {}
        for version in versions:
            if not version:
                continue
            logger.info(f"Preparing Odoo {version} environment...")
            worktree_path = self.odev.worktrees_path / version
            try:
                if not worktree_path.exists():
                    self.odev.run_command("worktree", "-C", version, "-V", version)
            except Exception as e:  # noqa: BLE001 - a broken version must not abort the other ones
                logger.warning(f"Could not prepare Odoo {version} environment: {e}")
            self._pull_odoo_worktree(version)
            available[version] = worktree_path.exists()
        return available

    def _pull_odoo_worktree(self, name: str | None) -> None:
        """Pull the Odoo worktree ``name`` when `repositories.interval` says it is due.

        The same schedule `odev run` keeps for the worktree a database runs on, so a
        launch of `odev ai` brings the Odoo source the agent reads and runs up to date
        just as often - and no more, the date being shared with `odev run` and `odev pull`.
        A worktree that does not exist is left alone: creating one is a clone the run
        did not ask for. Best-effort: offline or failing, the run goes on the source it has.
        """
        if not name or not (self.odev.worktrees_path / name).exists():
            return

        try:
            if self.odev.config.repositories.is_pull_needed(name):
                self.odev.run_command("pull", "-V", name)
        except Exception as e:  # noqa: BLE001 - a failed pull must not stop the run
            logger.warning(f"Could not pull the Odoo worktree {name!r}: {e}")

    def _odoo_worktree_of_run(self, database: str | None) -> str | None:
        """Return the name of the Odoo worktree the run works against, if one can be told.

        That of the database when one is given - the worktree it runs on, which may not
        be named after its version - and otherwise the version of the checkout the run
        stands in, whose worktree is the one the sandbox venv is picked for.
        """
        if database:
            try:
                db = LocalDatabase(database)
                if db.exists and db.process:
                    return db.process.worktree
            except Exception as e:  # noqa: BLE001 - a database we cannot read has no worktree to pull
                logger.debug(f"Could not tell the worktree of database {database!r}: {e}")
            return None

        cwd_version = self._version_from_cwd()
        return str(cwd_version) if cwd_version else None

    def _get_sandbox_dirs(
        self, database_name: str | None = None, version: str | None = None, cwd: Path | None = None
    ) -> list[str]:
        """Return the directories of the sandbox, resolving them once per run.

        Cached because a command asks for them more than once - where to write the
        artifacts of a run, then where to sandbox the agent - and resolving the same
        answer twice announces it twice: a run picking the playground said so on two
        consecutive lines, which reads like it happened twice.

        The repository to work in is read off the command rather than passed here: the
        two callers of a run - the one placing its artifacts and the one sandboxing the
        agent - have to agree, and an argument only one of them passes makes them
        disagree silently, by missing the cache.
        """
        cache = self.__dict__.setdefault("_sandbox_dirs_cache", {})
        key = (database_name, version, str(cwd) if cwd is not None else None, self.sandbox_repository)

        if key not in cache:
            cache[key] = self._resolve_sandbox_dirs(database_name, version, cwd)

        return cache[key]

    @staticmethod
    def _version_from_cwd(cwd: Path | None = None) -> OdooVersion | None:
        """Return the Odoo version of the addons in the current directory, if any.

        A developer sitting in a client's checkout is working against the version that
        checkout is built for, whatever the task's subscription in Ps-Tools happens to
        name - which can be stale, or point at another database entirely. So the folder
        is read first, and only when it holds no addon that names a version does the run
        fall back to the task. ``version_from_addons`` reads the manifests directly below
        the directory, so this speaks only when it is the root of a checkout.
        """
        target = (cwd or Path.cwd()).resolve()
        try:
            return OdoobinProcess.version_from_addons(target)
        except Exception as e:  # noqa: BLE001 - a folder we cannot read is a version we do not have
            logger.debug(f"Could not read an Odoo version from {target}: {e}")
            return None

    @staticmethod
    def _platform_from_cwd(cwd: Path | None = None) -> str | None:
        """Return the hosting - ``"sh"`` or ``"saas"`` - of the checkout in the current
        directory, or ``None`` when it is not a checkout this can read.

        The folder tells the two apart by what its modules carry: Python that is more
        than metadata or a packaging script - a model, a controller, a wizard, anything
        installable - is code SaaS does not run, so a checkout holding some is Odoo.sh and
        one holding none is SaaS. It outranks the
        task's subscription in Ps-Tools, which can name the wrong one. It says nothing
        about on-premise, which from the files alone looks exactly like Odoo.sh, so a run
        that may be on-premise still asks rather than trusting this.
        """
        # Metadata and the packaging/tooling scripts a data-only module can still carry:
        # present or not, they say nothing about whether the module is installable code.
        ignored = {"__init__.py", "__manifest__.py", "__openerp__.py", "setup.py", "conftest.py"}
        target = (cwd or Path.cwd()).resolve()
        try:
            # Gate on it being an addons checkout at all, so a stray .py in some unrelated
            # folder is not read as a hosting.
            if OdoobinProcess.version_from_addons(target) is None:
                return None

            modules = [p for p in target.iterdir() if p.is_dir() and OdoobinProcess.check_addon_path(p)]
            if not modules:
                return None

            has_python = any(py.name not in ignored for module in modules for py in module.rglob("*.py"))
        except OSError as e:
            logger.debug(f"Could not read a hosting from {target}: {e}")
            return None
        return "sh" if has_python else "saas"

    def _resolve_sandbox_dirs(
        self, database_name: str | None = None, version: str | None = None, cwd: Path | None = None
    ) -> list[str]:
        """Work out the list of directories to include in the sandbox.

        The first directory in the list is the working directory of the agent, in
        decreasing order of how much it says about the task:

        1. the worktree of the Odoo version passed to ``-V``, which the developer named
           explicitly and so outranks anything inferred from a database;
        2. the addons paths of a local database, which are the checkouts it runs on;
        3. :attr:`sandbox_repository`, the checkout of the code the run is about, which
           a command resolved for itself - the only code a hosted database can offer,
           running nowhere local;
        4. the directory the command was called from, as long as it is a real piece of
           work rather than the home directory itself, one of its standard personal
           folders (Documents, Downloads, ...) or odev's own home;
        5. the playground, which exposes no personal folder to the agent - also forced by
           ``--sandbox``.
        """
        if version:
            normalized_version = str(OdooVersion(version))
            available = self._prepare_odoo_environment([normalized_version])
            if available.get(normalized_version):
                return [str((self.odev.worktrees_path / normalized_version).resolve())]
            logger.warning(f"Could not prepare a worktree for Odoo {normalized_version}, falling back.")

        if database_name:
            db = LocalDatabase(database_name)
            if db.exists and db.process:
                # Try to get the repository path linked to the database
                # Using additional_addons_paths is generally safer as it's what Odoo uses
                addons_paths = db.process.additional_addons_paths
                if addons_paths:
                    return [str(p.resolve()) for p in addons_paths]

        if self.sandbox_repository is not None:
            logger.info(f"Using the repository as working directory: {self.sandbox_repository}")
            return [str(self.sandbox_repository)]

        target_dir = (cwd or Path.cwd()).resolve()
        home = Path.home().resolve()
        odev_home = self.odev.home_path.resolve()

        # The agent opens in the directory it was launched from, wherever that is, with
        # exceptions that would hand it a whole personal tree rather than one piece of work:
        # the home directory itself, one of its standard top-level folders (Documents,
        # Downloads, ...), a system folder or one of keys and settings, and odev's own home - which, with the legacy
        # layout, is the clone of odev itself. There, and whenever --sandbox is passed,
        # the run falls back to a throwaway playground that exposes no personal folder.
        in_odev_home = target_dir == odev_home or odev_home in target_dir.parents
        is_home_root = target_dir == home or target_dir in home_root_folders(home) or is_sensitive_dir(target_dir, home)

        if self.args.sandbox or is_home_root or in_odev_home:
            playground = self.odev.home_path / "playground"
            playground.mkdir(parents=True, exist_ok=True)
            logger.info(f"Using AI playground sandbox: {playground}")
            return [str(playground)]

        return [str(target_dir)]

    def _ensure_no_secrets(self, sandbox_dirs: list[str], extra_dirs: list[str]) -> bool:
        """Scan the folders the sandbox mounts for secrets; return False to abort.

        Findings are shown by rule, file and line only, as ``odev ai-scan`` does. When something is
        found or gitleaks is missing, the user is asked whether to go on; a headless run, with no one
        to ask, does not start.
        """
        # A launcher such as Odesk scans the folders itself before starting odev and lists them in
        # ODEV_SCANNED_DIRS: scanning them again would only double the wait.
        already_scanned = [
            Path(p).resolve()
            for p in os.environ.get("ODEV_SCANNED_DIRS", "").split(os.pathsep)
            if p and Path(p).is_dir()
        ]
        targets = [
            d
            for d in [*sandbox_dirs, *extra_dirs]
            if not any(
                Path(d).resolve() == scanned or Path(d).resolve().is_relative_to(scanned) for scanned in already_scanned
            )
        ]
        if not targets:
            return True

        scan_mode = getattr(getattr(getattr(self, "config", None), "ai", None), "scan_mode", "default")
        if scan_mode == "off" and not self.args.headless:
            logger.warning("Secret scan skipped (ai.scan_mode = off).")
            return True

        # odev's Odoo worktrees and core Odoo repositories hold the Odoo source: only what was added
        # or changed in them is scanned, as reading all of it keeps gitleaks busy for minutes.
        with progress.spinner("Checking the folders the agent will see for secrets"):
            report = build_report(
                targets,
                trusted=trusted_scan_roots(self.odev),
                uncommitted_git=scan_mode == "uncommitted",
            )

        log_report(report)
        if report["status"] == "clean":
            return True

        if self.args.headless:
            logger.error("Refusing to start headless without a clean secret scan.")
            return False

        return self.console.confirm("Start the agent anyway?", default=False)

    def _skills_version(self, database: str | None, version: str | None) -> str | None:
        """Resolve the Odoo version whose source skills to add, explicit or inferred.

        A version named on the command line wins; failing that, the one of the database the run
        works on is used, so an agent gets that version's guidelines whether the developer spelled
        the version out with ``-V`` or only pointed at a database. With neither, the checkout the
        run stands in names it, as it does for the venv in :meth:`run_ai_agent`.
        """
        if version := version or self.args.version:
            return version

        if database:
            db = LocalDatabase(database)
            if db.exists and db.version:
                return str(db.version)
            return None

        cwd_version = self._version_from_cwd()
        return str(cwd_version) if cwd_version else None

    def run_ai_agent(  # noqa: PLR0913 - carries the full context of one agent run
        self,
        prompt: str,
        database: str | None = None,
        version: str | None = None,
        ephemeral_pg: bool = True,
        extra_ro_bind_dirs: list[str] | None = None,
        mcp_servers: dict | None = None,
    ) -> bool:
        """Helper to run the AI agent with common Odoo-related sandbox paths."""
        explicit_version = version or self.args.version
        sandbox_dirs = self._get_sandbox_dirs(database, explicit_version)
        extra_dirs = [str(d) for d in self.args.dirs]
        extra_ro_bind_dirs = [*(extra_ro_bind_dirs or []), *(str(d) for d in getattr(self.args, "ro_dirs", None) or [])]

        # The search for the repositories to protect takes seconds: it runs while the secret
        # scan, the questions below and PostgreSQL take their own time.
        prefetch_git_entries([*sandbox_dirs, *extra_dirs])

        # A version named with -V had its worktree pulled while the sandbox dirs were resolved;
        # otherwise the worktree of the database, or of the checkout, is pulled here when due.
        if not explicit_version:
            self._pull_odoo_worktree(self._odoo_worktree_of_run(database))

        # The venv is picked from the version the developer named, then from the checkout
        # they are standing in - but only when no database is given, whose own version is
        # the one it runs on. This is kept out of _get_sandbox_dirs on purpose: a version
        # there builds a worktree and makes it the working directory, which would replace
        # the current folder rather than just tell the agent which Python to run.
        venv_version = explicit_version or (self._version_from_cwd() if not database else None)

        # Resolved before the safety check nils a database that is not cloned: its version still
        # tells which guidelines the code runs on, even when its data is kept out of the sandbox.
        skills_version = self._skills_version(database, version)

        if database:
            should_clone = self._ensure_database_safety(database)
            if not should_clone:
                database = None

        clipboard = None
        if getattr(self.args, "clipboard", None):
            try:
                clipboard = prepare_clipboard(self.args.clipboard)
            except (ClipboardFolderError, OSError) as error:
                logger.warning(f"Pasted images will not reach the agent: {error}")

        if not self._ensure_no_secrets(sandbox_dirs, [*extra_dirs, *extra_ro_bind_dirs]):
            return False

        agent = self.get_ai_agent()
        if getattr(self.args, "net_filter", None):
            agent.net_filter = self.args.net_filter
        if clipboard is not None:
            agent.clipboard = clipboard
            extra_ro_bind_dirs.append(str(clipboard))

        agent.handler.ensure_skills_discoverable()
        ensure_agents_md()
        ensure_sandbox_md()
        ensure_skills(
            self.odev,
            self.config,
            self.required_skills,
            version=skills_version,
            refresh=not getattr(self.args, "headless", False),
        )
        # A skills repository cloned just now holds a .git the search, started before, may have missed.
        repos = [SKILLS_REPO, *extra_skill_repositories(self.config)]
        forget_git_entries(skills_clone_path(self.odev, repo) for repo in repos)

        if agent.handler.structured and prompt:
            # The agent drops the prompt (the app sends the messages): the app is handed it, first.
            write_structured_prompt(prompt)

        return agent.run(
            prompt,
            sandbox_dirs=sandbox_dirs,
            extra_bind_dirs=extra_dirs or None,
            extra_ro_bind_dirs=extra_ro_bind_dirs or None,
            mcp_servers=mcp_servers,
            database=database,
            version=str(venv_version) if venv_version else None,
            resume=self.args.resume,
            ephemeral_pg=ephemeral_pg,
        )
