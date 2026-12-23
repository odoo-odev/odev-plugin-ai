import contextlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from odev.common.connectors.git import GITHUB_DOMAIN
from odev.common.logging import logging
from odev.common.mixins.framework import OdevFrameworkMixin

from .agents_md import SANDBOX_PATH, sandbox_md_ready
from .clipboard_relay import ClipboardRelay, detect_asker, host_clipboard_readable
from .editor import PromptEditingAbortedError, edit_prompt
from .handlers import get_agent_handler
from .mcp import McpSetup, load_folder_servers
from .netproxy import NetSession, detect_github_org, valid_grant
from .postgres import PostgresSandbox
from .sandbox import ExecutionSpec, get_sandbox
from .skills import extra_skill_repositories, skills_clone_path


logger = logging.getLogger(__name__)


GIT_NOTE = (
    "Git hooks (`.git/hooks`) and repository configs (`.git/config`) are mounted read-only "
    "to protect the host: `git commit` and `git checkout` work normally, and to run linters "
    "without installing hooks use `pre-commit run` directly."
)
"""What the agent is told about the git files the sandbox protects."""


def odoo_filestore_path(host_home: Path, database: str | None) -> Path | None:
    """Return the filestore the sandbox may expose, or ``None`` to expose none.

    A filestore is granted only for an approved database (``database`` is set):
    by the time the spec is built, a declined customer-data database has already
    been reduced to ``None`` upstream (see ``_ensure_database_safety``). The path
    is scoped to that one database, never the whole Odoo data_dir.
    """
    if not database:
        return None
    return host_home / ".local" / "share" / "Odoo" / "filestore" / database


INHERITED_ENV = frozenset({"TERM", "COLORTERM", "TERM_PROGRAM", "TZ", "NO_COLOR", "FORCE_COLOR", "LANGUAGE"})
"""Variables of the user's environment the agent gets as they are: how the terminal looks, nothing secret."""

INHERITED_ENV_PREFIXES = ("LC_", "ANTHROPIC_", "CLAUDE_", "GEMINI_", "COPILOT_", "OPENCODE_")
"""Families of variables the agent gets too: the locale, and the settings and keys of the agents themselves."""


def inherited_env(environ) -> dict[str, str]:
    """Return what the agent keeps of the user's environment; everything else is left out.

    The sandbox starts from an empty environment: exported cloud keys, database passwords or
    tokens (AWS_*, PGPASSWORD, VAULT_TOKEN…) never reach the agent, nor whatever it runs.
    """
    return {k: v for k, v in environ.items() if k in INHERITED_ENV or k.startswith(INHERITED_ENV_PREFIXES)}


class AgentCLI(OdevFrameworkMixin):
    """An execution wrapper for CLI AI agents (claude, agy, copilot).

    Composes a platform-specific sandbox backend (bwrap on Linux,
    sandbox-exec/Seatbelt on macOS) and an ephemeral PostgreSQL sandbox.
    """

    def __init__(  # noqa: PLR0913 - the run's options, all keyword-defaulted
        self,
        cli: str,
        model: str = "auto",
        yolo: bool = False,
        headless: bool = False,
        edit: bool = False,
        profile: str | None = None,
        settings: Path | None = None,
        untrusted_prompt: bool = False,
        plan_first: bool = False,
    ):
        super().__init__()
        host_home = Path.home().resolve()

        from odev.common.odev import Odev  # noqa: PLC0415 - avoid a circular import with the framework root

        self.cli = cli
        self.model = model
        self.headless = headless
        self.yolo = yolo or headless
        self.edit = edit and not headless
        # The folder Odesk relays pasted images through (see `common.clipboard`), if any.
        self.clipboard: Path | None = None
        self.profile = profile
        # The prompt carries content written by others (a pasted task): no write to GitHub, and
        # no command the agent runs unasked.
        self.untrusted_prompt = untrusted_prompt

        if edit and headless:
            # Nothing to open an editor on, and nobody to close it: --headless exists to
            # be run without a terminal in front of it.
            logger.warning("Ignoring --edit: there is no terminal to edit the prompt in when running headless.")
        self.handler = get_agent_handler(cli, host_home, Odev())
        self.handler.settings_file = settings
        self.handler.untrusted_prompt = untrusted_prompt
        if plan_first and not self.handler.plans:
            logger.warning(f"{cli} cannot be started on a plan: --plan is ignored, the session starts as usual.")
        self.handler.plan_first = plan_first and self.handler.plans
        self.sandbox = get_sandbox(
            cli=cli,
            handler=self.handler,
            model=model,
            yolo=self.yolo,
            headless=headless,
        )

    def _get_agent_setup(  # noqa: PLR0913 - the run's context, all of it used
        self,
        prompt: str | None,
        resume: str | None,
        all_candidate_paths: list[str],
        host_home: Path,
        cwd: str,
        mcp_server_names: tuple[str, ...] = (),
    ) -> tuple[list[str], dict[str, list[Path]]]:
        """Return the agent's command, and the folders of the home it sees, by how it sees them.

        ``rw``: where it keeps its conversations, plain data. ``ro``: what it reads only, the
        instructions and skills the host's agents trust. ``overlay``: caches and toolchains it
        may change in a throwaway layer, as shells and tools on the host run what they hold.
        Its config folders are none of them: it gets a copy (see `Sandbox._prepare_agent_config`).
        """
        ro = [
            host_home / ".agents",
            # Skills are symlinked into the agents' config dirs from these clones: mount the
            # built-in repository and every extra one configured, or their links break inside.
            # Read-only: odev runs git in them on the host.
            skills_clone_path(self.odev),
            *(skills_clone_path(self.odev, repo) for repo in extra_skill_repositories(self.odev.config)),
        ]
        overlay = [
            host_home / ".cache",
            host_home / ".config" / "rtk",
            # Node.js managers: new shells on the host source what they hold.
            *(host_home / d for d in (".nvm", ".n", ".asdf") if (host_home / d).exists()),
        ]
        rw = [host_home / d for d in self.handler.get_session_dirs(cwd)]
        # ~/.gitconfig is not among them: git on the host runs what it names (core.sshCommand,
        # core.pager, aliases…), so the sandbox reads it only (see the sandbox backends).

        # The current directory's `.env` is not mounted on its own: in a working folder the agent
        # already sees it, scanned with the folder; outside one it would be handed unscanned.
        # Claude reads its --settings file from inside the sandbox, at the same path.
        if self.handler.settings_file:
            ro.append(self.handler.settings_file)

        self.handler.prepare_login(self.console, self.config.ai, self.headless)
        agent_cmd = self.handler.get_command(
            prompt=prompt,
            resume=resume,
            all_candidate_paths=all_candidate_paths,
            model=self.model,
            headless=self.headless,
            yolo=self.yolo,
            mcp_server_names=mcp_server_names,
        )
        for d in rw:
            # Bound from the host: a folder that is not there yet is made, or nothing is kept.
            d.mkdir(parents=True, exist_ok=True)
        return agent_cmd, {
            "rw": list(dict.fromkeys(rw)),
            "ro": list(dict.fromkeys(ro)),
            "overlay": list(dict.fromkeys(overlay)),
        }

    def _build_env(
        self,
        host_home: Path,
        sandbox_path: str,
        database: str | None,
    ) -> dict[str, str]:
        """Build the platform-agnostic env dict to inject into the sandbox."""
        env: dict[str, str] = {
            "HOME": str(host_home),
            "USER": host_home.name,
            "LOGNAME": host_home.name,
            "SHELL": "/bin/bash",
            "LANG": os.environ.get("LANG", "en_US.UTF-8"),
            "PYTHONPATH": str(self.odev.path),
            "PATH": sandbox_path,
            "ODEV_NO_SSH_AGENT": "1",
            # Nobody answers prompts in the sandbox: odev assumes their defaults and works from the local clones.
            "ODEV_NON_INTERACTIVE": "1",
            "AI_SANDBOX": "1",
        }
        env.update(inherited_env(os.environ))
        if database:
            env["PGDATABASE"] = database
        if (host_home / ".rustup").is_dir():
            # The toolchain is read-only. Cargo's home is a cache of its own, never ~/.cargo,
            # which can hold registry tokens (credentials.toml) the agent has no use for.
            env["RUSTUP_HOME"] = str(host_home / ".rustup")
            env["CARGO_HOME"] = str(host_home / ".cache" / "odev-ai" / "cargo")
        return env

    def _build_sandbox_path(self, active_venv_path: Path | None, host_home: Path) -> str:
        """Compose the PATH used inside the sandbox so the agent finds tools."""
        # First: the clipboard stand-ins win over a real xclip, which has no display to reach.
        clipboard = getattr(self, "clipboard", None)
        items = [str(clipboard / "bin")] if clipboard else []
        items.append(str(Path(sys.prefix) / "bin"))
        if active_venv_path:
            items.append(str(active_venv_path / "bin"))

        # Make 'node' inside the sandbox match 'node' on the host (NVM-aware).
        host_node = shutil.which("node")
        if host_node:
            node_bin_dir = str(Path(host_node).parent)
            if node_bin_dir not in items:
                items.append(node_bin_dir)

        # Same for the PostgreSQL client tools odev runs ('psql', 'pg_dump', ...): on macOS they are
        # not in any of the directories below (Postgres.app, keg-only Homebrew 'postgresql@NN').
        host_psql = shutil.which("psql")
        if host_psql:
            psql_bin_dir = str(Path(host_psql).parent)
            if psql_bin_dir not in items:
                items.append(psql_bin_dir)

        items.extend(
            [
                str(host_home / ".npm-global" / "bin"),
                str(host_home / ".local" / "bin"),
                # cargo, rustc, rustfmt, clippy-driver: rustup's proxies, bound read-only
                str(host_home / ".cargo" / "bin"),
            ]
        )
        if sys.platform == "darwin":
            items.extend(["/opt/homebrew/bin", "/opt/homebrew/sbin", "/usr/local/bin", "/usr/local/sbin"])
        items.extend(["/usr/local/bin", "/usr/bin", "/bin"])
        # Deduplicate while preserving order
        return ":".join(dict.fromkeys(items))

    def run(  # noqa: PLR0913, PLR0915 - carries the full sandbox invocation context
        self,
        prompt: str,
        sandbox_dirs: list[str],
        extra_bind_dirs: list[str] | None = None,
        extra_ro_bind_dirs: list[str] | None = None,
        mcp_servers: dict | None = None,
        database: str | None = None,
        db_user: str | None = None,
        version: str | None = None,
        resume: str | None = None,
        ephemeral_pg: bool = True,
        cwd: str | None = None,
    ) -> bool:
        """Run the AI agent within the platform-appropriate sandbox.

        ``mcp_servers`` maps a server name to its stdio launch definition, exposing its
        tools to the agent. The servers the developer configured for the main folder (see
        `common.mcp`) come with them, a command's own winning on a name both have; only
        the command's are allowed without the agent asking first. Each definition carries its own environment: a stdio MCP
        server inherits only an allowlist from the agent, so the sandbox secrets do not
        reach it.

        ``extra_ro_bind_dirs`` are mounted readable but not writable, for source the
        agent is meant to consult rather than edit.
        """
        # Before the sandbox, the ephemeral cluster and the temporary directories of the
        # run: a prompt the developer decides against is a run that never starts, and
        # nothing it would have to clean up again has been made yet.
        if self.edit and prompt:
            try:
                prompt = edit_prompt(prompt)
            except PromptEditingAbortedError as e:
                logger.info(f"{e} Nothing was run.")
                return False

        # Reap any leftover ephemeral postgres clusters / sandbox tmp dirs
        # from previous Ctrl+C'd or crashed runs before we start fresh ones.
        PostgresSandbox.cleanup_orphans()

        host_home = Path.home().resolve()
        playground = Path(tempfile.mkdtemp(prefix=f"odev-ai-{self.cli}-"))
        sandbox_tmp = Path(tempfile.mkdtemp(prefix=f"odev-ai-tmp-{self.cli}-"))
        proxy_dir = Path(tempfile.mkdtemp(prefix="odev-ai-pg-"))
        pg_data_dir = Path(tempfile.mkdtemp(prefix="odev-ai-pgdata-"))

        # Held until the session ends: a concurrent launch reaps every `odev-ai-*` dir older
        # than a few minutes, and these are the live session's $HOME, /tmp and PG dirs.
        with (
            PostgresSandbox.claim_dirs(playground, sandbox_tmp, proxy_dir, pg_data_dir),
            contextlib.ExitStack() as stop,
        ):
            sandbox_data = self.sandbox.prepare_sandbox_config(
                sandbox_dirs=sandbox_dirs,
                extra_bind_dirs=extra_bind_dirs,
                extra_ro_bind_dirs=extra_ro_bind_dirs,
                database=database,
                version=version,
            )
            final_binds = sandbox_data["binds"]
            active_venv_path = sandbox_data["active_venv_path"]

            command_servers = tuple(mcp_servers or ())
            project_folder = Path(sandbox_dirs[0]) if sandbox_dirs else Path.cwd()
            mcp_servers = {**load_folder_servers(project_folder), **(mcp_servers or {})} or None

            mcp_setup = McpSetup()
            if mcp_servers:
                # A plain RO bind, same shape as every other directory in final_binds: no
                # backend-specific remapping to reason about, unlike playground (overlaid
                # onto $HOME on Linux only) or sandbox_tmp (remapped to /tmp on Linux only).
                # Each handler writes there the file its CLI reads.
                mcp_dir = (playground / "mcp").resolve()
                mcp_dir.mkdir(parents=True, exist_ok=True)
                mcp_setup = self.handler.prepare_mcp(mcp_dir, mcp_servers)
                final_binds.append((mcp_dir, mcp_dir, True, False))
                final_binds.extend(mcp_setup.binds)

            if not cwd:
                # Prioritize the first directory in sandbox_dirs (the main project path)
                if sandbox_dirs:
                    main_path = Path(sandbox_dirs[0]).resolve()
                    primary_bind = next((b for b in final_binds if b[0] == main_path), None)
                    cwd = str(primary_bind[1]) if primary_bind else str(main_path)
                else:
                    # Fallback to the first primary bind or home
                    primary_bind = next((b for b in final_binds if b[3]), None)
                    cwd = str(primary_bind[1]) if primary_bind else str(host_home)

            # Candidate paths for trustedDirectories and --add-dir inclusion
            all_candidate_paths = [str(dst) for src, dst, _, primary in final_binds if src != host_home and primary]

            resume = self._resolve_resume(resume, cwd)
            net = self._start_net_session(cwd)
            if net:
                # Whatever happens before the agent ends (an error, Ctrl+C at a prompt): the proxy,
                # its sockets and its folders must not outlive the run.
                stop.callback(self._end_net_session, net)
            relay = self._start_clipboard_relay(stop)
            if relay:
                final_binds.append((relay.folder, relay.folder, True, False))

            prompt, system_prompt_args = self._hand_environment_note(
                prompt, net, playground, final_binds, database, cwd, host_home
            )

            agent_cmd, agent_mounts = self._get_agent_setup(
                prompt, resume, all_candidate_paths, host_home, cwd, command_servers
            )

            if not agent_cmd:
                return False

            agent_cmd.extend(mcp_setup.args)
            agent_cmd.extend(system_prompt_args)
            agent_program = agent_cmd[0]

            sandbox_path = self._build_sandbox_path(active_venv_path, host_home)
            env = {**self._build_env(host_home, sandbox_path, database), **self.handler.agent_env, **mcp_setup.env}
            if net:
                # The token stays with the proxy, on the host: the sandbox gets a placeholder,
                # unless the handler signs in with its own GitHub account (Copilot).
                env.update(net.env(export_github_token=self.handler.exports_github_token))
                agent_cmd = net.wrap(agent_cmd)
                secrets = []
            elif self.untrusted_prompt:
                # Without the proxy, reads cannot be told from writes: the token is kept back.
                logger.info(
                    "The GitHub token is not handed to the agent: this run starts from pasted content, "
                    "written by others, which could steer it into pushing or commenting on GitHub."
                )
                secrets = []
            else:
                secrets = self._setup_github_token(cwd) if self.handler.exports_github_token else []

            # Set up ephemeral PG (or pass-through to host PG) before the agent runs
            pg_sandbox = PostgresSandbox(headless=self.headless)
            pg_process = pg_sandbox.setup(
                database=database,
                proxy_dir=proxy_dir,
                pg_data_dir=pg_data_dir,
                ephemeral=ephemeral_pg,
            )

            spec = ExecutionSpec(
                agent_cmd=agent_cmd,
                final_binds=final_binds,
                agent_dirs=agent_mounts["rw"],
                agent_ro_dirs=agent_mounts["ro"],
                agent_overlay_dirs=agent_mounts["overlay"],
                overlay_binds=sandbox_data["overlay_binds"],
                env=env,
                secrets=secrets,
                cwd=cwd,
                playground=playground,
                sandbox_tmp=sandbox_tmp,
                proxy_dir=proxy_dir,
                pg_data_dir=pg_data_dir,
                database=database,
                db_user=db_user,
                pg_process=pg_process,
                active_venv_path=active_venv_path,
                odoo_filestore=odoo_filestore_path(host_home, database),
                primary_dirs=[Path(d) for d in sandbox_dirs],
                mcp_servers=mcp_servers,
                net=net,
                agent_program=agent_program,
            )

            return self.sandbox.execute(spec)

    def _start_clipboard_relay(self, stop: contextlib.ExitStack) -> ClipboardRelay | None:
        """Relay the images pasted from a terminal, asked about on the host (see `common.clipboard_relay`).

        Only on Linux, with a display the sandbox does not reach, and someone to ask: Odesk relays
        its own pastes (``--clipboard``), and with `ai.display` on the agent reads the clipboard itself.
        """
        if self.clipboard is not None or self.headless or not sys.platform.startswith("linux"):
            return None
        if self.config.ai.display == "on" or not host_clipboard_readable():
            return None
        ask = detect_asker()
        if ask is None:
            logger.info("Pasted images will not reach the agent: install zenity to be asked about them.")
            return None
        folder = Path(tempfile.mkdtemp(prefix="odev-ai-clip-"))
        stop.callback(shutil.rmtree, folder, ignore_errors=True)
        stop.enter_context(PostgresSandbox.claim_dirs(folder))
        relay = ClipboardRelay(folder.resolve(), f"The {self.cli} agent", ask)
        relay.start()
        stop.callback(relay.stop)
        # The stand-ins come first on the sandbox's PATH (see `_build_sandbox_path`), for this run only.
        self.clipboard = relay.folder
        stop.callback(setattr, self, "clipboard", None)
        return relay

    def _start_net_session(self, cwd: str) -> NetSession | None:
        """Start the proxy the sandbox reaches the internet through, when `ai.net_filter` is on or audit."""
        # `--net-filter` for this run, else the setting.
        chosen = getattr(self, "net_filter", None)
        mode = chosen or self.config.ai.net_filter
        if mode not in ("on", "audit"):
            logger.warning(
                "The network filter is off: the agent reaches any site, and the services of your machine and of "
                "your network (databases, routers, printers). Turn it back on with `odev config ai.net_filter on`."
            )
            return None
        if not sys.platform.startswith(("linux", "darwin")):
            # On by default: only a filter the user asked for is worth a warning where it cannot run.
            if chosen or self.config.ai.get("net_filter", None):
                logger.warning("ai.net_filter is only supported on Linux and macOS: the sandbox keeps the network.")
            return None
        repo_path = getattr(getattr(self.config, "odev", None), "repo_path", None)
        cwd_org = detect_github_org(cwd, repo_path=repo_path)
        token = self._get_github_token(org=cwd_org) if shutil.which("gh") else None
        org_tokens = self._stored_github_tokens() if shutil.which("gh") else {}
        token_for_org = self._make_github_token_resolver(cwd_org, token, org_tokens) if shutil.which("gh") else None
        profile = self.profile
        audit = mode == "audit"
        session = NetSession(
            profile=profile or "",
            allow=self.config.ai.net_patterns("allow", profile),
            deny=self.config.ai.net_patterns("deny", profile),
            github_token=token,
            github_token_for_org=token_for_org,
            github_home_org=cwd_org,
            github_read_only=self.untrusted_prompt,
            cwd=cwd,
            on_always=lambda host: valid_grant(host) and self.config.ai.add_net_allow(host, profile),
            on_remove_always=lambda host: self.config.ai.remove_net_allow(host, profile),
            audit=audit,
            interactive=not self.headless,
            # macOS has no network namespace: the sandbox reaches the proxy on the host's loopback.
            loopback=sys.platform == "darwin",
        )
        scope_label = f"org {cwd_org}" if cwd_org else (f"profile {profile}" if profile else "")
        kept = self._kept_github_tokens_label(token, org_tokens)
        if audit:
            logger.info(
                f"Network audit{f' ({scope_label})' if scope_label else ''}: "
                f"{kept}all hosts pass and extra ones are logged."
            )
        else:
            logger.info(
                f"Network filtered{f' ({scope_label})' if scope_label else ''}: "
                f"{kept}other hosts are asked about via Odesk, desktop notification, tmux, or `odev ai-net`."
            )
        return session

    def _stored_github_token(self, scope: str) -> str | None:
        """Read a stored GitHub token for ``scope`` without prompting."""
        try:
            token = self.store.secrets.get(GITHUB_DOMAIN, scope=scope, fields=["password"], ask_missing=False).password
            if token and not self._github_token_malformed(token):
                return token
        except Exception as e:  # noqa: BLE001 - secret store may raise anything
            logger.debug(f"Could not retrieve GitHub secret for {scope}: {e}")
        return None

    def _stored_github_tokens(self) -> dict[str, str]:
        """Read every stored ``api:<org>`` token (orgs and profiles), keyed by lowercase name.

        Read here, in the main thread, once per session: the proxy picks a token from its own
        threads, where odev's store cannot be queried (a query installs signal handlers, which
        Python allows in the main thread only). A token saved during a session is used by the next.
        """
        try:
            rows = self.store.secrets.database.query(
                f"SELECT DISTINCT scope FROM {self.store.secrets.name} "
                f"WHERE name = '{GITHUB_DOMAIN}' AND scope LIKE 'api:%'"
            )
        except Exception as e:  # noqa: BLE001 - the store may raise anything, the tokens are optional
            logger.debug(f"Could not list the stored GitHub tokens: {e}")
            return {}

        tokens: dict[str, str] = {}
        unreadable: list[str] = []
        for (scope,) in rows if isinstance(rows, list) else []:
            name = scope.removeprefix("api:").lower()
            if token := self._stored_github_token(scope):
                tokens[name] = token
            else:
                unreadable.append(name)
        if unreadable:
            logger.warning(
                f"The GitHub token of {', '.join(sorted(unreadable))} could not be read: the agent works without it. "
                "Save it again with `odev ai-token set <org>` or in Odesk."
            )
        return tokens

    @staticmethod
    def _kept_github_tokens_label(token: str | None, org_tokens: dict[str, str]) -> str:
        """Say which GitHub tokens the proxy keeps on the host, for the line opening the session."""
        if org_tokens:
            return f"GitHub tokens of {', '.join(sorted(org_tokens))} kept on the host, "
        return "GitHub token kept on the host, " if token else ""

    def _make_github_token_resolver(self, cwd_org: str | None, fallback: str | None, org_tokens: dict[str, str]):
        """Return a resolver picking ``api:<org>`` -> ``api:<cwd_org>`` -> ``api:<profile>`` -> ``api``.

        It never reads the store: the proxy calls it from its own threads (see `_stored_github_tokens`).
        """
        default = self._stored_github_token("api") or fallback

        def resolve(org: str | None) -> str | None:
            for name in (org, cwd_org, self.profile):
                if name and (token := org_tokens.get(name.lower())):
                    return token
            return default

        return resolve

    @staticmethod
    def _end_net_session(net: NetSession) -> None:
        """Stop the proxy and say which hosts the agent could not reach (or audited)."""
        blocked = dict(net.blocked)
        audited = dict(net.audited)
        net.stop()
        if blocked:
            logger.info(
                "Hosts refused to the agent during the session: "
                + ", ".join(f"{host} ({n})" for host, n in sorted(blocked.items()))
                + ". To allow one for good: `odev config ai.net_allow <hosts,...>`."
            )
        if audited:
            logger.info(
                "Extra hosts contacted during audit: "
                + ", ".join(f"{host} ({n})" for host, n in sorted(audited.items()))
                + ". To allow them: `odev config ai.net_allow <hosts,...>`."
            )

    def _environment_note(
        self,
        database: str | None,
        cwd: str,
        final_binds: list[tuple[Path, Path, bool, bool]],
        host_home: Path,
    ) -> str:
        """Return what the agent has to know about the sandbox it was started in.

        Above all, where what it makes is kept. An agent cannot see that its home is a
        temporary folder: told nothing, it saves a module in ``~/odoo/custom-addons``
        because the path looks right, and the module is gone with the session.
        """
        kept = [dst for _, dst, ro, primary in final_binds if primary and not ro]
        cwd_kept = any(Path(cwd) == dst for dst in kept)
        others = [str(dst) for dst in kept if Path(cwd) != dst]

        lines = ["You are running in an odev sandbox, an isolated copy of the user's environment."]

        if cwd_kept:
            lines.append(
                f"Your working directory, {cwd}, is a folder of the user's machine: "
                "what you write there is kept after this session."
            )
        if others:
            lines.append(f"These folders of the user's machine are kept as well: {', '.join(others)}.")
        if self.sandbox.home_is_temporary:
            lines.append(
                f"Your home directory ({host_home}) and /tmp are temporary: they are deleted when this "
                "session ends. Never save there anything the user is meant to keep (a module, an "
                "archive, an export, a report), even under a path that looks permanent such as "
                "~/odoo/custom-addons."
            )
            lines.append(
                "odev's shared worktrees and virtualenvs, the Odoo sources and ~/.cache keep your changes "
                "for this session only (or are read-only): never leave work there. Your agent settings "
                "are a copy, dropped at the end as well."
            )
        if cwd_kept or others:
            lines.append(
                "Save what you make for the user in your working directory or one of the folders above, "
                "and give them its full path."
            )

        if database:
            lines.append(
                f"You have been granted access to a private, isolated PostgreSQL database named '{database}'. "
                f"If the host database '{database}' exists, it has been cloned into this ephemeral cluster. "
                "Otherwise it is an empty database. You can safely modify it as it does not affect the live "
                "host data. Use 'psql' to work directly with it."
            )
        else:
            lines.append(
                "You have been granted access to a private, isolated filesystem sandbox and an empty, "
                "ephemeral PostgreSQL cluster. Use 'psql' to work directly with it."
            )

        lines.append(GIT_NOTE)
        lines.append(self._worktree_note(self.sandbox.home_is_temporary))
        lines.append(self._tools_note())

        return "\n".join(lines)

    @staticmethod
    def _worktree_note(home_is_temporary: bool) -> str:
        """Tell the agent where to put git worktrees, and not to prune those it cannot see."""
        lost = ": they are deleted when this session ends, uncommitted work with them" if home_is_temporary else ""
        return (
            f"Create git worktrees under `<repo>/.claude/worktrees/`, never in /tmp or your home{lost}. "
            "Never run `git worktree prune` or `git worktree remove`: the sandbox does not see every "
            "worktree of the machine."
        )

    def _sandbox_rules(self) -> str:
        """Return the rules of the sandbox, the same for every session: the ``SANDBOX.md`` mounted for one.

        What changes between sessions is left to what the agent sees for itself: its working
        directory and added folders, and the variables of its environment.
        """
        lines = [
            "# odev sandbox",
            "",
            "You are running in an odev sandbox, an isolated copy of the user's environment.",
            "Your working directory and the folders added to your workspace are folders of the user's machine: "
            "what you write there is kept after this session.",
        ]
        if self.sandbox.home_is_temporary:
            lines.append(
                "Your home directory (~) and /tmp are temporary: they are deleted when this session ends. Never "
                "save there anything the user is meant to keep (a module, an archive, an export, a report), even "
                "under a path that looks permanent such as ~/odoo/custom-addons."
            )
        lines += [
            "Save what you make for the user in your working directory or a folder added to your workspace, and "
            "give them its full path.",
            "PostgreSQL is private to this session: `psql` reaches an ephemeral cluster. When PGDATABASE is set, "
            "it names a copy of the user's database of that name (an empty one if there was none): you can safely "
            "modify it, the user's data is not affected.",
            GIT_NOTE,
            self._worktree_note(self.sandbox.home_is_temporary),
            "When HTTPS_PROXY is set, only the hosts the user allowed are reachable, through that proxy; a refused "
            "host answers 403 with the reason, ask the user to allow it rather than working around it. A port you "
            "listen on (an Odoo server, say) is then published on the user's 127.0.0.1, on the same port when it "
            "is free: the mapping is in the file named by ODEV_AI_NET_PORTS.",
            self._tools_note(),
        ]
        return "\n".join(lines) + "\n"

    def _hand_environment_note(  # noqa: PLR0913 - what the note is built from
        self,
        prompt: str | None,
        net: NetSession | None,
        playground: Path,
        final_binds: list[tuple[Path, Path, bool, bool]],
        database: str | None,
        cwd: str,
        host_home: Path,
    ) -> tuple[str | None, list[str]]:
        """Tell the agent about its sandbox: return ``(prompt, system prompt arguments)``.

        In the ``SANDBOX.md`` its global instructions import, the same for every agent, or else
        in the system prompt of an agent that has a flag for it: either way the note also
        reaches a session started without a prompt, and every resumed one, without showing
        in the conversation. Otherwise only ever prefixed to a prompt there already is: handed
        to an agent started with nothing to do, the note becomes the first thing it is asked,
        and a run meant to open a conversation opens with the agent answering its own sandbox
        description instead of waiting.
        """
        # The rules say the working directory is kept: not so for a session started in the home.
        cwd_kept = any(Path(cwd) == dst for _, dst, ro, primary in final_binds if primary and not ro)
        if cwd_kept and self._mount_sandbox_rules(playground, final_binds, host_home):
            return prompt, []

        note = self._environment_note(database, cwd, final_binds, host_home)
        if net:
            note = f"{note} {net.note()}"
        if self.handler.system_prompt_flag:
            return prompt, [self.handler.system_prompt_flag, note]
        return (f"(Environment: {note})\n\n{prompt}" if prompt else prompt), []

    def _mount_sandbox_rules(
        self, playground: Path, final_binds: list[tuple[Path, Path, bool, bool]], host_home: Path
    ) -> bool:
        """Mount the rules of the sandbox over the empty ``~/.agents/SANDBOX.md``, if the agent imports it.

        bwrap can mount over a file, the macOS sandbox cannot.
        """
        if not sys.platform.startswith("linux") or not sandbox_md_ready(host_home, self.handler.instructions_file):
            return False
        rules = playground / "rules" / "SANDBOX.md"
        try:
            rules.parent.mkdir(parents=True, exist_ok=True)
            rules.write_text(self._sandbox_rules())
        except OSError as e:
            logger.warning(f"Could not write the rules of the sandbox, they go in the prompt: {e}")
            return False
        final_binds.append((rules.resolve(), host_home / SANDBOX_PATH, True, False))
        return True

    @staticmethod
    def _tools_note() -> str:
        """Return the tools the sandbox hands the agent that are not obvious from the box.

        Said once, in the note every prompt opens with, rather than left for each command
        that assembles a prompt to repeat: the tools live here, where every AI command can
        reach them, so the explanation does too.
        """
        return (
            "An Excalidraw board linked from the task is a live document, not a picture, and the prompt "
            "cannot carry it. Export the one you need to a readable SVG - every label of the board stays "
            "text you can read straight out of the markup - with `odev excalidraw-export <url> --path <dir>`, "
            "then read the file it writes. A board the command reports as private cannot be exported from "
            "here; carry on without it."
        )

    def _resolve_resume(self, resume: str | None, cwd: str | None) -> str | None:
        """Turn a request to resume "latest" into the id of an actual session.

        Done here rather than in the argument, and once the working directory of the run
        is known: sessions are per-directory, and the one meant by "latest" is the last
        one held where this run works - which is what makes ``odev scaffold`` in a
        folder and ``odev ai --resume`` in that same folder the same conversation.
        """
        if resume != "latest":
            return resume

        if self.handler.resolves_latest_natively:
            return resume

        latest_id = self.get_latest_session_id(cwd)

        if not latest_id:
            logger.warning(f"No previous {self.cli} session was found to resume; starting a new one.")
            return None

        return latest_id

    def get_latest_session_id(self, cwd: str | None = None) -> str | None:
        """Return the id of the most recent session of this agent CLI, if it keeps one.

        Where that is depends on the agent, so the answer is the handler's: see
        :meth:`BaseAgentHandler.get_latest_session_id`.
        """
        try:
            return self.handler.get_latest_session_id(cwd)
        except (OSError, ValueError, AttributeError) as e:
            logger.debug(f"Could not read the latest session id for {self.cli!r}: {e}")
            return None

    def _setup_github_token(self, cwd: str | None = None) -> list[tuple[str, str]]:
        """Return the GitHub token to hand the agent, for `gh` to open pull requests.

        A token lets the agent act on GitHub with the user's rights, so it is never asked
        for out of the blue: only when `gh` is there to use it, after saying what it is
        for, and with "no" as the default answer - remembered, so it is asked once.
        """
        if not shutil.which("gh"):
            if self.config.ai.gh_tip_shown != "true":
                logger.info(
                    "Did you know? With the GitHub CLI (`gh`) installed, the AI agent can open pull requests "
                    "for you. See https://cli.github.com to install it."
                )
                self.config.ai.gh_tip_shown = "true"
            return []

        repo_path = getattr(getattr(self.config, "odev", None), "repo_path", None)
        cwd_org = detect_github_org(cwd, repo_path=repo_path) if cwd else None
        token = self._get_github_token(org=cwd_org)
        return [("GITHUB_TOKEN", token), ("GH_TOKEN", token)] if token else []

    @property
    def _github_scope(self) -> str:
        """Where the GitHub token is stored: one per profile, ``api`` without one."""
        return f"api:{self.profile}" if self.profile else "api"

    @staticmethod
    def _github_token_malformed(token: str) -> bool:
        """Whether the token cannot be a GitHub token at all.

        An HTTP header only carries visible ASCII: a token with a space, a line break or a
        terminal escape code (a pasted log line, say) never reaches GitHub, so it never gets
        the 401 that would have it forgotten, and `gh` fails on every call in the sandbox.
        """
        return not re.fullmatch(r"[\x21-\x7e]+", token)

    @classmethod
    def _github_token_rejected(cls, token: str) -> bool:
        """Whether GitHub refuses the token (malformed, expired or revoked).

        Only a malformed token or a 401 counts: offline, or with GitHub down, the token is kept.
        """
        if cls._github_token_malformed(token):
            return True
        try:
            result = subprocess.run(
                ["gh", "api", "user", "--silent"],  # noqa: S607 - only called once gh was found on PATH
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
                env={**os.environ, "GH_TOKEN": token},
            )
        except (OSError, subprocess.SubprocessError):
            return False
        return result.returncode != 0 and "HTTP 401" in result.stderr

    def _gh_login_token(self) -> str | None:
        """The token of the user's own `gh` login, when there is one and the user agreed to lend it."""
        choice = self.config.ai.use_gh_login
        if choice == "no" or (choice == "ask" and (self.headless or self.console.bypass_prompt)):
            return None
        try:
            result = subprocess.run(
                ["gh", "auth", "token"],  # noqa: S607 - only called once gh was found on PATH
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        token = result.stdout.strip()
        if result.returncode != 0 or not token or self._github_token_malformed(token):
            return None
        if choice == "ask":
            logger.info(
                """You are logged in to GitHub with `gh`. The agent can use that login to open pull
                requests, but it reaches every repository your account can, not only this one's.
                A token made for the agent is safer: answer no and odev offers to store one."""
            )
            choice = "yes" if self.console.confirm("Let the AI agent use your GitHub login?", default=False) else "no"
            self.config.ai.use_gh_login = choice
            logger.info("Kept for the next sessions; change it with `odev config ai.use_gh_login ask`.")
        return token if choice == "yes" else None

    def _get_github_token(self, org: str | None = None) -> str | None:
        """Find a GitHub token already set up (by org, profile or default), or offer to configure one."""
        scope = f"api:{org}" if org else self._github_scope
        for candidate in dict.fromkeys([scope, self._github_scope, "api"]):
            try:
                if token := self.store.secrets.get(
                    GITHUB_DOMAIN, scope=candidate, fields=["password"], ask_missing=False
                ).password:
                    if not self._github_token_rejected(token):
                        return token
                    logger.warning("The stored GitHub token is malformed, expired or revoked, it is forgotten.")
                    self.store.secrets.invalidate(GITHUB_DOMAIN, scope=candidate)
            except Exception as e:  # noqa: BLE001 - the secret store may raise anything, the token is optional
                logger.debug(f"Could not retrieve GitHub secret: {e}")

        # Already logged in with `gh auth login`: that login usually reaches every repository of
        # the account, so it is lent only once the user said yes. A profile may be another
        # account: it has its own token, asked for below.
        if not self.profile and (token := self._gh_login_token()):
            return token

        if self.headless or self.console.bypass_prompt or self.config.ai.offer_github_access == "never":
            return None

        logger.info(
            """The AI agent can open pull requests on GitHub for you, using a GitHub token.
            With that token, the agent can do on GitHub anything your account can do on the repositories you allow.
            If you are not sure, answer no: the agent works without it."""
        )
        target = (
            f" for the organisation {org!r}" if org else (f" for the profile {self.profile!r}" if self.profile else "")
        )
        question = f"Give the AI agent a GitHub token{target}?"
        if not self.console.confirm(question, default=False):
            self.config.ai.offer_github_access = "never"
            logger.info("You will not be asked again. To be asked again: `odev config ai.offer_github_access ask`.")
            return None

        logger.info(
            """Create a fine-grained personal access token (github_pat_...) on
            https://github.com/settings/personal-access-tokens/new with:
            - Expiration: a short one (e.g. 30 days), odev asks for a new token once it has expired;
            - Resource owner: the organization of the repositories (it may need the organization's approval);
            - Repository access: only the repositories the agent should work on;
            - Permissions, nothing else: Contents (read-only), Pull requests (read and write),
              Actions (read-only) and Commit statuses (read-only).
            Avoid classic tokens (ghp_...): they give access to every repository of your account.
            The token is stored encrypted by odev."""
        )
        try:
            token = self.store.secrets.get(
                GITHUB_DOMAIN,
                scope=scope,
                fields=["password"],
                prompt_format="GitHub token:",
                ask_missing=True,
            ).password
        except Exception as e:  # noqa: BLE001 - the secret store may raise anything, the token is optional
            logger.debug(f"Could not store the GitHub secret: {e}")
            return None
        if token and self._github_token_malformed(token):
            # Not kept: a malformed token would break `gh` in the sandbox until it is removed by hand.
            logger.warning("This is not a GitHub token (spaces, line breaks...), it is not kept.")
            with contextlib.suppress(Exception):
                self.store.secrets.invalidate(GITHUB_DOMAIN, scope=scope)
            token = None
        return token
