from datetime import datetime, timedelta
from pathlib import Path

from odev.common.config import Section


DATETIME_FORMAT = "%Y-%m-%d %H:%M:%S"
"""How a refresh date is written to the config file, matching odev's own sections."""

DEFAULT_NET_ALLOW = tuple(
    line.strip()
    for line in (Path(__file__).with_name("net_allow_defaults.txt")).read_text().splitlines()
    if line.strip() and not line.startswith("#")
)
"""Hosts every profile reaches without asking, unless ``ai.net_allow`` says otherwise."""

RETIRED_NET_ALLOW = {
    "*.googleapis.com": tuple(h for h in DEFAULT_NET_ALLOW if h.endswith(".googleapis.com")),
    "*.googleusercontent.com": (),
    "*.github.com": tuple(h for h in DEFAULT_NET_ALLOW if h.endswith(".github.com")),
    "*.githubusercontent.com": tuple(h for h in DEFAULT_NET_ALLOW if h.endswith(".githubusercontent.com")),
}
"""Former defaults, written to every config on its first run, and what replaces them: all of
Google's APIs let an agent send files out (Cloud Storage, Drive), only Gemini's are needed; all
of GitHub's hosts too (gists), only those git, gh and the agents read from are."""


class AiSection(Section):
    _name = "ai"

    @property
    def cli(self) -> str:
        """The default AI CLI agent to use."""
        return self.get("cli", "")

    @cli.setter
    def cli(self, value: str):
        self.set("cli", value)

    @property
    def claude_settings(self) -> str:
        """A Claude Code settings file passed to every Claude session (``claude --settings``), or ''.

        Typically the ``env`` of another inference server (``ANTHROPIC_BASE_URL``,
        ``ANTHROPIC_AUTH_TOKEN``, ``ANTHROPIC_MODEL``...). ``--settings`` on the command line wins.
        """
        return self.get("claude_settings", "")

    @claude_settings.setter
    def claude_settings(self, value: str):
        self.set("claude_settings", value)

    @property
    def favorite_cli(self) -> str:
        """The default AI CLI agent to use."""
        return self.get("favorite_cli", self.cli or "claude")

    @favorite_cli.setter
    def favorite_cli(self, value: str):
        self.set("favorite_cli", value)

    @property
    def offer_github_access(self) -> str:
        """Whether to offer giving the AI agent a GitHub token, for `gh` to open pull requests.

        'ask' offers it the next time an agent starts, 'never' stops offering it. Set
        back to 'ask' to be offered again. Only offered when `gh` is installed.
        """
        return self.get("offer_github_access", "ask")

    @offer_github_access.setter
    def offer_github_access(self, value: str):
        if value not in ("ask", "never"):
            raise ValueError(f"'ai.offer_github_access' must be 'ask' or 'never', got {value!r}")

        self.set("offer_github_access", value)

    @property
    def use_gh_login(self) -> str:
        """Whether the agent may use your own `gh` login when no GitHub token is stored for it.

        That login usually reaches every repository of your account, unlike a token made for
        the agent. 'ask' asks the next time an agent starts, 'yes' and 'no' keep the answer.
        """
        return self.get("use_gh_login", "ask")

    @use_gh_login.setter
    def use_gh_login(self, value: str):
        if value not in ("ask", "yes", "no"):
            raise ValueError(f"'ai.use_gh_login' must be 'ask', 'yes' or 'no', got {value!r}")

        self.set("use_gh_login", value)

    @property
    def offer_copilot_saved_login(self) -> str:
        """Whether to offer keeping the Copilot login in `~/.copilot`, where the sandbox finds it.

        'ask' offers it the next time Copilot starts without that choice made, 'never' stops
        offering it. Set back to 'ask' to be offered again.
        """
        return self.get("offer_copilot_saved_login", "ask")

    @offer_copilot_saved_login.setter
    def offer_copilot_saved_login(self, value: str):
        if value not in ("ask", "never"):
            raise ValueError(f"'ai.offer_copilot_saved_login' must be 'ask' or 'never', got {value!r}")

        self.set("offer_copilot_saved_login", value)

    @property
    def auto_update(self) -> str:
        """Whether to update the agent CLI on the host before a sandboxed run ('true'/'false').

        The agent runs in a network-isolated sandbox that is read-only to its own install,
        so it can never update itself from inside it: its "a new version is available"
        notice either never fires or fires and fails. So odev checks on the host, where the
        install and the network are, before entering the sandbox. Throttled by
        `ai.update_interval`. Set to 'false' to never check.
        """
        return self.get("auto_update", "true")

    @auto_update.setter
    def auto_update(self, value):
        self.set("auto_update", str(value).lower())

    @property
    def update_interval(self) -> int:
        """Days between host-side agent CLI update checks. Defaults to 1, as odev's own updates.

        Set it to 0 to check on every run, which adds a network round-trip to each launch.
        """
        return int(self.get("update_interval", "1"))

    @update_interval.setter
    def update_interval(self, value):
        if not str(value).isdigit() or int(value) < 0:
            raise ValueError(f"'ai.update_interval' must be a positive integer, got {value!r}")

        self.set("update_interval", str(value))

    def get_update_date(self, cli: str) -> datetime:
        """Return when this CLI was last checked for an update, or the epoch if never.

        Per CLI: each is installed and updated on its own, so a check of one says nothing
        about the others. Missing, it reads as the epoch - never checked, hence due now.
        """
        value = self.get(f"update_date_{cli}")

        if not value:
            return datetime.fromtimestamp(0)

        return datetime.strptime(value, DATETIME_FORMAT)

    def set_update_date(self, cli: str, value: "str | datetime"):
        """Record when this CLI was last checked for an update."""
        self.set(f"update_date_{cli}", value.strftime(DATETIME_FORMAT) if isinstance(value, datetime) else value)

    def is_update_needed(self, cli: str) -> bool:
        """Return whether this CLI is due for a host-side update check.

        A method and not a property, like :meth:`SkillsSection.is_refresh_needed`: it is
        parameterised by the CLI, and a section's plain properties are written back through
        their setters when odev materialises defaults.
        """
        if self.auto_update != "true":
            return False

        return datetime.now() >= self.get_update_date(cli) + timedelta(days=self.update_interval)

    @property
    def net_filter(self) -> str:
        """Whether the sandbox reaches the internet only through odev's proxy ('on', 'audit' or 'off').

        On, the agent only reaches the hosts of `ai.net_allow` (and of
        `ai.net_allow_<profile>`); any other host is asked about (via Odesk, a tmux popup,
        a desktop notification or `odev ai-net`), and refused when nobody answers.
        In audit mode, every host passes and extra hosts are reported at the end of the session.
        The GitHub token of the profile stays on the host. On unless set otherwise. Linux only.
        """
        return self.get("net_filter", "on")

    @net_filter.setter
    def net_filter(self, value: str):
        if value not in ("on", "audit", "off"):
            raise ValueError(f"'ai.net_filter' must be 'on', 'audit' or 'off', got {value!r}")

        self.set("net_filter", value)

    @property
    def display(self) -> str:
        """Whether the Linux sandbox reaches the user's display, Wayland or X11 ('on' or 'off').

        Off unless set: a program reaching the display reads and writes the clipboard, sees the
        screen and types into the user's windows. Browsers run headless without it.
        """
        return self.get("display", "off")

    @display.setter
    def display(self, value: str):
        if value not in ("on", "off"):
            raise ValueError(f"'ai.display' must be 'on' or 'off', got {value!r}")
        self.set("display", value)

    @property
    def net_allow(self) -> str:
        """Hosts every profile reaches without asking, comma-separated (`*.odoo.com` allowed)."""
        value = self.get("net_allow", ",".join(DEFAULT_NET_ALLOW))
        items = [p.strip() for p in value.split(",") if p.strip()]
        if not any(p in RETIRED_NET_ALLOW for p in items):
            return value
        kept = [p for p in items if p not in RETIRED_NET_ALLOW]
        kept += [h for p in items for h in RETIRED_NET_ALLOW.get(p, ()) if h not in kept]
        value = ",".join(dict.fromkeys(kept))
        self.set("net_allow", value)
        return value

    @net_allow.setter
    def net_allow(self, value: str):
        self.set("net_allow", value)

    def net_patterns(self, kind: str, profile: str | None) -> list[str]:
        """Return the ``allow`` or ``deny`` host patterns of a profile, the shared ones first.

        A method and not a property: ``Config.fill_defaults`` writes every property back.
        """
        shared = self.net_allow if kind == "allow" else self.get("net_deny", "")
        own = self.get(f"net_{kind}_{profile}", "") if profile else ""
        return [p.strip() for p in f"{shared},{own}".split(",") if p.strip()]

    def add_net_allow(self, host: str, profile: str | None) -> None:
        """Allow a host for good, for the profile when there is one.

        One entry: a ``,`` would add several, and whatever follows it would be read as a pattern.
        """
        if not host or any(c in host for c in ",*?[] \t\r\n") or not host.isprintable():
            raise ValueError(f"{host!r} cannot be allowed: one host name or address only")
        key = f"net_allow_{profile}" if profile else "net_allow"
        current = self.get(key, "") if profile else self.net_allow
        if host not in current.split(","):
            self.set(key, f"{current},{host}".strip(","))

    def remove_net_allow(self, host: str, profile: str | None) -> None:
        """Remove a host from the list ``add_net_allow`` puts it in: the profile's own, if there is one.

        The shared list is left alone for a profile: the other profiles rely on it.
        """
        host = host.strip().lower()
        key = f"net_allow_{profile}" if profile else "net_allow"
        raw = self.get(key, "") if profile else self.net_allow
        items = [p.strip() for p in raw.split(",") if p.strip()]
        kept = [p for p in items if p.lower() != host]
        if len(kept) != len(items):
            self.set(key, ",".join(kept))

    @property
    def gh_tip_shown(self) -> str:
        """Whether the tip about installing `gh` was shown already ('true' or 'false')."""
        return self.get("gh_tip_shown", "false")

    @gh_tip_shown.setter
    def gh_tip_shown(self, value: str):
        self.set("gh_tip_shown", str(value).lower())

    @property
    def scan_mode(self) -> str:
        """How secret scanning handles git repositories: 'default', 'uncommitted', or 'off'.

        - ``default``: full scan everywhere, except Odoo worktrees and core Odoo repositories
          (where only modified, untracked and ignored files are checked).
        - ``uncommitted``: in every git repository, check only modified, untracked and ignored
          files; non-git folders are still scanned in full.
        - ``off``: skip the pre-launch secret scan (interactive runs only; headless still scans).
        """
        return self.get("scan_mode", "default")

    @scan_mode.setter
    def scan_mode(self, value: str):
        if value not in ("default", "uncommitted", "off"):
            raise ValueError(f"'ai.scan_mode' must be 'default', 'uncommitted' or 'off', got {value!r}")
        self.set("scan_mode", value)


class SkillsSection(Section):
    _name = "skills"

    @property
    def disabled(self) -> list[str]:
        """List of disabled skills."""
        return [s for s in self.get("disabled", "").split(",") if s]

    @disabled.setter
    def disabled(self, value: list[str]):
        self.set("disabled", ",".join(value))

    @property
    def repositories(self) -> list[str]:
        """GitHub repositories to install skills from, as ``organization/name`` or ``organization/name:branch``.

        Without a branch, the default one of the repository is used. They are cloned and refreshed next
        to the built-in PS skills repository, which is always installed: list it only to pick its branch.
        Unlike that one, from which only the skills a command declares it needs are taken, every
        skill the others ship is installed: you add a repository here precisely to get its skills.
        Comma-separated, entries not shaped like ``organization/name`` are ignored.

            odev config skills.repositories odoo-ps/ps-ai-skills:beta,my-org/more-skills
        """
        return [s.strip() for s in self.get("repositories", "").split(",") if s.strip()]

    @repositories.setter
    def repositories(self, value: list[str]):
        self.set("repositories", ",".join(value))

    def sources(self) -> dict[str, str | None]:
        """Return the branch of each repository of ``repositories``, `None` for its default one.

        A method and not a property, as :meth:`is_refresh_needed`. Odesk looks for its name to know
        that ``repositories`` takes branches.
        """
        sources: dict[str, str | None] = {}

        for entry in self.repositories:
            repo, _, branch = entry.partition(":")
            sources.setdefault(repo.strip(), branch.strip() or None)

        return sources

    def merge_branch_options(self, builtin: str) -> None:
        """Move the former ``branch`` and ``branches`` options into ``repositories``, then drop them.

        :param builtin: The repository ``branch`` was about.
        """
        former = {option: self.get(option) for option in ("branch", "branches")}

        if all(value is None for value in former.values()):
            return

        sources = self.sources()
        pairs = (item.partition(":") for item in (former["branches"] or "").split(","))
        branches = {repo.strip(): branch.strip() for repo, _, branch in pairs}

        for repo in sources:
            if repo != builtin:
                sources[repo] = sources[repo] or branches.get(repo) or None

        if former["branch"]:
            sources[builtin] = sources.get(builtin) or former["branch"]

        self.repositories = [f"{repo}:{branch}" if branch else repo for repo, branch in sources.items()]

        for option, value in former.items():
            if value is not None:
                self.delete(option)

    @property
    def installed_repositories(self) -> list[str]:
        """Extra skill repositories the last run installed skills from.

        You should not have to modify this value as it is updated automatically. It lets a repository
        removed from ``skills.repositories`` have its skills removed from the agents on the next run.
        """
        return [s for s in self.get("installed_repositories", "").split(",") if s]

    @installed_repositories.setter
    def installed_repositories(self, value: list[str]):
        self.set("installed_repositories", ",".join(value))

    @property
    def date(self) -> datetime:
        """Last time the installed skills were refreshed from their repository.

        You should not have to modify this value as it is updated automatically.
        Missing, it reads as the epoch: a store that has never been refreshed is stale,
        which is the case of every store installed before this was tracked.
        """
        value = self.get("date")

        if not value:
            return datetime.fromtimestamp(0)

        return datetime.strptime(value, DATETIME_FORMAT)

    @date.setter
    def date(self, value: str | datetime):
        self.set("date", value.strftime(DATETIME_FORMAT) if isinstance(value, datetime) else value)

    @property
    def interval(self) -> int:
        """Interval between skill refreshes, in days. Defaults to 1, as odev's own updates.

        Set it to 0 to refresh on every run, which costs a clone of the skills repository
        each time a command starts an agent.
        """
        return int(self.get("interval", "1"))

    @interval.setter
    def interval(self, value: str | int):
        if not str(value).isdigit() or int(value) < 0:
            raise ValueError(f"'skills.interval' must be a positive integer, got {value!r}")

        self.set("interval", str(value))

    def is_refresh_needed(self) -> bool:
        """Return whether the installed skills are old enough to be fetched again.

        A method and not a property: ``Config.fill_defaults`` writes every property of a
        section back through its setter to materialise defaults, so a read-only property
        here crashes odev on the first run after this section changed.
        """
        return datetime.now() >= self.date + timedelta(days=self.interval)
