import re
from datetime import datetime, timedelta

from odev.common.config import Section


DATETIME_FORMAT = "%Y-%m-%d %H:%M:%S"
"""How a refresh date is written to the config file, matching odev's own sections."""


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
    def gh_tip_shown(self) -> str:
        """Whether the tip about installing `gh` was shown already ('true' or 'false')."""
        return self.get("gh_tip_shown", "false")

    @gh_tip_shown.setter
    def gh_tip_shown(self, value: str):
        self.set("gh_tip_shown", str(value).lower())

    def get_favorite_model(self, cli: str) -> str | None:
        """Return the favorite model specifically for the given CLI agent."""
        return self.get(f"favorite_model_{cli}")

    def set_favorite_model(self, cli: str, model: str):
        """Set the favorite model specifically for the given CLI agent."""
        self.set(f"favorite_model_{cli}", model)


class AiMacosSection(Section):
    """Settings of the macOS AI sandbox backends, meaningless on Linux (which only has `bwrap`)."""

    _name = "ai_macos"

    DEFAULT_CONTAINER_IMAGE = "odev-ai-sandbox:latest"
    """The image this plugin's `Dockerfile` builds, and the only one it offers to build."""

    @property
    def sandbox_backend(self) -> str:
        """Which AI sandbox backend to use on macOS, chosen once and remembered.

        'ask' prompts for a choice the next time an agent starts, then remembers it as
        'apple-container' (a Linux microVM, the strongest isolation) or 'seatbelt'
        (sandbox-exec, lighter, nothing to build). Set back to 'ask' to be asked again.
        """
        return self.get("sandbox_backend", "ask")

    @sandbox_backend.setter
    def sandbox_backend(self, value: str):
        if value not in ("ask", "apple-container", "seatbelt"):
            raise ValueError(f"'ai_macos.sandbox_backend' must be 'ask', 'apple-container' or 'seatbelt', got {value!r}")

        self.set("sandbox_backend", value)

    @property
    def container_cpus(self) -> str:
        """Number of CPUs of the Apple container microVM."""
        return self.get("container_cpus", "4")

    @container_cpus.setter
    def container_cpus(self, value: str):
        if not str(value).isdecimal() or int(value) < 1:
            raise ValueError(f"'ai_macos.container_cpus' must be a positive integer, got {value!r}")

        self.set("container_cpus", str(value))

    @property
    def container_memory(self) -> str:
        """Memory of the Apple container microVM, with an optional K, M, G, T or P suffix (e.g. 4g)."""
        return self.get("container_memory", "4g")

    @container_memory.setter
    def container_memory(self, value: str):
        if not re.fullmatch(r"[1-9]\d*[KkMmGgTtPp]?", str(value)):
            raise ValueError(f"'ai_macos.container_memory' must be a size such as '4g' or '2048m', got {value!r}")

        self.set("container_memory", str(value))

    @property
    def container_image(self) -> str:
        """Image the Apple container microVM runs the agent in. A custom image must be built manually (see `Dockerfile`)."""
        return self.get("container_image", self.DEFAULT_CONTAINER_IMAGE)

    @container_image.setter
    def container_image(self, value: str):
        if not str(value).strip():
            raise ValueError("'ai_macos.container_image' cannot be empty")

        self.set("container_image", str(value).strip())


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
