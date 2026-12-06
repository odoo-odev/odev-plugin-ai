"""Launch an AI CLI agent sandboxed with bwrap."""

import re

from odev.common import args
from odev.common.commands import DatabaseCommand
from odev.common.logging import logging

from odev.plugins.odev_plugin_ai.common.mixins import AICommandMixin
from odev.plugins.odev_plugin_ai.common.paste import (
    PasteError,
    clipboard_is_odoo_copy,
    read_clipboard_source_url,
    read_pasted_prompt,
    source_note,
)


logger = logging.getLogger(__name__)

SESSION_ID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.IGNORECASE)
"""What a session id looks like, used to tell one from prompt text.

``--resume`` takes its value optionally, so argparse hands it whatever word follows on
the command line - and before a prompt, that word is the prompt's, not a session's.
"""


class AICommand(DatabaseCommand, AICommandMixin):
    """Launch an AI CLI agent sandboxed with bwrap."""

    _name = "ai"
    _database_arg_required = False
    _database_allowed_platforms = ["local"]

    @property
    def _database_exists_required(self) -> bool:
        """Return True if a database has to exist for the command to work."""
        return False

    prompt = args.String(
        description="The prompt to send to the AI agent. If multiple words are provided, they will be joined.",
        nargs="*",
    )

    paste = args.Flag(
        aliases=["--paste"],
        description="Read the prompt from the clipboard (its HTML, with image links, kept) instead of "
        "typing it. Any prompt typed on the command line is kept and the pasted content added after it.",
        default=False,
    )

    prompt_preamble: str = ""
    """Framing prepended to the prompt, ahead of the typed and pasted task.

    Empty on `ai` itself; the `scaffold` and `analysis` aliases set it to tell the agent
    what kind of task this is and which skill to work by, before the task they read from
    the clipboard. It is a class attribute rather than an argument: a subcommand decides
    it, the user does not type it.
    """

    pasted_source_url: str | None = None
    """Url of the page the pasted content was copied on, when the browser said it."""

    def infer_database_instance(self):
        try:
            return super().infer_database_instance()
        except Exception:  # noqa: BLE001 - see below, any failure means "not a database"
            # The first positional arg may be the start of the prompt (not a real database name).
            # Catching broadly here prevents SQL syntax errors when the "name" contains characters
            # like apostrophes (e.g. French text) that break raw-string SQL in database_exists().
            from odev.common.databases import DummyDatabase  # noqa: PLC0415 - only needed on this path

            return DummyDatabase()

    def run(self) -> None:
        # If database was provided but doesn't exist, we assume it's the start of the prompt
        # This allows 'odev ai "some prompt"' to work even though argparse puts "some prompt" in 'database'
        database_name = self.database_name
        prompt_parts = list(self.args.prompt)

        if database_name and not self._database.exists:
            prompt_parts.insert(0, database_name)
            database_name = None

        # Inserted after the database recovery above rather than before it, so the words
        # end up in the order they were typed: --resume comes first on the line.
        if resume := self.args.resume:
            if any(character.isspace() for character in resume):
                # No session id carries a space, so this is the prompt argparse took for
                # the value of the flag. Give it back, and read the flag as it was meant.
                prompt_parts.insert(0, resume)
                self.args.resume = "latest"
            elif resume != "latest" and not SESSION_ID.fullmatch(resume):
                logger.warning(
                    f"{resume!r} does not look like a session id; pass `--resume` on its own for the "
                    "latest session, and put the prompt before it."
                )

        # Appended after the typed prompt, which reads as instructions on top of the
        # pasted content: a developer pastes a task description and types how to treat it.
        if self.args.paste:
            # Wait for the copy before reading: the clipboard is read once, now, so
            # whatever is on it has to be there first. Pressing Enter is the signal that
            # it is - the developer copies the description, comes back and hits Enter.
            # A copy made in Odoo's editor (a task) is the one this is for, already there:
            # it is read at once, which also spares Odesk's users a keypress in a terminal.
            odoo_copy = clipboard_is_odoo_copy()
            if not odoo_copy:
                self.console.input("Copy what you want to send, then press Enter to read it from the clipboard...")
            try:
                pasted = read_pasted_prompt()
            except PasteError as error:
                raise self.error(str(error)) from error
            prompt_parts.append(pasted)
            # The page it was copied on: kept for a command that takes more from it (the
            # Ps-Tools task an analysis is delivered to), and told to the agent below.
            self.pasted_source_url = read_clipboard_source_url()
            if odoo_copy:
                source = f" ({self.pasted_source_url})" if self.pasted_source_url else ""
                logger.info(f"Read the Odoo description you copied{source}.")

        prompt = " ".join(prompt_parts)

        # Last, after the task: its id and link, for the agent to put in a branch, a
        # commit or a pull request rather than ask for what was just copied.
        if note := source_note(self.pasted_source_url):
            prompt = f"{prompt}\n\n{note}"

        # The preamble leads: it frames the task and names the skill to work by, so it
        # reads as the instructions the typed and pasted content are then handed to.
        if self.prompt_preamble:
            prompt = f"{self.prompt_preamble}\n\n{prompt}".strip()

        self.run_ai_agent(
            prompt=prompt,
            database=database_name,
        )
