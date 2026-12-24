"""Launch an AI CLI agent sandboxed with bwrap."""

import os
import re
from pathlib import Path

from odev.common import args
from odev.common.commands import DatabaseCommand
from odev.common.logging import logging

from odev.plugins.odev_plugin_ai.common.mixins import AICommandMixin
from odev.plugins.odev_plugin_ai.common.paste import (
    PasteError,
    clipboard_is_odoo_copy,
    drop_pasted_task,
    pasted_task_note,
    read_clipboard_source_url,
    save_pasted_task,
    source_note,
    task_id_of_url,
)


logger = logging.getLogger(__name__)

SESSION_ID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.IGNORECASE)
"""What a session id looks like, used to tell one from prompt text.

``--resume`` takes its value optionally, so argparse hands it whatever word follows on
the command line - and before a prompt, that word is the prompt's, not a session's.
"""


DATABASE_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,62}")
"""What a database name the prompt's first word is tried as may look like: nothing SQL could read as code."""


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
        from odev.common.databases import DummyDatabase  # noqa: PLC0415 - only needed on this path

        # The first positional arg may be the start of the prompt, which can come from a task
        # someone else wrote: anything that is not a plain database name is never looked up,
        # as odev builds that lookup's SQL from the name as it is.
        if self.database_name and not DATABASE_NAME.fullmatch(self.database_name):
            return DummyDatabase()
        try:
            return super().infer_database_instance()
        except Exception:  # noqa: BLE001 - any failure means "not a database"
            return DummyDatabase()

    def _wait_for_copy(self) -> None:
        """Make sure what is on the clipboard is what the developer means to send.

        The clipboard is read once, right after this, so the copy has to be there first.
        A copy made in Odoo's editor (a task) may be the one just made, or one left from
        earlier: it is named, with its task id, and Enter sends it. Started from Odesk
        (ODESK_PASTE), the task was copied for this run: it is read without asking. Anything
        else waits for the developer to copy the description, come back and press Enter.
        """
        if clipboard_is_odoo_copy():
            url = read_clipboard_source_url()
            task_id = task_id_of_url(url)
            found = f"task {task_id}" if task_id else "an Odoo description"
            source = f" ({url})" if url else ""
            if os.environ.get("ODESK_PASTE"):
                logger.info(f"Read {found} from the clipboard{source}.")
                return
            if self.console.confirm(f"Found {found} on the clipboard{source}. Send it?", default=True):
                return
        self.console.input("Copy what you want to send, then press Enter to read it from the clipboard...")

    def _check_unattended_paste(self) -> None:
        """Refuse a pasted task with nobody to approve what the agent runs, or have the user confirm it.

        A pasted task is written by others and could steer the agent; the commands it runs are what
        the user approves one by one. ``--headless`` approves them all and has nobody to ask: it is
        refused. ``-y`` approves them all too, which the user, at the keyboard, confirms first.
        """
        if self.args.headless:
            raise self.error(
                "--paste cannot run with --headless: a pasted task is written by others and could steer the "
                "agent, and with --headless every command it runs is approved with nobody to see it."
            )
        if self.args.yolo and not self.console.confirm(
            "-y approves every command the agent runs, and the pasted task, written by others (the client, "
            "an e-mail), could steer it. Approve them all anyway?",
            default=False,
        ):
            raise self.error("Run again without -y: the agent will ask before each command.")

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

        # The pasted task is saved to a file the agent reads, not put in the prompt: written by
        # others, it is material to work on, and the prompt holds only the user's own words.
        pasted: Path | None = None
        if self.args.paste:
            self._check_unattended_paste()
            self._wait_for_copy()
            try:
                pasted = save_pasted_task()
            except PasteError as error:
                raise self.error(str(error)) from error
            # The page it was copied on: kept for a command that takes more from it (the
            # Ps-Tools task an analysis is delivered to), and told to the agent below.
            self.pasted_source_url = read_clipboard_source_url()

        # After the typed words, which read as how to treat the task: the note naming its file.
        prompt = "\n\n".join(part for part in (" ".join(prompt_parts), pasted and pasted_task_note(pasted)) if part)

        # Last, after the task: its id and link, for the agent to put in a branch, a
        # commit or a pull request rather than ask for what was just copied.
        if note := source_note(self.pasted_source_url):
            prompt = f"{prompt}\n\n{note}"

        # The preamble leads: it frames the task and names the skill to work by, so it
        # reads as the instructions the typed and pasted content are then handed to.
        if self.prompt_preamble:
            prompt = f"{self.prompt_preamble}\n\n{prompt}".strip()

        try:
            self.run_ai_agent(
                prompt=prompt,
                database=database_name,
                # Read-only: the agent reads the task, and cannot rewrite what it was asked.
                extra_ro_bind_dirs=[str(pasted.parent)] if pasted else None,
            )
        finally:
            if pasted:
                drop_pasted_task(pasted)
