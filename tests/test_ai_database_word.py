"""The prompt's first word is looked up as a database only when it is a plain name (H12)."""

import pytest

from odev.common.commands import DatabaseCommand
from odev.common.databases import DummyDatabase

from odev.plugins.odev_plugin_ai.commands.ai import AICommand


@pytest.mark.parametrize("word", ["l'écran", "x'; DROP DATABASE demo; --", 'a"b', "two words"])
def test_a_prompt_word_is_never_looked_up(monkeypatch: pytest.MonkeyPatch, word: str) -> None:
    def lookup(self):
        raise AssertionError("looked up")

    monkeypatch.setattr(DatabaseCommand, "infer_database_instance", lookup)
    command = AICommand.__new__(AICommand)
    command.database_name = word
    assert isinstance(command.infer_database_instance(), DummyDatabase)


def test_a_plain_name_is_looked_up(monkeypatch: pytest.MonkeyPatch) -> None:
    found = object()
    monkeypatch.setattr(DatabaseCommand, "infer_database_instance", lambda self: found)
    command = AICommand.__new__(AICommand)
    command.database_name = "demo-17.0_ai"
    assert command.infer_database_instance() is found
