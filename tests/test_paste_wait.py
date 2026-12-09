"""What `--paste` does before reading the clipboard (`AICommand._wait_for_copy`)."""

from types import SimpleNamespace

import pytest

from odev.plugins.odev_plugin_ai.commands import ai


TASK = "https://www.odoo.com/odoo/project/123/tasks/4567890"


def command(confirm: bool):
    """A command whose console records what it asked, answering `confirm` to a question."""
    asked = []

    def ask(message, **_kwargs):
        asked.append(message)
        return confirm

    return SimpleNamespace(
        asked=asked, console=SimpleNamespace(confirm=ask, input=lambda message: asked.append(message))
    )


@pytest.fixture
def odoo_copy(monkeypatch):
    monkeypatch.delenv("ODESK_PASTE", raising=False)
    monkeypatch.setattr(ai, "clipboard_is_odoo_copy", lambda: True)
    monkeypatch.setattr(ai, "read_clipboard_source_url", lambda: TASK)


def test_names_the_task_and_sends_it(odoo_copy):
    cmd = command(confirm=True)
    ai.AICommand._wait_for_copy(cmd)
    assert cmd.asked == [f"Found task 4567890 on the clipboard ({TASK}). Send it?"]


def test_declined_waits_for_a_new_copy(odoo_copy):
    cmd = command(confirm=False)
    ai.AICommand._wait_for_copy(cmd)
    question, wait = cmd.asked
    assert question.startswith("Found task 4567890")
    assert wait.startswith("Copy what you want to send")


def test_from_odesk_reads_without_asking(odoo_copy, monkeypatch):
    monkeypatch.setenv("ODESK_PASTE", "1")
    cmd = command(confirm=False)
    ai.AICommand._wait_for_copy(cmd)
    assert cmd.asked == []


def test_from_odesk_without_an_odoo_copy_still_waits(monkeypatch):
    monkeypatch.setenv("ODESK_PASTE", "1")
    monkeypatch.setattr(ai, "clipboard_is_odoo_copy", lambda: False)
    cmd = command(confirm=True)
    ai.AICommand._wait_for_copy(cmd)
    assert cmd.asked[0].startswith("Copy what you want to send")
