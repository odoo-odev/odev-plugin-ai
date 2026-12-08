"""Copilot keeps its login in `~/.copilot`, mounted in the sandbox, once the user agrees (`CopilotHandler.prepare_login`)."""

import json
from types import SimpleNamespace

import pytest

from odev.plugins.odev_plugin_ai.common.handlers import copilot
from odev.plugins.odev_plugin_ai.common.handlers.copilot import CopilotHandler


class Console:
    """Answers every question with ``answer`` and counts them."""

    def __init__(self, answer: bool):
        self.answer = answer
        self.asked = 0

    def confirm(self, message, default=False):
        self.asked += 1
        return self.answer


@pytest.fixture
def handler(tmp_path, monkeypatch):
    monkeypatch.setattr(copilot.sys, "platform", "linux")
    return CopilotHandler("copilot", tmp_path, odev=None)


@pytest.fixture
def settings(tmp_path):
    return tmp_path / ".copilot" / "settings.json"


def config(offer="ask"):
    return SimpleNamespace(offer_copilot_saved_login=offer)


def test_yes_keeps_the_login_in_copilot_home(handler, settings):
    settings.parent.mkdir()
    settings.write_text(json.dumps({"theme": "dark"}))

    handler.prepare_login(Console(answer=True), config(), headless=False)

    assert json.loads(settings.read_text()) == {"theme": "dark", "storeTokenPlaintext": True}


def test_yes_creates_the_settings(handler, settings):
    handler.prepare_login(Console(answer=True), config(), headless=False)

    assert json.loads(settings.read_text()) == {"storeTokenPlaintext": True}


def test_no_is_remembered_and_changes_nothing(handler, settings):
    conf = config()

    handler.prepare_login(Console(answer=False), conf, headless=False)

    assert conf.offer_copilot_saved_login == "never"
    assert not settings.exists()


@pytest.mark.parametrize("choice", [True, False])
def test_a_choice_made_in_copilot_is_left_alone(handler, settings, choice):
    settings.parent.mkdir()
    settings.write_text(json.dumps({"storeTokenPlaintext": choice}))
    console = Console(answer=True)

    handler.prepare_login(console, config(), headless=False)

    assert console.asked == 0
    assert json.loads(settings.read_text()) == {"storeTokenPlaintext": choice}


@pytest.mark.parametrize(
    "case",
    [("darwin", False, "ask"), ("linux", True, "ask"), ("linux", False, "never")],
    ids=["macos", "headless", "answered-no"],
)
def test_not_asked(handler, settings, monkeypatch, case):
    platform, headless, offer = case
    monkeypatch.setattr(copilot.sys, "platform", platform)
    console = Console(answer=True)

    handler.prepare_login(console, config(offer), headless=headless)

    assert console.asked == 0
    assert not settings.exists()


def test_unreadable_settings_are_not_overwritten(handler, settings):
    settings.parent.mkdir()
    settings.write_text('{ // a comment\n "theme": "dark" }')
    console = Console(answer=True)

    handler.prepare_login(console, config(), headless=False)

    assert console.asked == 0
    assert settings.read_text() == '{ // a comment\n "theme": "dark" }'
