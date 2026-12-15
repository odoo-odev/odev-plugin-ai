"""Which macOS sandbox backend `get_sandbox_class()` picks.

The remembered `ai_macos.sandbox_backend` decides; the first time it is still 'ask', the user is
asked once, interactively, and the answer is remembered - unless there is nobody to ask,
in which case the stronger isolation is preferred for that run without remembering it.
Picking Apple container also offers its microVM settings, each prefilled with its default.
"""

from configparser import ConfigParser
from types import SimpleNamespace

import pytest

from odev.common.errors import OdevError

from odev.plugins.odev_plugin_ai.common import sandbox
from odev.plugins.odev_plugin_ai.common.sandbox import apple_container
from odev.plugins.odev_plugin_ai.common.sandbox.apple_container import AppleContainerSandbox
from odev.plugins.odev_plugin_ai.common.sandbox.seatbelt import SeatbeltSandbox
from odev.plugins.odev_plugin_ai.config import AiMacosSection


@pytest.fixture
def container_available(monkeypatch):
    """Make the Apple container backend look installed and ready, without a real `container` CLI."""
    monkeypatch.setattr(apple_container, "find_container_bin", lambda: "/opt/homebrew/bin/container")
    monkeypatch.setattr(AppleContainerSandbox, "check_support", classmethod(lambda cls: (True, "")))


@pytest.fixture
def container_unavailable(monkeypatch):
    monkeypatch.setattr(apple_container, "find_container_bin", lambda: None)
    monkeypatch.setattr(
        AppleContainerSandbox, "check_support", classmethod(lambda cls: (False, "`container` CLI not found."))
    )


class _FakeConfig:
    """Config holding a real `AiMacosSection`, so what the prompts store is validated for real."""

    def __init__(self, backend: str = "ask"):
        parser = ConfigParser()
        parser.add_section("ai_macos")
        self.parser = parser
        self.ai_macos = AiMacosSection("ai_macos", self)
        self.ai_macos.sandbox_backend = backend

    def save(self):
        pass


class _FakeConsole:
    def __init__(self, *, bypass_prompt: bool = False, answer: str = "apple-container"):
        self.bypass_prompt = bypass_prompt
        self.answer = answer
        self.asked: list[str] = []
        self.typed: list[str] = []
        """What the user types into the free text questions, in order; Enter (the default) once exhausted."""
        self.text_asked: list[tuple[str, str]] = []

    def select(self, message, choices, default=None):
        self.asked.append(message)
        self.choices = choices
        return self.answer

    def integer(self, message, default=None, min_value=None, max_value=None):
        self.text_asked.append((message, str(default)))
        return int(self.typed.pop(0)) if self.typed else default

    def text(self, message, default=""):
        self.text_asked.append((message, default))
        return self.typed.pop(0) if self.typed else default


@pytest.fixture
def framework(monkeypatch):
    """Fake `odev.common.framework` holding the config, and the sandbox module's `console`, which `_macos_sandbox_class` reads."""
    import odev.common as common_pkg  # noqa: PLC0415 - only needed here, to patch the module attribute in place

    fake = SimpleNamespace(config=_FakeConfig(), console=_FakeConsole())
    monkeypatch.setattr(common_pkg, "framework", fake)
    monkeypatch.setattr(sandbox, "console", fake.console)
    sandbox._macos_sandbox_class.cache_clear()
    yield fake
    sandbox._macos_sandbox_class.cache_clear()


def _macos_sandbox_class():
    """Pick the backend as a new odev run would: the choice is cached within a run, not across them."""
    sandbox._macos_sandbox_class.cache_clear()
    return sandbox._macos_sandbox_class()


# --- the remembered preference, asked for once ----------------------------------------


def test_remembered_apple_container_is_used_without_asking(monkeypatch, framework, container_available):
    framework.config.ai_macos.sandbox_backend = "apple-container"

    assert _macos_sandbox_class() is AppleContainerSandbox
    assert framework.console.asked == []


def test_remembered_apple_container_is_never_replaced_by_seatbelt(monkeypatch, framework, container_unavailable):
    framework.config.ai_macos.sandbox_backend = "apple-container"

    with pytest.raises(OdevError, match="unavailable"):
        _macos_sandbox_class()


def test_remembered_seatbelt_is_used_without_asking(monkeypatch, framework, container_available):
    framework.config.ai_macos.sandbox_backend = "seatbelt"

    assert _macos_sandbox_class() is SeatbeltSandbox
    assert framework.console.asked == []


def test_first_run_asks_once_and_remembers_the_answer(monkeypatch, framework, container_available):
    framework.console.answer = "seatbelt"

    assert _macos_sandbox_class() is SeatbeltSandbox
    assert len(framework.console.asked) == 1
    assert framework.config.ai_macos.sandbox_backend == "seatbelt"

    # Asked once: a second run reads the now-remembered answer instead of asking again.
    assert _macos_sandbox_class() is SeatbeltSandbox
    assert len(framework.console.asked) == 1


def test_first_run_offers_apple_container_and_remembers_it(monkeypatch, framework, container_available):
    framework.console.answer = "apple-container"

    assert _macos_sandbox_class() is AppleContainerSandbox
    assert framework.config.ai_macos.sandbox_backend == "apple-container"


def test_cli_not_installed_is_asked_with_the_same_options_and_remembers_nothing(
    monkeypatch, framework, container_unavailable
):
    framework.console.answer = "seatbelt"

    assert _macos_sandbox_class() is SeatbeltSandbox
    assert len(framework.console.asked) == 1
    assert "NOT INSTALLED" not in dict(framework.console.choices)["apple-container"]
    assert framework.config.ai_macos.sandbox_backend == "ask"

    # Still 'ask': the question comes back on the next run.
    _macos_sandbox_class()
    assert len(framework.console.asked) == 2  # noqa: PLR2004 - once per run


def test_cli_not_installed_picking_apple_container_explains_how_and_stops(
    monkeypatch, framework, container_unavailable
):
    framework.console.answer = "apple-container"

    with pytest.raises(OdevError, match="brew install container"):
        _macos_sandbox_class()

    assert framework.config.ai_macos.sandbox_backend == "ask"
    assert framework.console.text_asked == []  # no microVM settings for a backend that cannot run


def test_cli_not_installed_and_nobody_to_ask_uses_seatbelt_silently(monkeypatch, framework, container_unavailable):
    framework.console.bypass_prompt = True

    assert _macos_sandbox_class() is SeatbeltSandbox
    assert framework.console.asked == []
    assert framework.config.ai_macos.sandbox_backend == "ask"


def test_nobody_to_ask_prefers_apple_container_without_remembering(monkeypatch, framework, container_available):
    framework.console.bypass_prompt = True

    assert _macos_sandbox_class() is AppleContainerSandbox
    assert framework.console.asked == []
    assert framework.config.ai_macos.sandbox_backend == "ask"


# --- the container settings, offered when Apple container is picked ------------------------


def test_picking_apple_container_offers_the_settings_with_their_defaults(monkeypatch, framework, container_available):
    framework.console.answer = "apple-container"

    assert _macos_sandbox_class() is AppleContainerSandbox
    assert [default for _, default in framework.console.text_asked] == ["4", "4g", "odev-ai-sandbox:latest"]


def test_pressing_enter_everywhere_keeps_the_defaults(monkeypatch, framework, container_available):
    framework.console.answer = "apple-container"

    _macos_sandbox_class()

    settings = framework.config.ai_macos
    assert (settings.container_cpus, settings.container_memory, settings.container_image) == (
        "4",
        "4g",
        "odev-ai-sandbox:latest",
    )


def test_the_answers_are_stored(monkeypatch, framework, container_available):
    framework.console.answer = "apple-container"
    framework.console.typed = ["8", "12g", "my-image:1"]

    _macos_sandbox_class()

    settings = framework.config.ai_macos
    assert (settings.container_cpus, settings.container_memory, settings.container_image) == ("8", "12g", "my-image:1")


def test_an_invalid_answer_is_asked_again(monkeypatch, framework, container_available):
    framework.console.answer = "apple-container"
    framework.console.typed = ["4", "lots", "0", "6g"]

    _macos_sandbox_class()

    assert framework.config.ai_macos.container_memory == "6g"
    assert len(framework.console.text_asked) == 5  # noqa: PLR2004 - CPUs once, memory three times, then the image


def test_seatbelt_is_not_asked_about_the_container(monkeypatch, framework, container_available):
    framework.console.answer = "seatbelt"

    _macos_sandbox_class()

    assert framework.console.text_asked == []


def test_the_settings_are_not_offered_again_once_remembered(monkeypatch, framework, container_available):
    framework.console.answer = "apple-container"
    _macos_sandbox_class()
    framework.console.text_asked.clear()

    assert _macos_sandbox_class() is AppleContainerSandbox
    assert framework.console.text_asked == []


# --- one odev run asks for the backend several times, but decides and warns once ------------


def test_a_fallback_nobody_chose_against_is_warned_about_once_per_run(
    monkeypatch, framework, container_unavailable, caplog
):
    # Installed, but with its image missing or its daemon down, and nobody to ask.
    monkeypatch.setattr(apple_container, "find_container_bin", lambda: "/opt/homebrew/bin/container")
    framework.console.bypass_prompt = True
    sandbox._macos_sandbox_class.cache_clear()

    assert sandbox._macos_sandbox_class() is SeatbeltSandbox
    assert sandbox._macos_sandbox_class() is SeatbeltSandbox

    assert caplog.text.count("falling back to Seatbelt") == 1


def test_the_question_is_asked_once_per_run_even_if_nothing_can_be_remembered(
    monkeypatch, framework, container_unavailable
):
    framework.console.answer = "seatbelt"
    sandbox._macos_sandbox_class.cache_clear()

    sandbox._macos_sandbox_class()
    sandbox._macos_sandbox_class()

    assert len(framework.console.asked) == 1


# --- the per-run override ---------------------------------------------------------------


def test_environment_overrides_the_remembered_backend(monkeypatch, framework, container_available):
    framework.config.ai_macos.sandbox_backend = "seatbelt"
    monkeypatch.setenv(sandbox.BACKEND_ENV, "apple-container")

    assert _macos_sandbox_class() is AppleContainerSandbox
    assert framework.config.ai_macos.sandbox_backend == "seatbelt"


def test_apple_container_asked_for_one_run_is_never_replaced_by_seatbelt(monkeypatch, framework, container_unavailable):
    framework.console.bypass_prompt = True
    monkeypatch.setenv(sandbox.BACKEND_ENV, "apple-container")

    with pytest.raises(OdevError, match="unavailable"):
        _macos_sandbox_class()


def test_unknown_override_is_refused(monkeypatch, framework):
    monkeypatch.setenv(sandbox.BACKEND_ENV, "docker")

    with pytest.raises(OdevError, match="docker"):
        _macos_sandbox_class()
