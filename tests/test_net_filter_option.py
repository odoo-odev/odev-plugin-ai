"""`--net-filter` sets the network filter of one run, over the `ai.net_filter` setting."""

import sys
from types import SimpleNamespace

import pytest

from odev.plugins.odev_plugin_ai.common.agent import AgentCLI


class _Ai(SimpleNamespace):
    def get(self, key: str, default=None):
        return getattr(self, key, default)


def _agent(setting: str, chosen: str | None) -> SimpleNamespace:
    return SimpleNamespace(config=SimpleNamespace(ai=_Ai(net_filter=setting)), net_filter=chosen)


def test_off_for_one_run_wins_over_the_setting() -> None:
    assert AgentCLI._start_net_session(_agent("on", "off"), "/w") is None


def test_without_the_option_the_setting_decides() -> None:
    assert AgentCLI._start_net_session(_agent("off", None), "/w") is None


def test_on_for_one_run_starts_the_filter_over_an_off_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    """Past the mode check, the filter starts: where it cannot run (Windows), it says so."""
    monkeypatch.setattr(sys, "platform", "win32")
    warned: list[str] = []
    monkeypatch.setattr("odev.plugins.odev_plugin_ai.common.agent.logger.warning", warned.append)
    assert AgentCLI._start_net_session(_agent("off", "on"), "/w") is None
    assert warned and "only supported on Linux and macOS" in warned[0]
