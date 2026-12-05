"""The GitHub token handed to the agent must be one `gh` can send.

A malformed token (a pasted log line, with spaces and terminal escape codes) never reaches
GitHub: `gh` fails locally on every call, GitHub never answers 401, so the token used to be
kept forever.
"""

import subprocess
from types import SimpleNamespace

import pytest

from odev.plugins.odev_plugin_ai.common import agent as agent_module
from odev.plugins.odev_plugin_ai.common.agent import AgentCLI


VALID = "github_pat_11ABCDEFG0123456789_abcdefghijklmnopqrstuvwxyz"
PASTED_LOG = "\x1b[1m[i]\x1b[0m Logged in as someone ghp_abc"


@pytest.mark.parametrize("token", [VALID, "ghp_" + "a" * 36, "gho_xyz"])
def test_well_formed_tokens(token: str) -> None:
    assert not AgentCLI._github_token_malformed(token)


@pytest.mark.parametrize("token", [PASTED_LOG, "ghp_abc\n", "ghp_ abc", "ghp_é", ""])
def test_malformed_tokens(token: str) -> None:
    assert AgentCLI._github_token_malformed(token)


def test_malformed_token_is_rejected_without_asking_github(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_call(*args, **kwargs):
        raise AssertionError("GitHub must not be asked about a malformed token")

    monkeypatch.setattr(subprocess, "run", no_call)
    assert AgentCLI._github_token_rejected(PASTED_LOG)


class _Secrets:
    def __init__(self, password: str) -> None:
        self.password = password
        self.invalidated = False

    def get(self, *args, **kwargs) -> SimpleNamespace:
        return SimpleNamespace(password=self.password)

    def invalidate(self, *args, **kwargs) -> None:
        self.invalidated = True
        self.password = ""


def _agent(secrets: _Secrets) -> SimpleNamespace:
    return SimpleNamespace(
        store=SimpleNamespace(secrets=secrets),
        headless=True,
        config=SimpleNamespace(ai=SimpleNamespace(offer_github_access="ask")),
        _github_token_rejected=AgentCLI._github_token_rejected,
        _github_token_malformed=AgentCLI._github_token_malformed,
        profile=None,
        _github_scope="api",
    )


def _gh_auth_token(stdout: str):
    def run(cmd, *args, **kwargs):
        assert cmd == ["gh", "auth", "token"]
        return subprocess.CompletedProcess(cmd, 0, stdout=stdout, stderr="")

    return run


def test_stored_malformed_token_is_forgotten(monkeypatch: pytest.MonkeyPatch) -> None:
    secrets = _Secrets(PASTED_LOG)
    monkeypatch.setattr(agent_module.subprocess, "run", _gh_auth_token(""))

    assert AgentCLI._get_github_token(_agent(secrets)) is None
    assert secrets.invalidated


def test_stored_malformed_token_falls_back_to_gh_login(monkeypatch: pytest.MonkeyPatch) -> None:
    secrets = _Secrets(PASTED_LOG)
    monkeypatch.setattr(agent_module.subprocess, "run", _gh_auth_token(VALID + "\n"))

    assert AgentCLI._get_github_token(_agent(secrets)) == VALID
    assert secrets.invalidated


def test_malformed_gh_login_token_is_not_used(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(agent_module.subprocess, "run", _gh_auth_token(PASTED_LOG))

    assert AgentCLI._get_github_token(_agent(_Secrets(""))) is None
