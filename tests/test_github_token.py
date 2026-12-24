"""The GitHub token handed to the agent must be one `gh` can send.

A malformed token (a pasted log line, with spaces and terminal escape codes) never reaches
GitHub: `gh` fails locally on every call, GitHub never answers 401, so the token used to be
kept forever.
"""

import signal
import subprocess
import threading
from pathlib import Path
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


def _agent(secrets: _Secrets, use_gh_login: str = "yes") -> SimpleNamespace:
    agent = SimpleNamespace(
        store=SimpleNamespace(secrets=secrets),
        headless=True,
        console=SimpleNamespace(bypass_prompt=False),
        config=SimpleNamespace(ai=SimpleNamespace(offer_github_access="ask", use_gh_login=use_gh_login)),
        _github_token_rejected=AgentCLI._github_token_rejected,
        _github_token_malformed=AgentCLI._github_token_malformed,
        profile=None,
        _github_scope="api",
    )
    agent._gh_login_token = lambda: AgentCLI._gh_login_token(agent)
    return agent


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


def test_gh_login_is_used_in_a_folder_of_an_org_without_a_token(monkeypatch: pytest.MonkeyPatch) -> None:
    """A user logged in with `gh auth login` keeps it in a GitHub checkout, instead of being asked for a token."""
    monkeypatch.setattr(agent_module.subprocess, "run", _gh_auth_token(VALID + "\n"))

    assert AgentCLI._get_github_token(_agent(_Secrets("")), org="odoo") == VALID


def test_a_profile_does_not_borrow_the_gh_login(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(agent_module.subprocess, "run", _gh_auth_token(VALID + "\n"))
    agent = _agent(_Secrets(""))
    agent.profile = "perso"
    agent._github_scope = "api:perso"

    assert AgentCLI._get_github_token(agent) is None


def test_malformed_gh_login_token_is_not_used(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(agent_module.subprocess, "run", _gh_auth_token(PASTED_LOG))

    assert AgentCLI._get_github_token(_agent(_Secrets(""))) is None


class _Vault:
    """A secret store that, like odev's, can only be read from the main thread."""

    name = "secrets"

    def __init__(self, tokens: dict[str, str]) -> None:
        self.tokens = tokens
        self.database = SimpleNamespace(query=self._query)

    def _query(self, sql: str) -> list[tuple[str]]:
        signal.signal(signal.SIGINT, signal.getsignal(signal.SIGINT))  # what odev's queries do
        return [(scope,) for scope in self.tokens if scope.startswith("api:")]

    def get(self, key, scope="", **kwargs) -> SimpleNamespace:
        signal.signal(signal.SIGINT, signal.getsignal(signal.SIGINT))
        return SimpleNamespace(password=self.tokens.get(scope, ""))


def _net_agent(vault: _Vault, profile: str | None = None) -> SimpleNamespace:
    agent = SimpleNamespace(store=SimpleNamespace(secrets=vault), profile=profile)
    agent._github_token_malformed = AgentCLI._github_token_malformed
    agent._stored_github_token = lambda scope: AgentCLI._stored_github_token(agent, scope)
    return agent


def _resolve_in_thread(resolve, org: str | None) -> str | None:
    result: list[str | None] = []
    thread = threading.Thread(target=lambda: result.append(resolve(org)))
    thread.start()
    thread.join()
    return result[0]


def test_org_tokens_reach_the_proxy_threads() -> None:
    vault = _Vault({"api:odoo-ps": "tok-ps", "api:odoo-odev": "tok-odev", "api": "tok-default"})
    agent = _net_agent(vault)
    tokens = AgentCLI._stored_github_tokens(agent)
    resolve = AgentCLI._make_github_token_resolver(agent, None, None, tokens)

    assert tokens == {"odoo-ps": "tok-ps", "odoo-odev": "tok-odev"}
    assert _resolve_in_thread(resolve, "odoo-ps") == "tok-ps"
    assert _resolve_in_thread(resolve, "Odoo-Odev") == "tok-odev"
    assert _resolve_in_thread(resolve, "someone-else") == "tok-default"
    assert _resolve_in_thread(resolve, None) == "tok-default"


def test_resolver_falls_back_on_the_folder_org_then_the_profile() -> None:
    agent = _net_agent(_Vault({}), profile="work")
    tokens = {"odoo-odev": "tok-odev", "work": "tok-work"}

    assert AgentCLI._make_github_token_resolver(agent, "odoo-odev", None, tokens)("other") == "tok-odev"
    assert AgentCLI._make_github_token_resolver(agent, None, "tok-gh", tokens)("other") == "tok-work"
    assert AgentCLI._make_github_token_resolver(agent, None, "tok-gh", {})("other") == "tok-gh"


def test_unreadable_token_is_said(caplog: pytest.LogCaptureFixture) -> None:
    agent = _net_agent(_Vault({"api:odoo-ps": "", "api:odoo-odev": "tok-odev"}))

    assert AgentCLI._stored_github_tokens(agent) == {"odoo-odev": "tok-odev"}
    assert "odoo-ps could not be read" in caplog.text


def test_kept_tokens_label() -> None:
    assert AgentCLI._kept_github_tokens_label(None, {"b": "1", "a": "2"}) == "GitHub tokens of a, b kept on the host, "
    assert AgentCLI._kept_github_tokens_label("tok", {}) == "GitHub token kept on the host, "
    assert AgentCLI._kept_github_tokens_label(None, {}) == ""


def test_the_proxy_stops_when_the_launch_fails_before_the_agent(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """An error or a Ctrl+C between the proxy's start and the agent's must not leave the proxy running."""
    monkeypatch.setattr(agent_module.tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(agent_module.PostgresSandbox, "cleanup_orphans", classmethod(lambda cls: None))
    monkeypatch.setattr(agent_module, "load_folder_servers", lambda folder: {})
    ended: list[object] = []
    net = SimpleNamespace(note=lambda: "")

    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt

    agent = SimpleNamespace(
        edit=False,
        cli="claude",
        sandbox=SimpleNamespace(prepare_sandbox_config=lambda **kw: {"binds": [], "active_venv_path": None}),
        _resolve_resume=lambda resume, cwd: None,
        _start_net_session=lambda cwd: net,
        _end_net_session=ended.append,
        _start_clipboard_relay=lambda stop: None,
        _hand_environment_note=interrupted,
    )

    with pytest.raises(KeyboardInterrupt):
        AgentCLI.run(agent, "prompt", [str(tmp_path)])
    assert ended == [net]


def test_the_gh_login_is_not_lent_unasked(monkeypatch: pytest.MonkeyPatch) -> None:
    """It usually reaches every repository of the account (audit H6): never lent without a yes."""
    monkeypatch.setattr(agent_module.subprocess, "run", _gh_auth_token(VALID + "\n"))
    assert AgentCLI._get_github_token(_agent(_Secrets(""), use_gh_login="ask")) is None
    assert AgentCLI._get_github_token(_agent(_Secrets(""), use_gh_login="no")) is None


@pytest.mark.parametrize(("answer", "expected"), [(True, VALID), (False, None)])
def test_the_gh_login_is_lent_once_the_user_agreed(monkeypatch: pytest.MonkeyPatch, answer, expected) -> None:
    monkeypatch.setattr(agent_module.subprocess, "run", _gh_auth_token(VALID + "\n"))
    agent = _agent(_Secrets(""), use_gh_login="ask")
    agent.headless = False
    agent.console.confirm = lambda *a, **k: answer

    assert AgentCLI._gh_login_token(agent) == expected
    assert agent.config.ai.use_gh_login == ("yes" if answer else "no")
