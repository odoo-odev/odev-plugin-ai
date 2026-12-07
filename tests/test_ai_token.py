"""`odev ai-token` stores the token of an organisation, read on stdin."""

import io
from types import SimpleNamespace

import pytest

from odev.plugins.odev_plugin_ai.commands import ai_token
from odev.plugins.odev_plugin_ai.commands.ai_token import AITokenCommand


class _Secrets:
    def __init__(self) -> None:
        self.saved: list[tuple] = []

    def set(self, key: str, login: str, password: str, scope: str = "") -> None:
        self.saved.append((key, password, scope))


def _command(monkeypatch: pytest.MonkeyPatch, action: str, org: str, secrets: _Secrets) -> AITokenCommand:
    monkeypatch.setattr(AITokenCommand, "store", SimpleNamespace(secrets=secrets))
    command = AITokenCommand.__new__(AITokenCommand)
    command.args = SimpleNamespace(action=action, org=org)
    return command


def test_token_is_stored_under_the_organisation(monkeypatch: pytest.MonkeyPatch) -> None:
    secrets = _Secrets()
    monkeypatch.setattr("sys.stdin", io.StringIO("github_pat_abc123\n"))

    _command(monkeypatch, "set", "My-Org", secrets).run()

    assert secrets.saved == [("github.com", "github_pat_abc123", "api:my-org")]


@pytest.mark.parametrize("stdin", ["", "two words", "\x1b[1mtoken"])
def test_malformed_token_is_not_stored(monkeypatch: pytest.MonkeyPatch, stdin: str) -> None:
    secrets = _Secrets()
    monkeypatch.setattr("sys.stdin", io.StringIO(stdin))

    with pytest.raises(Exception, match="not a GitHub token"):
        _command(monkeypatch, "set", "my-org", secrets).run()

    assert not secrets.saved


def test_organisation_name_is_checked(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(Exception, match="not a GitHub organisation"):
        _command(monkeypatch, "set", "../etc", _Secrets()).run()


def test_audit_warns_about_a_classic_token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ai_token, "_api", lambda path, token: ({}, {"x-oauth-scopes": "repo, read:user"}))

    assert ai_token.audit_github_token("ghp_" + "a" * 36) == ["classic", "scope:repo"]


def test_audit_counts_every_private_repository_from_the_last_page(monkeypatch: pytest.MonkeyPatch) -> None:
    """A token on "All repositories" of a big organisation: the count goes far past one page."""
    asked: list[str] = []
    link = (
        '<https://api.github.com/user/repos?visibility=private&per_page=1&page=2>; rel="next", '
        '<https://api.github.com/user/repos?visibility=private&per_page=1&page=5731>; rel="last"'
    )

    def api(path: str, token: str) -> tuple[object, dict[str, str]]:
        asked.append(path)
        return [{"private": True}], {"link": link}

    monkeypatch.setattr(ai_token, "_api", api)

    assert ai_token.audit_github_token("github_pat_abc") == ["many_repositories:5731"]
    assert asked == ["/user/repos?visibility=private&per_page=1"]


def test_audit_accepts_a_token_of_a_user_who_can_push(monkeypatch: pytest.MonkeyPatch) -> None:
    """The user's role is not the token's rights: a single repository, even with push, is fine."""
    selected = [{"private": True, "permissions": {"pull": True, "push": True, "admin": True}}]
    monkeypatch.setattr(ai_token, "_api", lambda path, token: (selected, {}))

    assert ai_token.audit_github_token("github_pat_abc") == []


def test_audit_reports_an_unreachable_api(monkeypatch: pytest.MonkeyPatch) -> None:
    def unreachable(path: str, token: str) -> None:
        raise OSError("offline")

    monkeypatch.setattr(ai_token, "_api", unreachable)

    assert ai_token.audit_github_token("github_pat_abc") == ["unchecked"]
