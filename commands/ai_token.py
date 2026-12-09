"""Store the GitHub token of an organisation for the `odev ai` sandbox, from a script or from Odesk.

Usage::

    echo "$TOKEN" | odev ai-token set my-org   # The token is read on stdin, never from the arguments
    odev ai-token status my-org               # Prints `stored` or `missing`
    odev ai-token check my-org                # Prints `ok` or one warning code per line when the token is too broad
    odev ai-token remove my-org
"""

from __future__ import annotations

import json
import re
import sys
import urllib.error
import urllib.request

from odev.common import args
from odev.common.commands import Command
from odev.common.connectors.git import GITHUB_DOMAIN
from odev.common.logging import logging

from odev.plugins.odev_plugin_ai.common.agent import AgentCLI


logger = logging.getLogger(__name__)

ORG_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})$")
"""What GitHub accepts as a user or organisation name."""


API = "https://api.github.com"
MANY_REPOSITORIES = 20
"""Beyond this many private repositories, a token is more than "the repositories the agent works on"."""

BROAD_SCOPES = ("repo", "workflow", "admin:org", "admin:repo_hook", "delete_repo", "write:org", "admin:public_key")


def _api(path: str, token: str) -> tuple[object, dict[str, str]]:
    request = urllib.request.Request(  # noqa: S310 - fixed https URL
        f"{API}{path}", headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"}
    )

    with urllib.request.urlopen(request, timeout=10) as response:  # noqa: S310 - fixed https URL
        return json.load(response), {k.lower(): v for k, v in response.headers.items()}


def _private_repository_count(token: str) -> int:
    """How many private repositories the token reaches, in one request whatever their number.

    One repository per page: the ``last`` page of the ``Link`` header is the count. A token on
    "All repositories" of a big organisation reaches thousands, far past one page of 100.
    """
    repositories, headers = _api("/user/repos?visibility=private&per_page=1", token)
    if match := re.search(r'[?&]page=(\d+)>;\s*rel="last"', headers.get("link", "")):
        return int(match.group(1))
    return len(repositories) if isinstance(repositories, list) else 0


def audit_github_token(token: str) -> list[str]:
    """Warning codes for a token wider than the agent needs, empty when it looks right.

    GitHub does not list the permissions of a fine-grained token: only the number of private
    repositories it reaches can be seen. Write access cannot: the ``permissions`` of a repository are
    the user's role there, which the token does not narrow (a read-only token of a user who can push
    shows ``push``). Public repositories do not count either: every fine-grained token reads them all.
    """
    try:
        if not token.startswith("github_pat_"):
            _, headers = _api("/user", token)
            scopes = {s.strip() for s in headers.get("x-oauth-scopes", "").split(",") if s.strip()}
            return ["classic", *(f"scope:{scope}" for scope in sorted(scopes & set(BROAD_SCOPES)))]

        count = _private_repository_count(token)
    except (urllib.error.URLError, OSError, ValueError):
        return ["unchecked"]

    return [f"many_repositories:{count}"] if count > MANY_REPOSITORIES else []


class AITokenCommand(Command):
    """Store, check or forget the GitHub token the sandbox uses for an organisation."""

    _name = "ai-token"

    action = args.String(description="'set' (token on stdin), 'status', 'check' or 'remove'.")
    org = args.String(description="GitHub organisation (or user) the token is for.")

    def run(self) -> None:
        action = self.args.action.strip().lower()
        org = self.args.org.strip().lower()

        if not ORG_RE.match(org):
            raise self.error(f"{self.args.org!r} is not a GitHub organisation name.")

        scope = f"api:{org}"

        if action == "set":
            self._set(scope)
        elif action == "status":
            token = self.store.secrets.get(GITHUB_DOMAIN, scope=scope, fields=["password"], ask_missing=False).password
            print("stored" if token else "missing")  # noqa: T201 - the output is read by Odesk
        elif action == "check":
            self._check(scope)
        elif action == "remove":
            self.store.secrets.invalidate(GITHUB_DOMAIN, scope=scope)
            logger.info(f"The GitHub token of {org} is forgotten.")
        else:
            raise self.error(f"Unknown action {action!r}. Use `set`, `status`, `check` or `remove`.")

    def _set(self, scope: str) -> None:
        token = sys.stdin.read().strip()

        if not token or AgentCLI._github_token_malformed(token):
            raise self.error("This is not a GitHub token (empty, spaces, line breaks...), it is not kept.")

        self.store.secrets.set(GITHUB_DOMAIN, "", token, scope=scope)
        logger.info(f"The GitHub token of {scope.removeprefix('api:')} is stored.")

    def _check(self, scope: str) -> None:
        token = self.store.secrets.get(GITHUB_DOMAIN, scope=scope, fields=["password"], ask_missing=False).password

        if not token:
            raise self.error("No token is stored for this organisation.")

        print("\n".join(audit_github_token(token)) or "ok")  # noqa: T201 - the output is read by Odesk
