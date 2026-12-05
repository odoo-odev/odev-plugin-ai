"""Store the GitHub token of an organisation for the `odev ai` sandbox, from a script or from Odesk.

Usage::

    echo "$TOKEN" | odev ai-token set my-org   # The token is read on stdin, never from the arguments
    odev ai-token status my-org               # Prints `stored` or `missing`
    odev ai-token remove my-org
"""

from __future__ import annotations

import re
import sys

from odev.common import args
from odev.common.commands import Command
from odev.common.connectors.git import GITHUB_DOMAIN
from odev.common.logging import logging

from odev.plugins.odev_plugin_ai.common.agent import AgentCLI


logger = logging.getLogger(__name__)

ORG_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})$")
"""What GitHub accepts as a user or organisation name."""


class AITokenCommand(Command):
    """Store, check or forget the GitHub token the sandbox uses for an organisation."""

    _name = "ai-token"

    action = args.String(description="'set' (token on stdin), 'status' or 'remove'.")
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
        elif action == "remove":
            self.store.secrets.invalidate(GITHUB_DOMAIN, scope=scope)
            logger.info(f"The GitHub token of {org} is forgotten.")
        else:
            raise self.error(f"Unknown action {action!r}. Use `set`, `status` or `remove`.")

    def _set(self, scope: str) -> None:
        token = sys.stdin.read().strip()

        if not token or AgentCLI._github_token_malformed(token):
            raise self.error("This is not a GitHub token (empty, spaces, line breaks...), it is not kept.")

        self.store.secrets.set(GITHUB_DOMAIN, "", token, scope=scope)
        logger.info(f"The GitHub token of {scope.removeprefix('api:')} is stored.")
