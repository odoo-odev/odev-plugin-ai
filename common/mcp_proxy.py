"""What each MCP server of a folder may do: read only, or read and change.

A server of ``ai-mcp.json`` has an ``access`` of odev's own, no part of the MCP format: ``read``
or ``write``. It is taken out before the servers are handed to an agent, and applied here:

- a remote server is reached through a proxy on the host, on a Unix socket mounted in the
  sandbox. It holds the address and the headers, so the key never enters the sandbox, and with
  ``read`` it lists and forwards only the tools the server marks as reading;
- a local one with ``read`` runs behind the same rule, in the sandbox (`common.mcp_bridge`):
  that stops mistakes, not an agent set on using the server's key itself.

A server with no ``access`` - written before it existed - is handed over as it is.
"""

from __future__ import annotations

import http.client
import json
import os
import shutil
import socketserver
import ssl
import tempfile
import threading
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import urlsplit

from odev.common.logging import logging

from odev.plugins.odev_plugin_ai.common.mcp import is_remote
from odev.plugins.odev_plugin_ai.common.mcp_bridge import REWRITTEN, ReadOnlyRule, events


logger = logging.getLogger(__name__)

BRIDGE_SOURCE = Path(__file__).with_name("mcp_bridge.py")

READ, WRITE = "read", "write"

FORWARDED_REQUEST_HEADERS = ("Content-Type", "Accept", "Mcp-Session-Id", "Mcp-Protocol-Version", "Last-Event-ID")
"""Headers passed on from the sandbox. Any other, ``Authorization`` first, is dropped."""

FORWARDED_RESPONSE_HEADERS = ("Content-Type", "Mcp-Session-Id")

UPSTREAM_TIMEOUT = 300
"""Seconds an answer may take: some tools are slow."""


def access_of(server: dict) -> str | None:
    """``read``, ``write``, or None when the server says nothing. A value not known reads only."""
    access = server.get("access")
    return access if access in (None, WRITE) else READ


class _UnixServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True

    def __init__(self, path: str, proxy: ServerProxy) -> None:
        self.proxy = proxy
        # Created 0600 from the start, not chmod-ed after: no window where it is wider.
        previous = os.umask(0o177)
        try:
            super().__init__(path, _Handler)
        finally:
            os.umask(previous)


class _Handler(BaseHTTPRequestHandler):
    server: _UnixServer
    protocol_version = "HTTP/1.0"  # One request per connection: the bridge opens one each time.

    def address_string(self) -> str:
        return "sandbox"  # A Unix socket client has no address.

    def log_message(self, format, *args) -> None:  # noqa: A002 - the signature of BaseHTTPRequestHandler
        logger.debug(f"MCP proxy: {format % args}")

    def do_POST(self) -> None:
        self.server.proxy.post(self)

    def do_DELETE(self) -> None:
        self.server.proxy.forward(self, "DELETE", None, {})

    def do_GET(self) -> None:
        # No stream opened by the server: the specification lets one answer 405 to it.
        self.send_response(405)
        self.send_header("Allow", "POST, DELETE")
        self.end_headers()

    def reply(self, status: int, payload, session_id: str | None = None) -> None:
        data = payload.encode() if isinstance(payload, str) else json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "text/plain" if isinstance(payload, str) else "application/json")
        self.send_header("Content-Length", str(len(data)))
        if session_id:
            self.send_header("Mcp-Session-Id", session_id)
        self.end_headers()
        self.wfile.write(data)


class ServerProxy:
    """One remote MCP server on a Unix socket: only its address, with its headers, and its rule."""

    def __init__(self, name: str, server: dict, socket_path: Path) -> None:
        target = urlsplit(server["url"])
        if target.scheme not in ("http", "https") or not target.hostname:
            raise ValueError("its address is not an http(s) URL")
        self.name = name
        self.scheme, self.host, self.port = target.scheme, target.hostname, target.port
        self.path = (target.path or "/") + (f"?{target.query}" if target.query else "")
        self.headers = {str(k): str(v) for k, v in (server.get("headers") or {}).items()}
        self.rule = ReadOnlyRule(name) if access_of(server) == READ else None
        self._server = _UnixServer(str(socket_path), self)
        threading.Thread(target=self._server.serve_forever, name=f"mcp-{name}", daemon=True).start()

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()

    def post(self, handler: _Handler) -> None:
        """Answer one POST of the sandbox: refuse it, or forward it."""
        try:
            length = int(handler.headers.get("Content-Length") or 0)
            payload = json.loads(handler.rfile.read(max(length, 0)))
        except ValueError:
            handler.reply(400, {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}})
            return

        if self.rule and (answer := self.rule.answer_instead(payload)) is not None:
            handler.reply(200, answer)
            return

        asked = {}
        if self.rule:
            messages = payload if isinstance(payload, list) else [payload]
            asked = {json.dumps(m["id"]): m["method"] for m in messages if m.get("method") in REWRITTEN and "id" in m}

        # Written anew, not passed on as it came: what the rule read is exactly what is sent.
        self.forward(handler, "POST", json.dumps(payload).encode(), asked)

    def forward(self, handler: _Handler, method: str, body: bytes | None, asked: dict) -> None:
        """Send one request to the server; ``asked`` maps the ids the rule rewrites the answer of to their method."""
        headers = {name: value for name in FORWARDED_REQUEST_HEADERS if (value := handler.headers.get(name))}
        headers["User-Agent"] = "odev-mcp-proxy"
        own = {name.lower() for name in self.headers}
        headers = {**{k: v for k, v in headers.items() if k.lower() not in own}, **self.headers}
        connection = self._connection()
        started = False

        try:
            connection.request(method, self.path, body=body, headers=headers)
            response = connection.getresponse()

            if problem := self._problem(response):
                handler.reply(502 if response.status < 400 else response.status, problem)  # noqa: PLR2004
            elif asked:
                self._relay_rewritten(handler, response, asked)
            else:
                started = True
                self._relay(handler, response)
        except (OSError, http.client.HTTPException, ValueError) as error:
            logger.debug(f"MCP proxy: {self.name} failed: {error}")
            if not started:
                handler.reply(502, f"the server could not be reached ({error.__class__.__name__})")
        finally:
            connection.close()

    def _connection(self) -> http.client.HTTPConnection:
        if self.scheme == "http":
            return http.client.HTTPConnection(self.host, self.port, timeout=UPSTREAM_TIMEOUT)
        context = ssl.create_default_context()
        return http.client.HTTPSConnection(self.host, self.port, timeout=UPSTREAM_TIMEOUT, context=context)

    @staticmethod
    def _problem(response: http.client.HTTPResponse) -> str | None:
        """What to tell of an answer the agent could not make sense of."""
        if response.status in (401, 403):
            return (
                "the server refused the key, or was given none. The user can check it in the folder's settings in "
                "Odesk. Signing in from a browser is not possible through odev's filter."
            )
        if 300 <= response.status < 400:  # noqa: PLR2004
            # Not followed: the key would go to an address the user did not write.
            return f"the server moved to {response.getheader('Location')}: the user has to set that address."
        return None

    @staticmethod
    def _relay(handler: _Handler, response: http.client.HTTPResponse) -> None:
        handler.send_response(response.status)
        for name in FORWARDED_RESPONSE_HEADERS:
            if value := response.getheader(name):
                handler.send_header(name, value)
        handler.end_headers()

        # Streamed as it comes: an event stream is only over when the server closes it.
        while chunk := response.read1(65536):
            handler.wfile.write(chunk)
            handler.wfile.flush()

    def _relay_rewritten(self, handler: _Handler, response: http.client.HTTPResponse, asked: dict) -> None:
        """Pass back the answers the rule changes, as plain JSON."""
        messages: list = []
        waited = set(asked)

        if "text/event-stream" in (response.getheader("Content-Type") or ""):
            bodies = events(response)
        else:
            bodies = [response.read() or b"null"]

        for body in bodies:
            payload = json.loads(body)
            for message in payload if isinstance(payload, list) else [payload]:
                key = json.dumps(message.get("id")) if isinstance(message, dict) and "method" not in message else None
                messages.append(self.rule.rewrite(message, asked.get(key)))
                waited.discard(key)
            if not waited:
                break  # Some servers leave the stream open once everything is answered.

        payload = messages[0] if len(messages) == 1 else messages
        handler.reply(response.status, payload, session_id=response.getheader("Mcp-Session-Id"))


class GuardedServers:
    """The servers of a folder with their ``access`` applied, for the duration of one run."""

    def __init__(self, servers: dict) -> None:
        self.directory: Path | None = None
        self.proxies: list[ServerProxy] = []
        self.servers: dict[str, dict] = {}
        """The servers as handed to the agent."""

        for name, server in servers.items():
            try:
                guarded = self._guard(name, server)
            except (OSError, ValueError) as error:
                # Never handed over without its limit instead.
                logger.warning(f"The agent runs without the MCP server {name!r}: {error}")
                continue
            self.servers[name] = guarded

    def _guard(self, name: str, server: dict) -> dict:
        access = access_of(server)
        plain = {key: value for key, value in server.items() if key != "access"}

        if not is_remote(server):
            if access != READ:
                return plain
            command = ["read-only", name, server["command"], *server.get("args", [])]
            return {**plain, "command": "python3", "args": ["-I", str(self._bridge()), *command]}

        # Without a key to protect, a server that may change data is reached as before: the agent
        # can then sign in to it from a browser.
        if access is None or (access == WRITE and not server.get("headers")):
            return plain

        if server.get("type") == "sse":
            if access == WRITE:
                return plain
            raise ValueError("read only is not available for the older 'sse' type of server")

        bridge = self._bridge()
        socket_path = bridge.with_name(f"{len(self.proxies)}.sock")
        self.proxies.append(ServerProxy(name, server, socket_path))
        return {
            "type": "stdio",
            "command": "python3",
            "args": ["-I", str(bridge), "socket", name, str(socket_path)],
            "env": {},
        }

    def _bridge(self) -> Path:
        """The bridge, in the folder mounted in the sandbox (made on first use, private to the user)."""
        if self.directory is None:
            self.directory = Path(tempfile.mkdtemp(prefix="odev-ai-mcp-")).resolve()
            shutil.copyfile(BRIDGE_SOURCE, self.directory / BRIDGE_SOURCE.name)
        return self.directory / BRIDGE_SOURCE.name

    def stop(self) -> None:
        for proxy in self.proxies:
            proxy.stop()
        self.proxies = []
        if self.directory is not None:
            shutil.rmtree(self.directory, ignore_errors=True)
            self.directory = None
