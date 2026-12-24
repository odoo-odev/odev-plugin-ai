"""What runs inside the sandbox between the agent and an MCP server, and the read-only rule.

Started by the agent in one of two ways::

    python3 -I mcp_bridge.py socket <name> <socket>
    python3 -I mcp_bridge.py read-only <name> <command> [args...]

``socket`` relays a remote server to the host-side proxy (`common.mcp_proxy`), which holds the
address and the key and applies the rule: nothing here has to be trusted. ``read-only`` starts a
local server and applies the rule itself; as it runs in the sandbox with the agent, it keeps the
agent from changing something by mistake, not from working around it.

It is copied next to the sockets and must stay standalone - the standard library only, no odev
import - because the sandbox runs it with whatever ``python3`` it has.
"""

from __future__ import annotations

import contextlib
import http.client
import json
import os
import socket
import subprocess
import sys
import threading


ENDPOINT = "/mcp"

REWRITTEN = frozenset({"tools/list", "initialize"})
"""Requests whose answer the read-only rule changes."""


class ReadOnlyRule:
    """Only the tools a server itself marks ``readOnlyHint`` are listed, and may be called.

    A tool with no mark counts as one that writes, which is also the default of the MCP specification.
    """

    def __init__(self, name: str) -> None:
        self.name = name
        self.reads: set[str] = set()

    def answer_instead(self, payload) -> dict | list | None:
        """The answer to give instead of forwarding ``payload``, or None to forward it."""
        messages = payload if isinstance(payload, list) else [payload]

        if not any(self._refused(m) for m in messages):
            return None

        # A batch is refused whole, every request in it answered: an unanswered one hangs the agent.
        answers = [self._refusal(m) for m in messages if isinstance(m, dict) and "id" in m and "method" in m]
        return answers if isinstance(payload, list) else (answers[0] if answers else [])

    def _refused(self, message) -> bool:
        if not isinstance(message, dict):
            return True
        if message.get("method") != "tools/call":
            return False
        params = message.get("params")
        tool = params.get("name") if isinstance(params, dict) else None
        return not isinstance(tool, str) or tool not in self.reads

    def _refusal(self, message: dict) -> dict:
        params = message.get("params")
        tool = params.get("name") if isinstance(params, dict) else None
        text = (
            f"Refused by odev: {self.name!r} is read only in this folder, and {tool or message['method']!r} was not run. "
            "Only the user can change that, in the folder's settings in Odesk."
        )
        answer = {"jsonrpc": "2.0", "id": message["id"]}
        if message.get("method") == "tools/call":
            return {**answer, "result": {"content": [{"type": "text", "text": text}], "isError": True}}
        return {**answer, "error": {"code": -32600, "message": text}}

    def rewrite(self, message, method: str | None):
        """Apply the rule to the answer ``message`` of a ``method`` request."""
        result = message.get("result") if isinstance(message, dict) else None

        if not isinstance(result, dict):
            return message

        if method == "tools/list" and isinstance(result.get("tools"), list):
            result["tools"] = [tool for tool in result["tools"] if self._learn(tool)]
        elif method == "initialize":
            note = (
                f"{self.name!r} is read only in this folder: the tools that change data are hidden by odev, not "
                "missing. Only the user can allow them, in the folder's settings in Odesk. If no tool is listed, "
                "the server does not say which of its tools only read."
            )
            own = result.get("instructions")
            result["instructions"] = f"{own}\n\n{note}" if isinstance(own, str) and own else note

        return message

    def _learn(self, tool) -> bool:
        name = tool.get("name") if isinstance(tool, dict) else None
        if not isinstance(name, str):
            return False
        annotations = tool.get("annotations")
        reads = isinstance(annotations, dict) and annotations.get("readOnlyHint") is True
        # Listed again with another mark: the last one counts.
        (self.reads.add if reads else self.reads.discard)(name)
        return reads


class Output:
    """JSON-RPC messages written on stdout, one per line, whole whatever the thread."""

    def __init__(self, stream=None) -> None:
        self.stream = stream or sys.stdout
        self._lock = threading.Lock()

    def emit(self, payload) -> None:
        for message in payload if isinstance(payload, list) else [payload]:
            if isinstance(message, dict):
                with self._lock:
                    self.stream.write(json.dumps(message, separators=(",", ":")) + "\n")
                    self.stream.flush()

    def emit_error(self, request, text: str) -> None:
        """Answer every request of ``request`` with ``text`` as an error."""
        for message in request if isinstance(request, list) else [request]:
            if isinstance(message, dict) and "id" in message and "method" in message:
                self.emit({"jsonrpc": "2.0", "id": message["id"], "error": {"code": -32000, "message": text}})


def events(lines):
    """The data of each event of a ``text/event-stream`` body, as it comes."""
    data: list[str] = []

    for raw in lines:
        line = raw.decode().rstrip("\r\n")
        if line.startswith("data:"):
            data.append(line[5:].removeprefix(" "))
        elif not line and data:
            yield "\n".join(data)
            data = []

    if data:
        yield "\n".join(data)


class UnixHTTPConnection(http.client.HTTPConnection):
    """An HTTP connection over a Unix socket instead of TCP."""

    def __init__(self, path: str, timeout: float | None = None) -> None:
        super().__init__("localhost", timeout=timeout)
        self.socket_path = path

    def connect(self) -> None:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self.timeout)
        sock.connect(self.socket_path)
        self.sock = sock


class SocketBridge:
    """Relay stdio to the proxy of a remote server."""

    def __init__(self, name: str, socket_path: str, output: Output | None = None) -> None:
        self.name = name
        self.socket_path = socket_path
        self.output = output or Output()
        self.session_id: str | None = None
        self.protocol_version: str | None = None

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}
        if self.session_id:
            headers["Mcp-Session-Id"] = self.session_id
        if self.protocol_version:
            headers["Mcp-Protocol-Version"] = self.protocol_version
        return headers

    def send(self, request) -> None:
        """POST one message (or batch) to the proxy and emit what comes back."""
        connection = UnixHTTPConnection(self.socket_path)

        try:
            connection.request("POST", ENDPOINT, json.dumps(request).encode(), self._headers())
            response = connection.getresponse()
            self.session_id = response.getheader("Mcp-Session-Id") or self.session_id

            if response.status == 202:  # noqa: PLR2004 - accepted: nothing to answer
                return

            if response.status >= 300:  # noqa: PLR2004
                body = response.read().decode(errors="replace").strip()
                self.output.emit_error(request, f"{self.name} answered HTTP {response.status}: {body[:500]}")
            elif "text/event-stream" in (response.getheader("Content-Type") or ""):
                for event in events(response):
                    self._relay(json.loads(event))
            else:
                self._relay(json.loads(response.read() or b"null"))
        except (OSError, http.client.HTTPException, ValueError) as error:
            self.output.emit_error(request, f"Could not reach {self.name} through odev: {error}")
        finally:
            connection.close()

    def _relay(self, payload) -> None:
        for message in payload if isinstance(payload, list) else [payload]:
            result = message.get("result") if isinstance(message, dict) else None
            if isinstance(result, dict) and "serverInfo" in result and isinstance(result.get("protocolVersion"), str):
                self.protocol_version = result["protocolVersion"]
        self.output.emit(payload)

    def close(self) -> None:
        """End the session on the server, if one was opened."""
        if not self.session_id:
            return
        connection = UnixHTTPConnection(self.socket_path, timeout=5)
        with contextlib.suppress(OSError, http.client.HTTPException):
            connection.request("DELETE", ENDPOINT, headers=self._headers())
            connection.getresponse().read()
        connection.close()

    def serve(self, stdin=None) -> int:
        """Relay stdin until it closes.

        ``initialize`` is waited for: the session id it returns goes with every later message. The
        others run at the same time, so that a long call does not hold back the next one.
        """
        threads: list[threading.Thread] = []

        for request in _requests(stdin or sys.stdin):
            if isinstance(request, dict) and request.get("method") == "initialize":
                self.send(request)
                continue
            thread = threading.Thread(target=self.send, args=(request,), daemon=True)
            thread.start()
            threads = [t for t in threads if t.is_alive()] + [thread]

        for thread in threads:
            thread.join(timeout=30)
        self.close()
        return 0


class ReadOnlyCommand:
    """Start a local server, and stand between the agent and its stdio with the read-only rule."""

    def __init__(self, name: str, command: list[str], output: Output | None = None) -> None:
        self.rule = ReadOnlyRule(name)
        self.command = command
        self.output = output or Output()
        self._asked: dict = {}
        self._closing = False

    def serve(self, stdin=None) -> int:
        try:
            process = subprocess.Popen(self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE)  # noqa: S603 - the user's own server
        except OSError as error:
            sys.stderr.write(f"Could not start {self.rule.name}: {error}\n")
            return 1

        reader = threading.Thread(target=self._read, args=(process,), daemon=True)
        reader.start()

        with contextlib.suppress(OSError):
            for request in _requests(stdin or sys.stdin):
                if (answer := self.rule.answer_instead(request)) is not None:
                    self.output.emit(answer)
                    continue
                self._note(request)
                process.stdin.write(json.dumps(request).encode() + b"\n")
                process.stdin.flush()

        self._closing = True
        with contextlib.suppress(OSError):
            process.stdin.close()
        try:
            code = process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            code = process.wait()
        reader.join(timeout=5)
        return code

    def _note(self, request) -> None:
        """Remember which answers the rule has to change."""
        for message in request if isinstance(request, list) else [request]:
            if message.get("method") in REWRITTEN and "id" in message:
                self._asked[json.dumps(message["id"])] = message["method"]

    def _read(self, process: subprocess.Popen) -> None:
        for line in process.stdout:
            try:
                payload = json.loads(line)
            except ValueError:
                continue  # Not a message: a server printing on its stdout would only confuse the agent.
            for message in payload if isinstance(payload, list) else [payload]:
                if isinstance(message, dict):
                    answers = "method" not in message and "id" in message
                    method = self._asked.pop(json.dumps(message["id"]), None) if answers else None
                    self.output.emit(self.rule.rewrite(message, method))
        if not self._closing:
            # Gone on its own, while this process still waits on stdin: the agent has to see it end.
            os._exit(process.wait() or 1)


def _requests(stream):
    for line in stream:
        if line.strip():
            with contextlib.suppress(ValueError):
                yield json.loads(line)


def main(argv: list[str]) -> int:
    """Entry point, see the module's documentation."""
    if len(argv) == 3 and argv[0] == "socket":  # noqa: PLR2004
        return SocketBridge(argv[1], argv[2]).serve()
    if len(argv) >= 3 and argv[0] == "read-only":  # noqa: PLR2004
        return ReadOnlyCommand(argv[1], argv[2:]).serve()
    sys.stderr.write("usage: mcp_bridge.py socket <name> <socket> | read-only <name> <command> [args...]\n")
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
