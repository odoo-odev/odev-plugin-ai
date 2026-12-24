"""What an MCP server may do: the key stays on the host, and read only means read only."""

import contextlib
import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from odev.plugins.odev_plugin_ai.common.agent import AgentCLI
from odev.plugins.odev_plugin_ai.common.mcp_proxy import GuardedServers


KEY = "made-up-key-0123456789"  # gitleaks:allow

TOOLS = [
    {"name": "search", "annotations": {"readOnlyHint": True}},
    {"name": "create", "annotations": {"readOnlyHint": False}},
    {"name": "unmarked"},
]

LOCAL_SERVER = """
import json, sys
tools = json.loads(sys.argv[1])
print("starting up")
for line in sys.stdin:
    m = json.loads(line)
    if "id" not in m:
        continue
    result = {"tools": tools} if m["method"] == "tools/list" else {"called": m.get("params", {}).get("name")}
    print(json.dumps({"jsonrpc": "2.0", "id": m["id"], "result": result}), flush=True)
"""


class FakeServer(BaseHTTPRequestHandler):
    """An MCP server answering ``tools/list`` as a stream it leaves open, like some do."""

    requests: list = []
    status = 200

    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.requests.append(SimpleNamespace(path=self.path, headers=self.headers, body=body))

        if self.status != 200:  # noqa: PLR2004
            self.send_response(self.status)
            self.send_header("Location", "https://elsewhere.example.com/")
            self.end_headers()
            return
        if "id" not in body:
            self.send_response(202)
            self.end_headers()
            return
        if body["method"] == "tools/list":
            answer = json.dumps({"jsonrpc": "2.0", "id": body["id"], "result": {"tools": TOOLS}})
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(f"event: message\ndata: {answer}\n\n".encode())
            self.wfile.flush()
            self.server.done.wait(20)
            return

        result = (
            {
                "protocolVersion": "2025-06-18",
                "serverInfo": {"name": "fake", "version": "1"},
                "capabilities": {"tools": {}},
                "instructions": "Be kind.",
            }
            if body["method"] == "initialize"
            else {"called": body["params"]["name"]}
        )
        data = json.dumps({"jsonrpc": "2.0", "id": body["id"], "result": result}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Mcp-Session-Id", "session-1")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


@pytest.fixture
def remote(monkeypatch):
    monkeypatch.setattr(FakeServer, "requests", [])
    monkeypatch.setattr(FakeServer, "status", 200)
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeServer)
    server.daemon_threads = True
    server.done = threading.Event()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}/mcp?db=demo"
    yield {"type": "http", "url": url, "headers": {"Authorization": f"Bearer {KEY}"}}
    server.done.set()
    server.shutdown()
    server.server_close()


@contextlib.contextmanager
def guarded(server, name="odoo"):
    servers = GuardedServers({name: server})
    try:
        yield servers
    finally:
        servers.stop()


class Agent:
    """Talks to a server as an agent does, one request at a time."""

    def __init__(self, config):
        command = [sys.executable, *config["args"]]
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)  # noqa: S603

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.process.stdin.close()
        self.process.wait(timeout=10)
        self.process.stdout.close()

    def ask(self, payload):
        self.process.stdin.write(json.dumps(payload) + "\n")
        self.process.stdin.flush()
        return json.loads(self.process.stdout.readline())

    def request(self, method, **params):
        return self.ask({"jsonrpc": "2.0", "id": 1, "method": method, "params": params})


def tools_of(agent):
    return [tool["name"] for tool in agent.request("tools/list")["result"]["tools"]]


def test_read_only_lists_and_runs_only_the_reads(remote):
    with guarded({**remote, "access": "read"}) as servers, Agent(servers.servers["odoo"]) as agent:
        instructions = agent.request("initialize")["result"]["instructions"]
        assert instructions.startswith("Be kind.") and "read only" in instructions
        assert tools_of(agent) == ["search"]
        assert agent.request("tools/call", name="search")["result"] == {"called": "search"}
        for name in ("create", "unmarked", "unheard_of", None):
            assert agent.request("tools/call", name=name)["result"]["isError"]

    called = [r.body["params"]["name"] for r in FakeServer.requests if r.body["method"] == "tools/call"]
    assert called == ["search"]


def test_a_write_hidden_in_a_batch_is_refused(remote):
    call = {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "create"}}
    with guarded({**remote, "access": "read"}) as servers, Agent(servers.servers["odoo"]) as agent:
        tools_of(agent)
        sent = len(FakeServer.requests)
        agent.ask([{"jsonrpc": "2.0", "id": 1, "method": "ping"}, call])
        assert len(FakeServer.requests) == sent


def test_write_runs_every_tool_and_keeps_the_key_out(remote):
    with guarded({**remote, "access": "write"}) as servers, Agent(servers.servers["odoo"]) as agent:
        assert KEY not in json.dumps(servers.servers)
        assert all(KEY not in f.read_text() for f in servers.directory.glob("*.py"))
        assert agent.request("tools/call", name="create")["result"] == {"called": "create"}
        directory = servers.directory

    assert FakeServer.requests[0].headers["Authorization"] == f"Bearer {KEY}"
    assert FakeServer.requests[0].path == "/mcp?db=demo"
    assert not directory.exists()


@pytest.mark.parametrize(("status", "said"), [(401, "refused the key"), (307, "moved to")])
def test_problems_are_explained(remote, monkeypatch, status, said):
    monkeypatch.setattr(FakeServer, "status", status)
    with guarded({**remote, "access": "read"}) as servers, Agent(servers.servers["odoo"]) as agent:
        assert said in agent.request("initialize")["error"]["message"]


def test_read_only_local_server():
    server = {"command": sys.executable, "args": ["-c", LOCAL_SERVER, json.dumps(TOOLS)], "access": "read"}
    with guarded(server) as servers, Agent(servers.servers["odoo"]) as agent:
        assert tools_of(agent) == ["search"]
        assert agent.request("tools/call", name="search")["result"] == {"called": "search"}
        assert agent.request("tools/call", name="create")["result"]["isError"]


def test_a_local_server_that_stops_ends_the_bridge():
    with guarded({"command": sys.executable, "args": ["-c", "pass"], "access": "read"}) as servers:
        agent = Agent(servers.servers["odoo"])
        assert agent.process.wait(timeout=10) != 0
        agent.process.stdin.close()
        agent.process.stdout.close()


def test_an_unknown_access_reads_only(remote):
    with guarded({**remote, "access": "readwrite"}) as servers, Agent(servers.servers["odoo"]) as agent:
        assert tools_of(agent) == ["search"]


@pytest.mark.parametrize(
    "server",
    [
        {"url": "https://example.com/mcp", "headers": {"Authorization": "x"}},  # written before `access`
        {"url": "https://example.com/mcp", "access": "write"},  # signed in to from a browser
        {"command": "uvx", "args": ["odoo-mcp"], "access": "write"},
    ],
)
def test_handed_over_as_it_is_without_the_setting(server):
    with guarded(server) as servers:
        assert servers.servers["odoo"] == {k: v for k, v in server.items() if k != "access"}
        assert servers.directory is None


@pytest.mark.parametrize("server", [{"type": "sse", "url": "https://example.com/sse"}, {"url": "ftp://example.com"}])
def test_a_limit_that_cannot_be_applied_leaves_the_server_out(server):
    with guarded({**server, "access": "read"}) as servers:
        assert servers.servers == {}


def test_a_run_mounts_the_sockets_until_it_ends(remote):
    binds = []
    with contextlib.ExitStack() as stop:
        servers = AgentCLI._guard_mcp_servers({"odoo": {**remote, "access": "read"}}, binds, stop)
        ((source, target, read_only, primary),) = binds
        assert source == target and read_only and not primary
        assert (source / "0.sock").is_socket()
        assert "access" not in servers["odoo"]
    assert not source.exists()
