"""The sandbox network proxy: which hosts pass, and GitHub answers read to their end."""

import base64
import json
import os
import shutil
import socket
import subprocess
import tempfile
import threading
import time
from pathlib import Path

import pytest

from odev.plugins.odev_plugin_ai.common import netproxy
from odev.plugins.odev_plugin_ai.common.netproxy import NetPolicy, _relay_response


@pytest.fixture
def runtime_dir(monkeypatch: pytest.MonkeyPatch):
    """A short XDG_RUNTIME_DIR: a Unix socket path is limited to about a hundred bytes."""
    path = Path(tempfile.mkdtemp(prefix="odev-t-", dir="/tmp"))
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(path))
    yield path
    shutil.rmtree(path, ignore_errors=True)


def test_policy_allows_patterns_and_asks_for_the_rest() -> None:
    policy = NetPolicy(allow=["pypi.org", "*.odoo.com"], deny=["evil.odoo.com"])

    assert policy.decide("pypi.org") == "allow"
    assert policy.decide("www.odoo.com") == "allow"
    assert policy.decide("WWW.ODOO.COM.") == "allow"
    assert policy.decide("evil.odoo.com") == "deny"
    assert policy.decide("example.com") == "ask"


def test_policy_never_matches_an_address_with_a_pattern() -> None:
    """`*` would let every address through, and an address bypasses the names allowed."""
    assert NetPolicy(allow=["*"]).decide("93.184.216.34") == "ask"


def test_policy_remembers_answers(monkeypatch: pytest.MonkeyPatch) -> None:
    now = [1000.0]
    monkeypatch.setattr(netproxy.time, "monotonic", lambda: now[0])
    policy = NetPolicy(allow=[])

    policy.record("once.example", "once")
    policy.record("session.example", "session")
    policy.record("no.example", "deny")
    assert policy.decide("once.example") == "allow"
    assert policy.decide("session.example") == "allow"
    assert policy.decide("no.example") == "deny"

    now[0] += netproxy.ONCE_SECONDS + 1
    assert policy.decide("once.example") == "ask"
    assert policy.decide("session.example") == "allow"
    assert policy.decide("no.example") == "ask"


def test_listening_ports_reads_the_tcp_tables(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    header = "  sl  local_address rem_address   st tx_queue rx_queue\n"
    tables = {
        "tcp": header
        + "   0: 0100007F:1F85 00000000:0000 0A 0\n"  # 127.0.0.1:8069 listening
        + "   1: 0100007F:1F85 0100007F:A000 01 0\n"  # an established connection
        + "   2: 0100007F:93D7 00000000:0000 0A 0\n",  # 127.0.0.1:37847 ephemeral IPC (ignored)
        "tcp6": header + "   0: 00000000000000000000000000000000:1F88 00000000:0000 0A 0\n",  # [::]:8072
    }
    real_path = Path

    def fake_path(value: str) -> Path:
        if value.startswith("/proc/42/net/"):
            target = tmp_path / value.rsplit("/", 1)[1]
            target.write_text(tables[target.name])
            return target
        return real_path(value)

    monkeypatch.setattr(netproxy, "Path", fake_path)
    assert netproxy.listening_ports(42) == {8069, 8072}


@pytest.mark.parametrize(
    ("answer", "body"),
    [
        (b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nhello", b"hello"),
        (b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n3\r\nhel\r\n2\r\nlo\r\n0\r\n\r\n", b"lo\r\n0"),
        (b"HTTP/1.1 100 Continue\r\n\r\nHTTP/1.1 204 No Content\r\n\r\n", b"204"),
    ],
)
def test_relay_response_stops_at_the_end_of_the_answer(answer: bytes, body: bytes) -> None:
    """GitHub may keep the connection open: the answer is framed, never read to EOF."""
    upstream, github = socket.socketpair()
    client, user = socket.socketpair()
    github.sendall(answer)  # and never closes

    done = threading.Event()
    threading.Thread(
        target=lambda: (_relay_response(upstream, client, head_only=False), done.set()), daemon=True
    ).start()

    assert done.wait(5), "the relay waited for GitHub to close"
    client.close()
    received = b"".join(iter(lambda: user.recv(65536), b""))
    assert body in received
    assert b"Connection: close" in received
    for sock in (upstream, github, user):
        sock.close()


def test_session_announces_itself_and_asks_odesk(runtime_dir: Path) -> None:
    """A host outside the allowed ones is asked about on the approval socket, then let through."""
    always: list[str] = []
    session = netproxy.NetSession(
        profile="perso", allow=[], deny=[], github_token=None, cwd="/w", on_always=always.append
    )
    try:
        files = list((runtime_dir / "odev-ai-net").glob("*.json"))
        assert len(files) == 1
        described = json.loads(files[0].read_text())
        assert described["profile"] == "perso"
        assert "GH_TOKEN" not in session.env()

        odesk = socket.socket(socket.AF_UNIX)
        odesk.connect(described["approve"])
        lines = odesk.makefile("r")
        assert json.loads(lines.readline())["type"] == "hello"

        result: list[tuple[bool, str]] = []
        asking = threading.Thread(target=lambda: result.append(session._authorize("new.example", 443)))
        asking.start()
        ask = json.loads(lines.readline())
        assert ask == {"type": "ask", "id": ask["id"], "host": "new.example", "port": 443}
        odesk.sendall((json.dumps({"type": "answer", "id": ask["id"], "decision": "always"}) + "\n").encode())
        asking.join(5)

        assert result[0][0] is True
        assert always == ["new.example"]
        assert session.policy.decide("new.example") == "allow"
        odesk.close()
    finally:
        session.stop()
    assert not list((runtime_dir / "odev-ai-net").glob("*.json"))


def test_nobody_to_ask_means_refused(runtime_dir: Path) -> None:
    session = netproxy.NetSession(
        profile="", allow=[], deny=[], github_token=None, cwd="/w", on_always=print, interactive=False
    )
    try:
        allowed, why = session._authorize("new.example", 443)
    finally:
        session.stop()
    assert not allowed
    assert "no approval client" in why
    assert session.blocked == {"new.example": 1}


def test_local_prompter_is_used_when_no_socket_client_is_connected(runtime_dir: Path) -> None:
    """Without Odesk or `odev ai-net`, the local prompter (tmux / notify-send) answers."""
    seen: list[tuple[str, int, str]] = []
    always: list[str] = []

    def fake_prompter(host: str, port: int, profile: str, _timeout: float) -> str:
        seen.append((host, port, profile))
        return "always"

    session = netproxy.NetSession(
        profile="work",
        allow=[],
        deny=[],
        github_token=None,
        cwd="/w",
        on_always=always.append,
        prompter=fake_prompter,
    )
    try:
        allowed, _why = session._authorize("docs.example", 443)
        assert allowed is True
        assert seen == [("docs.example", 443, "work")]
        assert always == ["docs.example"]
        assert session.policy.decide("docs.example") == "allow"
    finally:
        session.stop()


def test_audit_mode_allows_and_records_unlisted_hosts(runtime_dir: Path) -> None:
    session = netproxy.NetSession(
        profile="",
        allow=["allowed.example"],
        deny=["blocked.example"],
        github_token=None,
        cwd="/w",
        on_always=print,
        audit=True,
        interactive=False,
    )
    try:
        assert session._authorize("allowed.example", 443)[0] is True
        assert session._authorize("extra.example", 443)[0] is True
        assert session._authorize("extra.example", 443)[0] is True
        assert session._authorize("blocked.example", 443)[0] is False
        assert session.audited == {"extra.example": 2}
        assert session.blocked == {"blocked.example": 1}
    finally:
        session.stop()


def test_grant_host_and_discover_sessions(runtime_dir: Path) -> None:
    always: list[str] = []
    session = netproxy.NetSession(
        profile="perso",
        allow=[],
        deny=[],
        github_token=None,
        cwd="/w",
        on_always=always.append,
        interactive=False,
    )
    try:
        sessions = netproxy.discover_sessions()
        assert len(sessions) == 1
        assert sessions[0]["id"] == session.id

        assert netproxy.grant_host("api.example", "session") == 1
        assert session.policy.decide("api.example") == "allow"

        assert netproxy.grant_host("perm.example", "always") == 1
        assert always == ["perm.example"]
        assert session.policy.decide("perm.example") == "allow"
    finally:
        session.stop()
    assert netproxy.discover_sessions() == []


def test_detect_local_prompter_precedence(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TMUX", raising=False)
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    monkeypatch.setattr(netproxy.sys, "platform", "linux")
    assert netproxy.detect_local_prompter() is None

    monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-0")
    monkeypatch.setattr(netproxy, "_notify_send_supports_actions", lambda: True)
    assert netproxy.detect_local_prompter() is netproxy._prompt_notify_send

    monkeypatch.setenv("TMUX", "tmux-session,123,0")
    monkeypatch.setattr(netproxy.shutil, "which", lambda name: f"/usr/bin/{name}" if name == "tmux" else None)
    assert netproxy.detect_local_prompter() is netproxy._prompt_tmux


def test_history_events_and_revoke(runtime_dir: Path) -> None:
    removed: list[str] = []
    session = netproxy.NetSession(
        profile="perso",
        allow=["allowed.example"],
        deny=[],
        github_token=None,
        cwd="/w",
        on_always=print,
        on_remove_always=removed.append,
        interactive=False,
    )
    try:
        assert session._authorize("allowed.example", 443)[0] is True
        assert session._authorize("blocked.example", 443)[0] is False
        assert [e["kind"] for e in session.history] == ["allow", "deny"]

        sock = socket.socket(socket.AF_UNIX)
        sock.connect(str(session.host_dir / "approve.sock"))
        lines = sock.makefile("r")
        hello = json.loads(lines.readline())
        assert hello["type"] == "hello"
        assert [e["host"] for e in hello["history"]] == ["allowed.example", "blocked.example"]
        assert hello["allow"] == ["allowed.example"]

        sock.sendall((json.dumps({"type": "revoke", "host": "allowed.example"}) + "\n").encode())
        seen_types: set[str] = set()
        for _ in range(2):
            seen_types.add(json.loads(lines.readline())["type"])
        assert seen_types == {"rules", "revoked"}
        assert removed == ["allowed.example"]
        assert session.policy.decide("allowed.example") == "ask"
        sock.close()
    finally:
        session.stop()


@pytest.mark.parametrize(
    ("host", "target", "expected"),
    [
        ("api.github.com", "/repos/odoo-ps/my-project/pulls?state=open", "odoo-ps"),
        ("api.github.com", "/orgs/Odoo/repos", "odoo"),
        ("api.github.com", "/user", None),
        ("api.github.com", "/graphql", None),
        ("github.com", "/odoo-ps/my-project.git/info/refs?service=git-upload-pack", "odoo-ps"),
        ("github.com", "/orgs/odoo/teams", "odoo"),
        ("github.com", "/settings/tokens", None),
        ("uploads.github.com", "/repos/crupuk/demo/releases/1/assets", "crupuk"),
    ],
)
def test_github_org_from_request(host: str, target: str, expected: str | None) -> None:
    assert netproxy.github_org_from_request(host, target) == expected


def test_detect_github_org_from_repo_path(tmp_path: Path) -> None:
    repo = tmp_path / "odoo-ps" / "client-a"
    repo.mkdir(parents=True)
    assert netproxy.detect_github_org(repo, repo_path=tmp_path) == "odoo-ps"


def test_tune_tcp_sets_nodelay_and_fast_keepalive() -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        netproxy._tune_tcp(sock)
        assert sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY) != 0
        assert sock.getsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE) != 0
        if hasattr(socket, "TCP_KEEPIDLE"):
            assert sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPIDLE) == netproxy.TCP_KEEPIDLE_SECONDS


def test_connect_upstream_falls_back_to_secondary_family(monkeypatch: pytest.MonkeyPatch) -> None:
    with socket.create_server(("127.0.0.1", 0)) as server:
        port = server.getsockname()[1]
        # Reserve an unused port on IPv6 loopback (or fail immediately) as primary, live IPv4 as secondary.
        fake_infos = [
            (socket.AF_INET6, socket.SOCK_STREAM, 0, "", ("::1", 1, 0, 0)),
            (socket.AF_INET, socket.SOCK_STREAM, 0, "", ("127.0.0.1", port)),
        ]
        monkeypatch.setattr(netproxy.socket, "getaddrinfo", lambda *_a, **_kw: fake_infos)
        # A `.localhost` name: any other name resolving to the loopback is refused (see below).
        conn = netproxy._connect_upstream("dual.localhost", port, timeout=3.0)
        try:
            assert conn.family == socket.AF_INET
            peer, _ = server.accept()
            peer.close()
        finally:
            conn.close()


def test_connect_upstream_refuses_a_name_resolving_to_the_host(monkeypatch: pytest.MonkeyPatch) -> None:
    """An allowed name pointing at 127.0.0.1 or the cloud metadata address must not reach the host's services."""
    for address in ("127.0.0.1", "169.254.169.254", "0.0.0.0", "::1"):  # noqa: S104 - an address refused, not bound
        family = socket.AF_INET6 if ":" in address else socket.AF_INET
        infos = [(family, socket.SOCK_STREAM, 0, "", (address, 443))]
        monkeypatch.setattr(netproxy.socket, "getaddrinfo", lambda *_a, _i=infos, **_kw: _i)
        with pytest.raises(OSError, match="no outside address"):
            netproxy._connect_upstream("rebind.example", 443, timeout=1.0)


@pytest.mark.parametrize(
    ("host", "valid"),
    [
        ("api.github.com", True),
        ("my_host-1.example", True),
        ("10.0.0.1", True),
        ("::1", True),
        ("evil\x1b]0;x\x07.com", False),
        ('a" & do shell script "id', False),
        ("a\r\nX-Injected: 1", False),
        ("[odev] Allow?", False),
        ("", False),
        ("a" * 254, False),
    ],
)
def test_only_plain_host_names_reach_a_prompt(host: str, valid: bool) -> None:
    assert netproxy.valid_host(host) is valid


def test_macos_prompt_passes_the_host_as_an_argument(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[list[str]] = []
    monkeypatch.setattr(netproxy.shutil, "which", lambda _name: "/usr/bin/osascript")
    monkeypatch.setattr(
        netproxy.subprocess,
        "run",
        lambda argv, **_kw: seen.append(argv) or subprocess.CompletedProcess(argv, 0, stdout="", stderr=""),
    )
    netproxy._prompt_osascript('x" & do shell script "id', 443, "perso", 5)
    script, text = seen[0][2], seen[0][3]
    assert "do shell script" not in script
    assert text.startswith('odev ai (perso) wants to connect to x"')


def test_connect_error_returns_502_and_records_error_event(runtime_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    session = netproxy.NetSession(
        profile="perso",
        allow=["unreachable.example"],
        deny=[],
        github_token=None,
        cwd="/w",
        on_always=print,
        interactive=False,
    )
    try:
        monkeypatch.setattr(netproxy, "_connect_upstream", lambda *_a, **_kw: (_ for _ in ()).throw(TimeoutError("x")))
        client, peer = socket.socketpair()
        try:
            peer.sendall(b"CONNECT unreachable.example:443 HTTP/1.1\r\nHost: unreachable.example:443\r\n\r\n")
            session._handle(client)
            resp = peer.recv(4096)
            assert resp.startswith(b"HTTP/1.1 502 Bad Gateway")
            assert any(e["kind"] == "error" and e["host"] == "unreachable.example" for e in session.history)
        finally:
            peer.close()
    finally:
        session.stop()


def _basic(user: str, password: str) -> str:
    return "Basic " + base64.b64encode(f"{user}:{password}".encode()).decode()


@pytest.mark.parametrize(
    ("host", "sent", "expected"),
    [
        # The placeholder, as gh, other API clients and git send it, becomes the token.
        ("api.github.com", "token odev-proxied", "Bearer secret"),
        ("api.github.com", "Bearer odev-proxied", "Bearer secret"),
        ("github.com", _basic("x-access-token", "odev-proxied"), _basic("x-access-token", "secret")),
        # A token of the client's own (Copilot's login) is kept, never replaced by odev's.
        ("api.github.com", "token gho_own", "token gho_own"),
        ("github.com", _basic("me", "gho_own"), _basic("me", "gho_own")),
        # Nothing sent, nothing added: odev's token only goes where the placeholder asked for it.
        ("api.github.com", None, None),
    ],
)
def test_only_the_placeholder_is_swapped_for_the_token(host: str, sent: str | None, expected: str | None) -> None:
    assert netproxy._github_request_authorization(host, sent, "secret") == expected


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        # gh pr create -R odoo-odev/odev: the repository by owner and name, in the variables.
        (
            b'{"query":"query RepositoryInfo($owner: String!, $name: String!) {...}",'
            b'"variables":{"owner":"Odoo-Odev","name":"odev"}}',
            "odoo-odev",
        ),
        (b'{"query":"{ repository(owner: \\"odoo-ps\\", name: \\"x\\") { id } }"}', "odoo-ps"),
        # A mutation naming the repository by its node id, a viewer query, or no JSON: nothing.
        (b'{"query":"mutation CreatePR {...}","variables":{"input":{"repositoryId":"R_kgDO"}}}', None),
        (b'{"query":"{ viewer { login } }"}', None),
        # Several owners: none of them, or the others would get the first one's token.
        (
            b'{"query":"{ a: repository(owner: \\"odoo-ps\\", name: \\"x\\") { id } }","variables":{"owner":"odoo"}}',
            None,
        ),
        (b'{"variables":{"input":{"owner":"Odoo"}}}', "odoo"),
        (b"not json", None),
        (b"[1]", None),
    ],
)
def test_github_org_from_graphql(body: bytes, expected: str | None) -> None:
    assert netproxy.github_org_from_graphql(body) == expected


def test_a_request_without_an_org_gets_the_last_one_seen(runtime_dir: Path) -> None:
    """Gh pr create asks the repository by owner, then creates the pull request by node id only."""
    session = _github_session()
    try:
        assert session._request_org("api.github.com", "/user", None) == (None, True)
        owner = b'{"variables":{"owner":"odoo-odev","name":"odev"}}'
        assert session._request_org("api.github.com", "/graphql", owner) == ("odoo-odev", True)
        assert session._request_org("api.github.com", "/graphql", b'{"variables":{"input":{}}}') == ("odoo-odev", True)
        assert session._request_org("api.github.com", "/repos/odoo-ps/x/pulls", None) == ("odoo-ps", True)
        assert session._request_org("api.github.com", "/user", None) == ("odoo-ps", True)
    finally:
        session.stop()


def _org_tokens_session(answer: str | None, asked: list[str]) -> netproxy.NetSession:
    """A session in odoo-ps's folder, with a token of its own for the odoo organisation."""
    tokens = {"odoo-ps": "ps-token", "odoo": "odoo-token"}

    def prompter(host: str, _port: int, _profile: str, _timeout: float) -> str:
        asked.append(host)
        return answer or "deny"

    return netproxy.NetSession(
        profile="",
        allow=[],
        deny=[],
        github_token="ps-token",  # noqa: S106 - a test token
        github_token_for_org=lambda org: tokens.get(org or "odoo-ps", "ps-token"),
        github_home_org="odoo-ps",
        cwd="/w",
        on_always=print,
        interactive=answer is not None,
        prompter=prompter if answer else None,
    )


def test_another_organisations_token_is_asked_about_once(runtime_dir: Path) -> None:
    asked: list[str] = []
    session = _org_tokens_session("session", asked)
    try:
        assert session._request_org("api.github.com", "/repos/odoo-ps/x/pulls", None) == ("odoo-ps", True)
        assert session._request_org("api.github.com", "/repos/someone/x", None) == ("someone", True)
        assert asked == []
        assert session._request_org("api.github.com", "/repos/odoo/odoo/pulls", None) == ("odoo", True)
        assert session._request_org("api.github.com", "/repos/odoo/enterprise", None) == ("odoo", True)
        assert asked == ["github.com/odoo"]
    finally:
        session.stop()


def test_a_refused_organisation_is_not_the_last_one_seen(runtime_dir: Path) -> None:
    """Refused, its token must not come back with the next request that names no organisation."""
    asked: list[str] = []
    session = _org_tokens_session("deny", asked)
    try:
        session._request_org("api.github.com", "/repos/odoo-ps/x", None)
        assert session._request_org("api.github.com", "/repos/odoo/odoo", None) == ("odoo", False)
        assert session._request_org("api.github.com", "/graphql", b'{"variables":{"input":{}}}') == ("odoo-ps", True)
    finally:
        session.stop()


def test_another_organisations_token_is_refused_with_nobody_to_ask(runtime_dir: Path) -> None:
    session = _org_tokens_session(None, [])
    try:
        assert session._request_org("api.github.com", "/repos/odoo/odoo", None) == ("odoo", False)
    finally:
        session.stop()


@pytest.mark.parametrize(
    ("target", "expected"),
    [
        ("/repos/odoo-ps/x/pulls?state=open", False),
        ("/repos/odoo-ps/../odoo/odoo", True),
        ("/repos/odoo-ps/%2e%2e/odoo/odoo", True),
        ("/repos/odoo-ps%2Fx/../odoo", True),
        ("/repos/./odoo/odoo", True),
        ("/repos/odoo-ps\\x", True),
        ("/search/code?q=a/../b", False),
    ],
)
def test_github_path_is_ambiguous(target: str, expected: bool) -> None:
    assert netproxy.github_path_is_ambiguous(target) is expected


class _FakeSock:
    def __init__(self, chunks: list[bytes]):
        self.chunks = chunks

    def recv(self, _size: int) -> bytes:
        return self.chunks.pop(0) if self.chunks else b""


def test_graphql_body_is_read_whole_and_the_rest_kept() -> None:
    reader = netproxy._Reader(_FakeSock([b"cdef", b"gh"]), b"ab")
    assert netproxy._read_graphql_body(reader, {"content-length": "6"}) == b"abcdef"
    assert reader.buffer == b""
    assert reader.sock.chunks == [b"gh"]


@pytest.mark.parametrize(
    "fields",
    [{"transfer-encoding": "chunked"}, {}, {"content-length": "0"}, {"content-length": str(2 << 20)}],
)
def test_graphql_body_not_read_when_unframed_or_too_big(fields: dict[str, str]) -> None:
    reader = netproxy._Reader(_FakeSock([b"x"]), b"ab")
    assert netproxy._read_graphql_body(reader, fields) is None
    assert reader.buffer == b"ab"


def test_placeholder_without_a_token_for_the_org_goes_anonymous() -> None:
    assert netproxy._github_request_authorization("api.github.com", "token odev-proxied", None) is None


@pytest.mark.parametrize("value", ["Basic !!not-base64", "Digest odev-proxied", "odev-proxied"])
def test_malformed_headers_are_not_taken_for_the_placeholder(value: str) -> None:
    assert not netproxy._carries_placeholder(value)


FAKE_TOKEN = "secret"  # noqa: S105 - a test value, never sent anywhere


def _github_session() -> netproxy.NetSession:
    return netproxy.NetSession(
        profile="perso", allow=[], deny=[], github_token=FAKE_TOKEN, cwd="/w", on_always=print, interactive=False
    )


def test_agents_get_the_placeholder_in_their_environment(runtime_dir: Path) -> None:
    session = _github_session()
    try:
        env = session.env()
        assert env["GH_TOKEN"] == env["GITHUB_TOKEN"] == netproxy.PLACEHOLDER_TOKEN
        assert "GH_CONFIG_DIR" not in env
        assert "secret" not in json.dumps(env)
    finally:
        session.stop()


def test_an_agent_with_its_own_login_gets_the_placeholder_for_gh_only(runtime_dir: Path) -> None:
    """Copilot reads GH_TOKEN as its login: the placeholder goes to a gh config of its own."""
    session = _github_session()
    try:
        env = session.env(export_github_token=False)
        assert "GH_TOKEN" not in env
        assert "GITHUB_TOKEN" not in env
        gh_dir = Path(env["GH_CONFIG_DIR"])
        assert gh_dir.parent == session.shared_dir
        assert "oauth_token: odev-proxied" in (gh_dir / "hosts.yml").read_text()
        assert (gh_dir / "config.yml").read_text() == 'version: "1"\n'
        assert "password=odev-proxied" in env["GIT_CONFIG_VALUE_0"]
        assert "secret" not in json.dumps(env)
    finally:
        session.stop()


def test_ports_file_is_not_written_through_a_symlink(runtime_dir: Path, tmp_path: Path) -> None:
    """The sandbox can write in the shared folder: a link it puts there must not make the host write elsewhere."""
    victim = tmp_path / "bashrc"
    victim.write_text("kept\n")
    session = netproxy.NetSession(profile="", allow=[], deny=[], github_token=None, cwd="/w", on_always=print)
    try:
        session.ports_file.symlink_to(victim)
        session._ports_changed({8000: 8000})

        assert victim.read_text() == "kept\n"
        assert not session.ports_file.is_symlink()
        assert json.loads(session.ports_file.read_text()) == {"8000": 8000}
        assert [p.name for p in session.ports_file.parent.glob(".ports.json.*")] == []
    finally:
        session.stop()


def test_accept_goes_on_after_a_failed_accept(monkeypatch: pytest.MonkeyPatch) -> None:
    """A failed accept (too many open files) must not leave the agent without a network."""
    monkeypatch.setattr(netproxy, "ACCEPT_RETRY_SECONDS", 0)
    calls: list[int] = []
    served: list[str] = []
    done = threading.Event()

    class FlakyServer:
        def accept(self):
            calls.append(1)
            if len(calls) == 1:
                raise OSError(24, "Too many open files")
            if len(calls) == 2:  # noqa: PLR2004 - the second call succeeds
                return "client", None
            self.closed = True
            raise OSError(9, "closed")

        def fileno(self) -> int:
            return -1 if getattr(self, "closed", False) else 3

    def handle(client: str) -> None:
        served.append(client)
        done.set()

    netproxy._accept_forever(FlakyServer(), handle)  # type: ignore[arg-type]
    assert done.wait(5)
    assert served == ["client"]


def test_session_files_are_kept_fresh(runtime_dir: Path) -> None:
    """The temporary-files cleanup goes by date: a long run touches its socket now and then."""
    import os  # noqa: PLC0415

    session = netproxy.NetSession(profile="", allow=[], deny=[], github_token=None, cwd="/w", on_always=print)
    try:
        old = 1_000_000_000
        os.utime(session.out_sock, (old, old))
        os.utime(session.shared_dir, (old, old))
        session.touch()
        assert session.out_sock.stat().st_mtime > old
        assert session.shared_dir.stat().st_mtime > old
    finally:
        session.stop()


def test_runtime_root_of_another_user_is_refused(runtime_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """In a shared /tmp, a root someone else made first must neither be used nor read."""
    root = runtime_dir / "odev-ai-net"
    root.mkdir(mode=0o777)
    root.chmod(0o777)
    (root / "fake.json").write_text(json.dumps({"approve": str(root / "fake.json"), "pid": os.getpid()}))
    other_user = os.getuid() + 1
    monkeypatch.setattr(netproxy.os, "getuid", lambda: other_user)

    with pytest.raises(PermissionError):
        netproxy.NetSession(profile="", allow=[], deny=[], github_token=None, cwd="/w", on_always=print)
    assert netproxy.discover_sessions() == []


def test_runtime_root_open_to_others_is_closed(runtime_dir: Path) -> None:
    root = runtime_dir / "odev-ai-net"
    root.mkdir()
    root.chmod(0o777)
    session = netproxy.NetSession(profile="", allow=[], deny=[], github_token=None, cwd="/w", on_always=print)
    try:
        assert not root.stat().st_mode & 0o077
        assert [s["id"] for s in netproxy.discover_sessions()] == [session.id]
    finally:
        session.stop()


def test_a_client_that_stops_reading_is_dropped_without_blocking_the_others(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every connection notifies the clients: one that never reads must not freeze the sandbox's network."""
    monkeypatch.setattr(netproxy, "SEND_TIMEOUT", 0.2)
    path = Path(tempfile.mkdtemp(prefix="odev-t-", dir="/tmp")) / "approve.sock"
    hub = netproxy.ApprovalHub(path, hello=dict)
    stuck = socket.socket(socket.AF_UNIX)
    try:
        stuck.connect(str(path))
        stuck.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
        deadline = time.monotonic() + 5
        while not hub.clients and time.monotonic() < deadline:
            time.sleep(0.01)

        started = time.monotonic()
        for _ in range(50):
            hub.notify({"type": "event", "host": "x" * 65536})
        assert time.monotonic() - started < 3  # noqa: PLR2004 - well under one timeout per message
        assert hub.clients == []

        other = socket.socket(socket.AF_UNIX)
        other.settimeout(5)
        other.connect(str(path))
        assert json.loads(other.makefile("r").readline())["type"] == "hello"
        other.close()
    finally:
        stuck.close()
        hub.close()
        shutil.rmtree(path.parent, ignore_errors=True)


def test_a_client_that_stops_reading_is_dropped_where_msg_dontwait_is_ignored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MacOS ignores MSG_DONTWAIT on a blocking Unix socket: a send must still give up."""
    monkeypatch.setattr(netproxy, "SEND_TIMEOUT", 0.2)
    monkeypatch.setattr(netproxy.socket, "MSG_DONTWAIT", 0)
    path = Path(tempfile.mkdtemp(prefix="odev-t-", dir="/tmp")) / "approve.sock"
    hub = netproxy.ApprovalHub(path, hello=dict)
    stuck = socket.socket(socket.AF_UNIX)
    try:
        stuck.connect(str(path))
        deadline = time.monotonic() + 5
        while not hub.clients and time.monotonic() < deadline:
            time.sleep(0.01)

        sender = threading.Thread(
            target=lambda: [hub.notify({"type": "event", "host": "x" * 65536}) for _ in range(50)], daemon=True
        )
        sender.start()
        sender.join(5)
        assert not sender.is_alive()
        assert hub.clients == []
    finally:
        stuck.close()
        hub.close()
        shutil.rmtree(path.parent, ignore_errors=True)


def test_ports_are_published_and_none_after_stop(tmp_path: Path) -> None:
    probe = socket.create_server(("127.0.0.1", 0))
    port = probe.getsockname()[1]
    probe.close()
    publisher = netproxy.PortPublisher(tmp_path / "info.json", tmp_path / "in.sock", set(), lambda _: None)

    assert publisher._sync({port}) is True
    assert list(publisher.mapping) == [port]
    publisher.stop()

    assert publisher.mapping == {}
    assert publisher._sync({port}) is False
    assert publisher.mapping == {}


def test_a_restarted_service_keeps_its_port(tmp_path: Path) -> None:
    probe = socket.create_server(("127.0.0.1", 0))
    port = probe.getsockname()[1]
    probe.close()
    publisher = netproxy.PortPublisher(tmp_path / "info.json", tmp_path / "in.sock", set(), lambda _: None)

    for _ in range(3):
        publisher._sync({port})
        assert publisher.mapping == {port: port}
        time.sleep(0.05)  # the thread is blocked in accept() when the service stops
        publisher._sync(set())
        assert publisher.mapping == {}
    publisher.stop()


def test_github_tunnel_refuses_data_sent_with_the_connect(runtime_dir: Path) -> None:
    """The TLS to GitHub is opened by the proxy: a ClientHello sent along with the CONNECT would be lost."""
    session = netproxy.NetSession(
        profile="",
        allow=["github.com"],
        deny=[],
        github_token="secret",  # noqa: S106 - a test token
        cwd="/w",
        on_always=print,
        interactive=False,
    )
    try:
        client, peer = socket.socketpair()
        try:
            peer.sendall(b"CONNECT github.com:443 HTTP/1.1\r\nHost: github.com:443\r\n\r\n\x16\x03\x01hello")
            session._handle(client)
            assert peer.recv(4096).startswith(b"HTTP/1.1 400 Bad Request")
        finally:
            peer.close()
    finally:
        session.stop()


def test_revoking_a_session_grant_leaves_the_config_alone(runtime_dir: Path) -> None:
    """Only a host the config allows is removed from it: a grant for this session only is not there."""
    removed: list[str] = []
    session = netproxy.NetSession(
        profile="perso",
        allow=["allowed.example"],
        deny=[],
        github_token=None,
        cwd="/w",
        on_always=print,
        on_remove_always=removed.append,
        interactive=False,
    )
    try:
        session._grant("github.com", "session")
        session._revoke("github.com")
        assert removed == []
        assert session.policy.decide("github.com") == "ask"

        session._revoke("allowed.example")
        assert removed == ["allowed.example"]
    finally:
        session.stop()


def test_a_new_run_leaves_the_network_of_a_running_one(runtime_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Each `odev ai` that starts deletes the leftovers of earlier runs: not a running session's network."""
    import os  # noqa: PLC0415

    from odev.plugins.odev_plugin_ai.common import postgres  # noqa: PLC0415

    # Never the real /tmp: the cleanup would delete the folders of the runs going on there.
    monkeypatch.setattr(tempfile, "tempdir", str(runtime_dir))
    monkeypatch.setattr(postgres.PostgresSandbox, "_scan_dirs", staticmethod(lambda: [runtime_dir]))
    session = netproxy.NetSession(profile="", allow=[], deny=[], github_token=None, cwd="/w", on_always=print)
    try:
        assert session.shared_dir.parent == runtime_dir
        old = 1_000_000_000
        os.utime(session.shared_dir, (old, old))
        postgres.PostgresSandbox.cleanup_orphans()
        assert session.out_sock.exists()
    finally:
        session.stop()
    assert not session.shared_dir.exists()


@pytest.mark.parametrize(
    ("method", "host", "target", "body", "writes"),
    [
        ("GET", "api.github.com", "/repos/odoo-ps/x/pulls", None, False),
        ("HEAD", "github.com", "/odoo-ps/x", None, False),
        ("GET", "github.com", "/odoo-ps/x.git/info/refs?service=git-upload-pack", None, False),
        ("POST", "github.com", "/odoo-ps/x.git/git-upload-pack", None, False),
        ("POST", "github.com", "/odoo-ps/x.git/info/lfs/objects/batch", None, False),
        ("POST", "github.com", "/login/oauth/access_token", None, False),
        ("POST", "api.github.com", "/graphql", b'{"query":"{ viewer { login } }"}', False),
        ("POST", "api.github.com", "/graphql", b'{"query":"query Q { repository(owner:\\"a\\") { id } }"}', False),
        # A push, in both of its steps, from a client of any method.
        ("GET", "github.com", "/odoo-ps/x.git/info/refs?service=git-receive-pack", None, True),
        ("POST", "github.com", "/odoo-ps/x.git/git-receive-pack", None, True),
        ("POST", "api.github.com", "/repos/odoo-ps/x/issues/1/comments", None, True),
        ("PATCH", "api.github.com", "/repos/odoo-ps/x/pulls/1", None, True),
        ("DELETE", "api.github.com", "/repos/odoo-ps/x/git/refs/heads/main", None, True),
        ("PUT", "uploads.github.com", "/repos/odoo-ps/x/releases/1/assets", None, True),
        ("POST", "api.github.com", "/graphql", b'{"query":"mutation CreatePR { x }"}', True),
        ("POST", "api.github.com", "/graphql", b'[{"query":"{ a }"},{"query":"{b}mutation M{c}"}]', True),
        # What cannot be read as plain queries counts as a write.
        ("POST", "api.github.com", "/graphql", None, True),
        ("POST", "api.github.com", "/graphql", b"not json", True),
        ("POST", "api.github.com", "/graphql", b'{"extensions":{"persistedQuery":{}}}', True),
        ("POST", "github.com", "/odoo-ps/x/pull/1/comment", None, True),
    ],
)
def test_github_request_writes(method: str, host: str, target: str, body: bytes | None, writes: bool) -> None:
    assert netproxy.github_request_writes(method, host, target, body) is writes


def test_a_read_only_session_refuses_github_writes_before_github_sees_them(
    runtime_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The write is answered by the proxy: no connection to GitHub, the token never sent."""
    session = netproxy.NetSession(
        profile="perso",
        allow=[],
        deny=[],
        github_token=FAKE_TOKEN,
        github_read_only=True,
        cwd="/w",
        on_always=print,
        interactive=False,
    )
    sent: list[bytes] = []

    class _Tls:
        def __init__(self) -> None:
            self.head = b"POST /repos/odoo-ps/x/issues/1/comments HTTP/1.1\r\nHost: api.github.com\r\n\r\n"

        def recv(self, _size: int) -> bytes:
            head, self.head = self.head, b""
            return head

        def sendall(self, data: bytes) -> None:
            sent.append(data)

        def settimeout(self, _value: float) -> None:
            pass

        def unwrap(self) -> None:
            pass

        def close(self) -> None:
            pass

    assert session.ca
    monkeypatch.setattr(
        session.ca, "server_context", lambda _host: type("C", (), {"wrap_socket": lambda *_a, **_k: _Tls()})()
    )

    def no_upstream(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("GitHub must not be reached")

    monkeypatch.setattr(netproxy, "_connect_upstream", no_upstream)
    try:
        session._github(socket.socket(), "api.github.com")
        assert sent and sent[0].startswith(b"HTTP/1.1 403 Forbidden")
        assert b"only reads GitHub" in sent[0]
        assert session.history[-1]["kind"] == "readonly"
    finally:
        session.stop()
