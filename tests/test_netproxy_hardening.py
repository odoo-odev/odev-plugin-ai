"""The network filter checks where a connection really goes (audit H7, H8, M1)."""

import base64
import io
import json
import socket
import ssl

import pytest

from odev.plugins.odev_plugin_ai.common import netproxy
from odev.plugins.odev_plugin_ai.config import AiSection


def _client_hello(server_name: str | None) -> bytes:
    context = ssl.create_default_context()
    context.check_hostname = server_name is not None
    incoming, outgoing = ssl.MemoryBIO(), ssl.MemoryBIO()
    tls = context.wrap_bio(incoming, outgoing, server_hostname=server_name)
    with pytest.raises(ssl.SSLWantReadError):
        tls.do_handshake()
    return outgoing.read()


@pytest.fixture
def session():
    session = netproxy.NetSession(
        profile="", allow=["example.com"], deny=[], github_token=None, cwd="/w", on_always=print, interactive=False
    )
    session.github_home_org = "odoo-ps"
    yield session
    session.stop()


def test_the_server_name_is_read_from_a_real_client_hello() -> None:
    assert netproxy.tls_server_name(_client_hello("example.com")) == "example.com"


@pytest.mark.parametrize(
    ("sent", "host", "refused"),
    [
        ("example.com", "example.com", False),
        ("attacker.example.net", "example.com", True),  # a site sharing the CDN
        (None, "example.com", True),
        (None, "93.184.216.34", False),
    ],
)
def test_a_tunnel_carries_tls_for_the_allowed_host(sent, host, refused) -> None:
    hello = _client_hello(sent) if sent else _client_hello(None)
    a, b = socket.socketpair()
    with a, b:
        # The first bytes came along with the CONNECT, the rest after.
        a.sendall(hello[10:])
        data, why = netproxy._check_server_name(b, hello[:10], host)
        # The bytes read are handed on to the server whole.
        assert data == hello
    assert bool(why) is refused


def test_a_tunnel_that_is_not_tls_is_refused() -> None:
    a, b = socket.socketpair()
    with a, b:
        a.sendall(b"GET / HTTP/1.1\r\n\r\n")
        _data, why = netproxy._check_server_name(b, b"", "example.com")
    assert why == "not TLS"


def test_another_port_of_an_allowed_host_is_asked(session) -> None:
    assert session._authorize("example.com", 443)[0]
    # Nobody to ask here: refused.
    assert not session._authorize("example.com", 8443)[0]


@pytest.mark.parametrize(
    ("address", "inside"),
    [
        ("10.0.0.1", True),
        ("192.168.1.1", True),
        ("100.100.1.1", True),
        ("fd00::1", True),
        ("::ffff:192.168.1.1", True),
        ("127.0.0.1", True),
        ("169.254.169.254", True),
        ("140.82.112.3", False),
    ],
)
def test_the_host_and_its_networks(address: str, inside: bool) -> None:
    assert netproxy._inside(address) is inside


def test_a_name_never_leads_to_the_local_network(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        socket, "getaddrinfo", lambda *a, **k: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("192.168.1.10", 443))]
    )
    with pytest.raises(OSError, match="no outside address"):
        netproxy._connect_upstream("rebound.example.com", 443)


def test_audit_mode_never_reaches_the_local_network(session) -> None:
    session.audit = True
    assert not session._authorize("192.168.1.1", 80)[0]
    assert session._authorize("140.82.112.3", 80)[0]
    # By name too: `localhost` is connected to as asked, the services of the host listen there.
    assert not session._authorize("localhost", 5432)[0]
    assert not session._authorize("db.localhost", 8069)[0]
    assert session._authorize("notlocalhost.example", 443)[0]


@pytest.mark.parametrize(
    ("method", "host", "target", "body", "writes"),
    [
        ("GET", "api.github.com", "/repos/x/y", None, False),
        ("POST", "github.com", "/x/y.git/git-upload-pack", None, False),
        ("POST", "github.com", "/x/y.git/git-receive-pack", None, True),
        ("POST", "api.github.com", "/graphql", b'{"query": "query { viewer { login } }"}', False),
        ("POST", "api.github.com", "/graphql", b'{"query": "mutation { createIssue }"}', True),
        ("POST", "api.github.com", "/graphql", None, True),
        ("POST", "api.github.com", "/gists", b"{}", True),
    ],
)
def test_what_writes_on_github(method, host, target, body, writes) -> None:
    assert netproxy.github_request_writes(method, host, target, body) is writes


def test_writes_go_to_the_folders_owner_only(session) -> None:
    assert session._github_write_allowed("odoo-ps", "/repos/odoo-ps/x/issues")
    assert not session._github_write_allowed("attacker", "/repos/attacker/x/issues")
    assert not session._github_write_allowed("odoo-ps", "/gists")
    assert not session._github_write_allowed(None, "/user/repos")


def _mutation(query: str, **variables) -> bytes:
    return json.dumps({"query": query, "variables": variables}).encode()


def _owners(known: dict[str, str]):
    """A stand-in for GitHub: who owns each id, None when one is unknown."""

    def lookup(ids: set[str], authorization: str | None) -> set[str] | None:
        assert authorization == "token x"
        return {known[i] for i in ids} if ids <= set(known) else None

    return lookup


COMMENT = "mutation($i:ID!,$b:String!){addComment(input:{subjectId:$i,body:$b}){clientMutationId}}"


@pytest.mark.parametrize(
    ("body", "owner"),
    [
        # What `gh` sends: the repository by its id, of today's form or the former one.
        (_mutation(COMMENT, i="I_kwDOhome01", b="some text"), "odoo-ps"),
        (_mutation(COMMENT, i="MDEwOlJlcG9zaXRvcnkxOTc0NTAwNA==", b="x"), "odoo-ps"),
        # An id of somebody else's, alone or behind an owner named for show.
        (_mutation(COMMENT, i="I_kwDOevil01", b="secrets"), "attacker"),
        (_mutation(COMMENT, i="I_kwDOevil01", b="secrets", owner="odoo-ps"), None),
        # An id GitHub does not tell the owner of, or written so that it cannot be read here.
        (_mutation(COMMENT, i="I_kwDOunknown", b="x"), None),
        (
            _mutation('mutation{addComment(input:{subjectId:"\\u0049_kwDOevil01",body:"x"}){clientMutationId}}'),
            "attacker",
        ),
        (_mutation('mutation{addComment(input:{subjectId:"""I_kwDOevil01""",body:"x"}){clientMutationId}}'), None),
        # No id and no owner: nothing says where it writes.
        (_mutation('mutation{changeUserStatus(input:{message:"x"}){clientMutationId}}'), None),
        (
            _mutation(
                "mutation($i:CreateCommitOnBranchInput!){createCommitOnBranch(input:$i){clientMutationId}}",
                i={"branch": {"repositoryNameWithOwner": "attacker/loot", "branchName": "main"}},
            ),
            "attacker",
        ),
    ],
)
def test_a_mutation_writes_to_the_owner_of_what_it_names(body: bytes, owner: str | None) -> None:
    lookup = _owners(
        {"I_kwDOhome01": "odoo-ps", "MDEwOlJlcG9zaXRvcnkxOTc0NTAwNA==": "odoo-ps", "I_kwDOevil01": "attacker"}
    )
    assert netproxy.github_mutation_owner(body, "token x", lookup) == owner


def test_the_owners_of_nodes_are_read_from_githubs_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    import http.client  # noqa: PLC0415

    answers: list[object] = []

    class Connection:
        def __init__(self, host: str, timeout: float):
            assert host == "api.github.com"

        def request(self, method: str, path: str, body: str, headers: dict) -> None:
            assert (method, path, headers["Authorization"]) == ("POST", "/graphql", "token x")

        def getresponse(self):
            return io.BytesIO(json.dumps({"data": {"nodes": answers}}).encode())

        def close(self) -> None:
            pass

    monkeypatch.setattr(http.client, "HTTPSConnection", Connection)
    answers[:] = [
        {"__typename": "Repository", "owner": {"login": "Odoo-PS"}},
        {"__typename": "Issue", "repository": {"owner": {"login": "odoo-ps"}}},
        {"__typename": "Organization", "login": "other"},
    ]
    assert netproxy.github_node_owners({"a", "b", "c"}, "token x") == {"odoo-ps", "other"}
    answers[:] = [{"__typename": "Repository", "owner": {"login": "odoo-ps"}}, None]
    assert netproxy.github_node_owners({"a", "b"}, "token x") is None  # one GitHub does not show
    answers[:] = [{"__typename": "Gist"}]
    assert netproxy.github_node_owners({"a"}, "token x") is None  # nobody's repository
    assert netproxy.github_node_owners({"a"}, None) is None  # no login, no write either


@pytest.mark.parametrize("host", ["*", "*.com", "evil.com,*", "a b", "x\x1b[2J", ""])
def test_no_pattern_is_ever_granted_or_saved(host: str) -> None:
    assert not netproxy.valid_grant(host)
    with pytest.raises(ValueError, match="cannot be allowed"):
        AiSection.add_net_allow(object(), host, None)


@pytest.mark.parametrize("host", ["example.com", "example.com:8443", "github.com/odoo-ps", "10.0.0.1"])
def test_a_host_can_be_granted(host: str) -> None:
    assert netproxy.valid_grant(host)


def _proxy_request(port: int, request: bytes) -> bytes:
    with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
        sock.sendall(request)
        return sock.recv(4096)


def test_the_loopback_proxy_of_macos_wants_the_sessions_password() -> None:
    """On the host's loopback any program could use it: only the agent knows the password."""
    session = netproxy.NetSession(
        profile="", allow=[], deny=["*"], github_token=None, cwd="/w", on_always=print, interactive=False, loopback=True
    )
    try:
        env = session.env()
        assert env["HTTPS_PROXY"] == f"http://odev:{session.loopback_secret}@127.0.0.1:{session.proxy_port}"
        assert "ODEV_AI_NET_PORTS" not in env
        assert session.wrap(["claude"]) == ["claude"]

        assert _proxy_request(session.proxy_port, b"CONNECT example.com:443 HTTP/1.1\r\n\r\n").startswith(
            b"HTTP/1.1 407"
        )
        wrong = base64.b64encode(b"odev:guess").decode()
        answer = _proxy_request(
            session.proxy_port,
            f"CONNECT example.com:443 HTTP/1.1\r\nProxy-Authorization: Basic {wrong}\r\n\r\n".encode(),
        )
        assert answer.startswith(b"HTTP/1.1 407")
        right = base64.b64encode(f"odev:{session.loopback_secret}".encode()).decode()
        answer = _proxy_request(
            session.proxy_port,
            f"CONNECT example.com:443 HTTP/1.1\r\nProxy-Authorization: Basic {right}\r\n\r\n".encode(),
        )
        # Past the password: the filter itself answers (example.com is denied here).
        assert answer.startswith(b"HTTP/1.1 403")
    finally:
        session.stop()
