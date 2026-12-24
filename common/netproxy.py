"""Host side of the AI sandbox network: the only way the agent reaches the internet.

With ``ai.net_filter`` on, the sandbox gets a network namespace of its own (a loopback
and nothing else). Every connection the agent makes goes through the relay in front of
it (``common.netrelay``) to the proxy here, on the host, which:

- lets through the hosts the profile allows (``ai.net_allow``, ``ai.net_allow_<profile>``)
  without looking inside the TLS;
- asks for any other host on an approval socket (Odesk answers it: once, for the
  session, always, or no), and refuses when nobody answers;
- for GitHub, when the profile has a token, opens the TLS with a certificate from a CA
  made for this session only (its key never leaves the host), and swaps the placeholder
  ``gh`` and ``git`` hold in the sandbox for the profile's token: the token never enters
  the sandbox, and a request carrying a token of its own (Copilot's) is left as it is;
- publishes on the host's ``127.0.0.1`` every port the sandbox listens on (an Odoo on
  8069, say), on the same port when it is free.

Odesk finds the running sessions as JSON files in ``$XDG_RUNTIME_DIR/odev-ai-net/``,
next to their approval sockets; that folder is never mounted in the sandbox, so the
agent cannot answer its own questions.
"""

from __future__ import annotations

import base64
import contextlib
import datetime
import fcntl
import fnmatch
import functools
import hmac
import ipaddress
import json
import os
import re
import secrets
import select
import shutil
import socket
import ssl
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path


BUFFER = 65536
MAX_HEAD = 65536

RELAY_PORT = 3128
"""Port the relay listens on inside the sandbox, where HTTP(S)_PROXY points."""

PLACEHOLDER_TOKEN = "odev-proxied"  # noqa: S105 - deliberately not a secret
"""What `gh` and `git` hold in the sandbox: the proxy replaces it with the real token."""

GITHUB_HOSTS = ("github.com", "api.github.com", "uploads.github.com")
"""Hosts whose TLS the proxy opens: to put the profile's GitHub token on the requests, and to see
to which owner a request writes, whatever token it carries (see `github_request_writes`)."""

_GITHUB_REMOTE_RE = re.compile(r"github\.com[:/]([^/\s]+)/[^/\s]+", re.IGNORECASE)
_GITHUB_RESERVED_PATHS = frozenset(
    {
        "login",
        "logout",
        "sessions",
        "settings",
        "notifications",
        "explore",
        "topics",
        "trending",
        "collections",
        "events",
        "sponsors",
        "features",
        "enterprise",
        "pricing",
        "about",
        "search",
        "orgs",
        "users",
        "api",
        "assets",
    }
)


def detect_github_org(cwd: str | Path, repo_path: str | Path | None = None) -> str | None:
    """Infer the GitHub organisation for ``cwd`` from its git origin or ``<repo_path>/<org>/<repo>``."""
    path = Path(cwd).resolve()
    git_bin = shutil.which("git")
    if git_bin:
        try:
            res = subprocess.run(  # noqa: S603 - fixed system binary
                [git_bin, "-C", str(path), "remote", "get-url", "origin"],
                capture_output=True,
                text=True,
                timeout=2,
                check=False,
            )
            if res.returncode == 0:
                if match := _GITHUB_REMOTE_RE.search(res.stdout.strip()):
                    return match.group(1).lower()
                # Non-GitHub remote (e.g. self-hosted Forgejo): do not guess a GitHub org from the path.
                return None
        except (OSError, subprocess.SubprocessError):
            pass
    if repo_path:
        with contextlib.suppress(ValueError):
            rel = path.relative_to(Path(repo_path).resolve())
            if len(rel.parts) >= 2:  # noqa: PLR2004 - <org>/<repo>
                return rel.parts[0].lower()
    return None


_GITHUB_ORG = re.compile(r"[a-z0-9][a-z0-9-]{0,38}")
"""A GitHub owner: what an organisation's name can be, and all that is shown in a prompt."""

_AMBIGUOUS_PATH = re.compile(r"%(?:2e|2f|5c|25)|\\", re.IGNORECASE)


def github_path_is_ambiguous(target: str) -> bool:
    """Whether a GitHub request path could reach another owner than the one it shows.

    ``/repos/odoo-ps/../other/x`` reads as ``odoo-ps`` here, and may be ``other`` once GitHub has
    resolved it: the token of the wrong organisation would go along. No client sends these.
    """
    path = target.split("?", 1)[0]
    return bool(_AMBIGUOUS_PATH.search(path)) or any(part in (".", "..") for part in path.split("/"))


def github_org_from_request(host: str, target: str) -> str | None:
    """Extract the GitHub organisation/owner from an HTTP request path, or None when global."""
    parts = [p for p in target.split("?", 1)[0].strip("/").split("/") if p]
    if len(parts) < 2:  # noqa: PLR2004
        return None
    first = parts[0].lower()
    if (host == "api.github.com" and first in ("repos", "orgs", "users")) or (
        host == "uploads.github.com" and first == "repos"
    ):
        return parts[1].lower()
    if host == "github.com":
        if first == "orgs":
            return parts[1].lower()
        if first not in _GITHUB_RESERVED_PATHS:
            return first
    return None


GRAPHQL_BODY_MAX = 1 << 20
"""Largest GraphQL request read whole to find its organisation: bigger ones go through as they come."""

_GRAPHQL_OWNER_RE = re.compile(r'\b(?:owner|repositoryOwner|login)\s*:\s*"([A-Za-z0-9][A-Za-z0-9-]*)"')
_GRAPHQL_OWNER_KEYS = ("owner", "repositoryOwner", "org", "organization", "login")
_GRAPHQL_NAME_WITH_OWNER = "repositoryNameWithOwner"
_GRAPHQL_NAME_WITH_OWNER_RE = re.compile(r'\brepositoryNameWithOwner\s*:\s*"([A-Za-z0-9][A-Za-z0-9-]*)/')


def _graphql_variable_owners(value: object) -> set[str]:
    """Every owner named in GraphQL variables, nested ones included (``{"input": {"owner": ...}}``)."""
    if isinstance(value, list):
        return set().union(*(_graphql_variable_owners(v) for v in value))
    if not isinstance(value, dict):
        return set()
    found = {v.lower() for k, v in value.items() if k in _GRAPHQL_OWNER_KEYS and isinstance(v, str) and v}
    # `createCommitOnBranch` names its repository as "owner/name".
    if isinstance(named := value.get(_GRAPHQL_NAME_WITH_OWNER), str) and "/" in named:
        found.add(named.split("/", 1)[0].lower())
    return found.union(*(_graphql_variable_owners(v) for v in value.values()))


def _graphql_owners(data: dict) -> set[str]:
    """Every owner a GraphQL request names, in its variables or its query."""
    owners = _graphql_variable_owners(data.get("variables"))
    if isinstance(query := data.get("query"), str):
        owners |= {m.lower() for m in _GRAPHQL_OWNER_RE.findall(query)}
        owners |= {m.lower() for m in _GRAPHQL_NAME_WITH_OWNER_RE.findall(query)}
    return owners


def github_org_from_graphql(body: bytes) -> str | None:
    """The organisation a GitHub GraphQL request names, in its variables or its query, else None.

    `gh` names the repository by owner and name (``gh pr create -R odoo-odev/odev`` sends
    ``{"owner": "odoo-odev", ...}``); a mutation naming it only by node id gives nothing here
    (see `github_mutation_owner`). A request naming several owners gives nothing either:
    whichever was picked, the others would be reached with its token.
    """
    try:
        data = json.loads(body)
    except (ValueError, UnicodeDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    owners = _graphql_owners(data)
    return owners.pop() if len(owners) == 1 else None


_NODE_ID = re.compile(r"[A-Z]{1,8}_[A-Za-z0-9_-]{4,}")
_LEGACY_NODE_ID = re.compile(r"[A-Za-z0-9+/]{12,}={0,2}")
_LEGACY_NODE_ID_TEXT = re.compile(rb"\d{2,3}:[A-Za-z]+\d")
_GRAPHQL_STRING = re.compile(r'"(?:[^"\\\n]|\\.)*"')

MAX_NODE_IDS = 50
"""The most node ids of one mutation looked up: `gh` sends one or two."""

NODE_OWNERS_QUERY = (
    "query($ids:[ID!]!){nodes(ids:$ids){__typename"
    " ... on RepositoryOwner{login}"
    " ... on Repository{owner{login}}"
    " ... on RepositoryNode{repository{owner{login}}}"
    " ... on PullRequestReviewThread{repository{owner{login}}}}}"
)
"""Asks GitHub whose each node is: an owner, a repository, or what a repository holds."""


def _is_node_id(text: str) -> bool:
    """Whether ``text`` reads as a GitHub node id, of today's form (``R_kgDO…``) or the former one."""
    if _NODE_ID.fullmatch(text):
        return True
    if not _LEGACY_NODE_ID.fullmatch(text):
        return False
    try:
        return bool(_LEGACY_NODE_ID_TEXT.match(base64.b64decode(text + "=" * (-len(text) % 4))))
    except ValueError:
        return False


def _strings(value: object) -> list[str]:
    """Every string in a JSON value, nested ones included."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        value = list(value.values())
    return [s for v in value for s in _strings(v)] if isinstance(value, list) else []


def graphql_node_ids(data: dict) -> set[str] | None:
    """The node ids a GraphQL request names, in its variables or written in its query.

    None when a string of the query cannot be read as it is written (a block string, an escape
    JSON does not have): an id could hide there.
    """
    texts = _strings(data.get("variables"))
    query = data.get("query")
    if isinstance(query, str):
        if '"""' in query:
            return None
        for literal in _GRAPHQL_STRING.findall(query):
            try:
                texts.append(json.loads(literal))
            except ValueError:
                return None
    return {text for text in texts if _is_node_id(text)}


def github_node_owners(ids: set[str], authorization: str | None) -> set[str] | None:
    """Ask GitHub who owns each of ``ids``; None when one of them has no owner it tells.

    Asked with the request's own login: a node it cannot see, it cannot write either.
    """
    import http.client  # noqa: PLC0415 - only for a mutation naming nodes

    if not authorization or len(ids) > MAX_NODE_IDS:
        return None
    payload = json.dumps({"query": NODE_OWNERS_QUERY, "variables": {"ids": sorted(ids)}})
    connection = http.client.HTTPSConnection("api.github.com", timeout=15)
    try:
        connection.request(
            "POST",
            "/graphql",
            body=payload,
            headers={"Authorization": authorization, "Content-Type": "application/json", "User-Agent": "odev"},
        )
        nodes = json.loads(connection.getresponse().read(GRAPHQL_BODY_MAX))["data"]["nodes"]
    except (OSError, ValueError, KeyError, TypeError, http.client.HTTPException):
        return None
    finally:
        connection.close()
    owners: set[str] = set()
    for node in nodes if isinstance(nodes, list) and len(nodes) == len(ids) else [None]:
        try:
            holder = node.get("repository") or node
            login = (holder.get("owner") or node).get("login")
        except AttributeError:
            return None
        if not isinstance(login, str) or not login:
            return None
        owners.add(login.lower())
    return owners


def github_mutation_owner(
    body: bytes, authorization: str | None, lookup: Callable[[set[str], str | None], set[str] | None]
) -> str | None:
    """The one owner a GraphQL mutation writes to, or None when it cannot be told.

    `gh` names what it changes by node id (``createIssue(input: {repositoryId: …})``): read as
    a request "naming no owner", such a mutation would write anywhere, an attacker's public
    issue included. The owners of its ids are asked to GitHub (``lookup``) and added to those
    it names: one owner in all, or the mutation is not let through.
    """
    try:
        data = json.loads(body)
    except (ValueError, UnicodeDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    owners = _graphql_owners(data)
    ids = graphql_node_ids(data)
    if ids is None:
        return None
    if ids:
        found = lookup(ids, authorization)
        if found is None:
            return None
        owners |= found
    return owners.pop() if len(owners) == 1 else None


GITHUB_READ_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})
"""Methods that only read, on every GitHub host."""

_GIT_READ_POST = re.compile(r"^/[^/]+/[^/]+/(?:git-upload-pack|info/lfs/objects/batch)$")
"""What git and git-lfs post to github.com to fetch: a read, despite the method."""

_GITHUB_LOGIN = ("/login/device/", "/login/oauth/")
"""Where an agent that signs in with its own GitHub account (Copilot) posts: no write to any repository."""

_GRAPHQL_MUTATION = re.compile(r"(?:^|[\s{}])mutation\b")
"""A mutation anywhere in a GraphQL document: over-cautious on purpose, a false alarm only refuses a read."""


def _graphql_mutates(body: bytes | None) -> bool:
    """Whether a GraphQL body may write: a mutation, or anything that cannot be read as plain queries."""
    if not body:
        return True
    try:
        data = json.loads(body)
    except ValueError:
        return True
    operations = data if isinstance(data, list) else [data]
    for operation in operations:
        query = operation.get("query") if isinstance(operation, dict) else None
        if not isinstance(query, str) or _GRAPHQL_MUTATION.search(query):
            return True
    return False


def github_request_writes(method: str, host: str, target: str, body: bytes | None) -> bool:
    """Whether a GitHub request may change something there: a push, a pull request, a comment...

    Reads are the safe methods, git's fetch, and GraphQL queries; everything else counts as a
    write, a request this cannot tell apart included. ``body`` is the GraphQL body, when read.
    """
    path = target.partition("?")[0]
    if host == "github.com" and (path.endswith("/git-receive-pack") or "service=git-receive-pack" in target):
        return True
    if method in GITHUB_READ_METHODS:
        return False
    if host == "api.github.com" and path == "/graphql":
        return _graphql_mutates(body)
    return not (host == "github.com" and (_GIT_READ_POST.match(path) or path.startswith(_GITHUB_LOGIN)))


def _read_graphql_body(reader: _Reader, fields: dict[str, str]) -> bytes | None:
    """Read a GraphQL request's body whole when it says its length and is small, else None (nothing read)."""
    if "chunked" in fields.get("transfer-encoding", "").lower():
        return None
    try:
        length = int(fields.get("content-length", ""))
    except ValueError:
        return None
    if not 0 < length <= GRAPHQL_BODY_MAX:
        return None
    while len(reader.buffer) < length:
        if not reader._fill():
            raise EOFError
    body, reader.buffer = reader.buffer[:length], reader.buffer[length:]
    return body


ONCE_SECONDS = 120
"""How long "once" lets a host through: one request opens several connections."""

DENIED_MEMO_SECONDS = 30
"""How long a refusal is remembered, so that a retrying client asks only once."""

ASK_TIMEOUT = 60
"""How long a connection waits for an answer before it is refused."""

EPHEMERAL_PORT_START = 32768
"""Linux ephemeral port range start: internal IPC sockets (e.g. Antigravity, Node) bind here."""

ACCEPT_RETRY_SECONDS = 0.2
"""Pause after a failed accept (too many open files, say) before taking connections again."""

KEEP_FRESH_SECONDS = 3600
"""How often the session's files are touched, so the temporary-files cleanup leaves them."""

MAX_HISTORY = 200
"""How many recent connection events are kept in memory for Odesk / `odev ai-net`."""

SEND_TIMEOUT = 2.0
"""How long an approval client has to read a message before it is dropped."""

SEND_BLOCK = 0.2
"""The longest one send to an approval client blocks, where ``MSG_DONTWAIT`` is ignored (macOS)."""

SYSTEM_CA_BUNDLES = (
    "/etc/pki/tls/certs/ca-bundle.crt",  # Fedora, RHEL
    "/etc/ssl/certs/ca-certificates.crt",  # Debian, Ubuntu, Arch
    "/etc/ssl/cert.pem",  # macOS, Alpine
)


def runtime_root() -> Path:
    """Folder where the sessions announce themselves to Odesk; never mounted in a sandbox."""
    base = os.environ.get("XDG_RUNTIME_DIR") or tempfile.gettempdir()
    return Path(base) / "odev-ai-net"


def _is_private_dir(path: Path) -> bool:
    """Whether ``path`` is a real folder of this user that nobody else can write to.

    Without ``XDG_RUNTIME_DIR`` (cron, ssh without logind) the root is in ``/tmp``, where
    another user may have made it first: their session files would point Odesk and
    `odev ai-net` at their own approval socket.
    """
    try:
        info = path.lstat()
    except OSError:
        return False
    return stat.S_ISDIR(info.st_mode) and info.st_uid == os.getuid() and not info.st_mode & 0o022


def _private_runtime_root() -> Path:
    """The runtime root, made if missing; refused when it is not this user's own."""
    root = runtime_root()
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = root.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid():
        raise PermissionError(
            f"{root} belongs to another user, the network filter cannot start safely: "
            "remove it, or set XDG_RUNTIME_DIR to a folder of your own."
        )
    if info.st_mode & 0o077:
        os.chmod(root, 0o700)
    return root


# --- plumbing ----------------------------------------------------------------


HAPPY_EYEBALLS_DELAY = 0.25
"""Seconds to wait for the preferred address family before racing the fallback family."""

TCP_KEEPIDLE_SECONDS = 30
TCP_KEEPINTVL_SECONDS = 10
TCP_KEEPCNT = 3


def _tune_tcp(sock: socket.socket) -> None:
    """Enable TCP_NODELAY and fast TCP keepalive so long-lived HTTP/2 streams stay responsive."""
    with contextlib.suppress(OSError):
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    with contextlib.suppress(OSError):
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
    # Linux's default TCP_KEEPIDLE is 7200s (2h), too slow to detect silent NAT/LB idle drops.
    for opt_name, val in (
        ("TCP_KEEPIDLE", TCP_KEEPIDLE_SECONDS),
        ("TCP_KEEPINTVL", TCP_KEEPINTVL_SECONDS),
        ("TCP_KEEPCNT", TCP_KEEPCNT),
    ):
        opt = getattr(socket, opt_name, None)
        if opt is not None:
            with contextlib.suppress(OSError):
                sock.setsockopt(socket.IPPROTO_TCP, opt, val)


def _dial_candidates(
    candidates: list[tuple[int, int, int, str, tuple]],
    deadline: float,
    cancel: threading.Event,
) -> tuple[socket.socket | None, OSError | None]:
    last_err: OSError | None = None
    for family, socktype, proto, _, sockaddr in candidates:
        if cancel.is_set():
            return None, last_err
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None, last_err or TimeoutError("timed out")
        sock = socket.socket(family, socktype, proto)
        try:
            sock.settimeout(remaining)
            sock.connect(sockaddr)
        except OSError as exc:
            last_err = exc
            with contextlib.suppress(OSError):
                sock.close()
        else:
            return sock, None
    return None, last_err


_HOST_NAME = re.compile(r"[A-Za-z0-9_](?:[A-Za-z0-9_.-]{0,252})")
"""A host name as the sandbox may ask for one: what DNS names are made of, nothing a prompt could render."""


def _ip_literal(host: str) -> bool:
    """Return whether ``host`` is an IP address rather than a name."""
    try:
        ipaddress.ip_address(host.strip("[]"))
    except ValueError:
        return False
    return True


def valid_host(host: str) -> bool:
    """Return whether ``host``, read from a request the sandbox sent, is a plain name or address.

    It is shown in prompts (a terminal, a tmux popup, a macOS dialog) and written in headers:
    escape sequences, quotes or line breaks there would let the agent forge them.
    """
    return bool(_HOST_NAME.fullmatch(host)) or _ip_literal(host)


_GRANT = re.compile(r"(?:github\.com/[a-z0-9][a-z0-9-]{0,38}|[a-z0-9_][a-z0-9_.-]{0,252}(?::[0-9]{1,5})?)")


def valid_grant(host: str) -> bool:
    """Whether ``host`` may be granted or saved as allowed: one host, with a port, or a GitHub owner.

    Never a pattern, a list or anything a prompt could render: a ``*`` or a ``,`` saved as
    "always" would allow every host.
    """
    return bool(_GRANT.fullmatch(host)) or _ip_literal(host)


def _host_local(address: str) -> bool:
    """Return whether ``address`` is the host itself or its link (loopback, link-local, cloud metadata...)."""
    try:
        ip = ipaddress.ip_address(address.split("%", 1)[0])
    except ValueError:
        return False
    return ip.is_loopback or ip.is_link_local or ip.is_unspecified or ip.is_multicast


_SHARED_ADDRESS_SPACE = ipaddress.ip_network("100.64.0.0/10")


def _inside(address: str) -> bool:
    """Return whether ``address`` is the host or a machine of its networks rather than the internet.

    Loopback, link-local, private (192.168/16, 10/8, 172.16/12, fc00::/7) and the carrier-grade
    range of VPNs (100.64/10): a name allowed for the internet must not lead there.
    """
    try:
        ip = ipaddress.ip_address(address.split("%", 1)[0].strip("[]"))
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped:
        ip = ip.ipv4_mapped
    return _host_local(str(ip)) or ip.is_private or ip in _SHARED_ADDRESS_SPACE


def _local_name(host: str) -> bool:
    """Return whether ``host`` is a name of the host itself (``localhost``, ``x.localhost``)."""
    name = host.lower().rstrip(".")
    return name == "localhost" or name.endswith(".localhost")


def _connect_upstream(host: str, port: int, timeout: float = 15.0) -> socket.socket:
    """Connect to ``(host, port)`` with Happy Eyeballs so a stalled IPv6 route falls back to IPv4 fast.

    A name allowed for the outside that resolves to the host itself or a machine of its networks
    (DNS rebinding, a name the agent controls) would reach the services listening there: such
    addresses are dropped. An address the user allowed as such, or ``localhost``, is used as asked.
    """
    infos = socket.getaddrinfo(host, port, 0, socket.SOCK_STREAM)
    if not _ip_literal(host) and not _local_name(host):
        infos = [info for info in infos if not _inside(info[4][0])]
    if not infos:
        raise OSError(f"getaddrinfo returned no outside address for {host}:{port}")
    first_family = infos[0][0]
    primary = [info for info in infos if info[0] == first_family]
    secondary = [info for info in infos if info[0] != first_family]
    deadline = time.monotonic() + timeout
    if not secondary:
        sock, err = _dial_candidates(primary, deadline, threading.Event())
        if sock is not None:
            return sock
        raise err or OSError(f"could not connect to {host}:{port}")

    winner: list[socket.socket] = []
    errors: list[OSError] = []
    lock = threading.Lock()
    done = threading.Event()
    primary_done = threading.Event()

    def attempt(candidates: list[tuple[int, int, int, str, tuple]], *, is_primary: bool) -> None:
        try:
            if not is_primary:
                primary_done.wait(HAPPY_EYEBALLS_DELAY)
                if done.is_set():
                    return
            sock, err = _dial_candidates(candidates, deadline, done)
            if sock is not None:
                with lock:
                    if not winner:
                        winner.append(sock)
                        done.set()
                        return
                with contextlib.suppress(OSError):
                    sock.close()
            elif err is not None:
                with lock:
                    errors.append(err)
        finally:
            if is_primary:
                primary_done.set()

    t1 = threading.Thread(target=attempt, args=(primary,), kwargs={"is_primary": True}, daemon=True)
    t2 = threading.Thread(target=attempt, args=(secondary,), kwargs={"is_primary": False}, daemon=True)
    t1.start()
    t2.start()
    while not done.is_set() and (t1.is_alive() or t2.is_alive()):
        t1.join(timeout=0.05)
        if not done.is_set():
            t2.join(timeout=0.05)
    if winner:
        return winner[0]
    raise errors[0] if errors else TimeoutError(f"timed out connecting to {host}:{port}")


def _pipe(src: socket.socket, dst: socket.socket, half_close: bool = True) -> None:
    """Copy bytes from ``src`` to ``dst`` until EOF or an error."""
    try:
        while data := src.recv(BUFFER):
            dst.sendall(data)
    except OSError:
        pass
    finally:
        if half_close:
            with contextlib.suppress(OSError):
                dst.shutdown(socket.SHUT_WR)


def _accept_forever(server: socket.socket, handle: Callable[[socket.socket], None]) -> None:
    """Give each connection of ``server`` to ``handle``, in a thread, until ``server`` is closed.

    A failed accept (too many open files, a connection gone before it was taken) is retried:
    giving up would leave the agent without a network for the rest of the run.
    """
    while True:
        try:
            client, _ = server.accept()
        except OSError:
            if server.fileno() == -1:
                return
            time.sleep(ACCEPT_RETRY_SECONDS)
            continue
        threading.Thread(target=handle, args=(client,), daemon=True).start()


def _splice(a: socket.socket, b: socket.socket) -> None:
    """Pipe both directions between two plain sockets, closing both when done."""
    t = threading.Thread(target=_pipe, args=(b, a), daemon=True)
    t.start()
    _pipe(a, b)
    t.join()
    a.close()
    b.close()


def _read_head(sock: socket.socket) -> tuple[bytes, bytes]:
    """Read an HTTP head; return it (with its blank line) and whatever came after it."""
    data = b""
    while b"\r\n\r\n" not in data:
        chunk = sock.recv(BUFFER)
        if not chunk:
            return b"", b""
        data += chunk
        if len(data) > MAX_HEAD:
            return b"", b""
    head, _, rest = data.partition(b"\r\n\r\n")
    return head + b"\r\n\r\n", rest


def _split_head(head: bytes) -> tuple[str, list[tuple[str, str]]]:
    """Return the request line and the header list of an HTTP head."""
    lines = head.decode("latin-1").split("\r\n")
    headers = []
    for line in lines[1:]:
        if ":" in line:
            name, _, value = line.partition(":")
            headers.append((name.strip(), value.strip()))
    return lines[0], headers


def _join_head(request_line: str, headers: list[tuple[str, str]]) -> bytes:
    return ("\r\n".join([request_line, *(f"{n}: {v}" for n, v in headers)]) + "\r\n\r\n").encode("latin-1")


class _Reader:
    """Buffered reads on a socket, for following an HTTP response to its end."""

    def __init__(self, sock: socket.socket, buffer: bytes = b""):
        self.sock = sock
        self.buffer = buffer

    def _fill(self) -> bool:
        chunk = self.sock.recv(BUFFER)
        self.buffer += chunk
        return bool(chunk)

    def line(self) -> bytes:
        while b"\r\n" not in self.buffer:
            if not self._fill():
                raise EOFError
        line, _, self.buffer = self.buffer.partition(b"\r\n")
        return line + b"\r\n"

    def until_blank_line(self) -> bytes:
        while b"\r\n\r\n" not in self.buffer:
            if not self._fill():
                raise EOFError
        head, _, self.buffer = self.buffer.partition(b"\r\n\r\n")
        return head + b"\r\n\r\n"

    def copy(self, n: int | None, dst: socket.socket) -> None:
        """Copy ``n`` bytes, or everything up to EOF when ``n`` is None."""
        while n is None or n > 0:
            if not self.buffer and not self._fill():
                if n is None:
                    return
                raise EOFError
            part = self.buffer if n is None else self.buffer[:n]
            self.buffer = self.buffer[len(part) :]
            dst.sendall(part)
            if n is not None:
                n -= len(part)


def _copy_body(reader: _Reader, fields: dict[str, str], dst: socket.socket, until_eof: bool) -> None:
    """Copy one HTTP/1.1 message body, framed by its chunks or its length."""
    if "chunked" in fields.get("transfer-encoding", "").lower():
        while True:
            size_line = reader.line()
            dst.sendall(size_line)
            size = int(size_line.split(b";", 1)[0].strip() or b"0", 16)
            if size == 0:
                # Trailers, then the blank line that ends the body.
                while (line := reader.line()) != b"\r\n":
                    dst.sendall(line)
                dst.sendall(b"\r\n")
                return
            reader.copy(size + 2, dst)  # the chunk and its CRLF
    length = fields.get("content-length")
    if length is not None:
        reader.copy(int(length), dst)
    elif until_eof:
        reader.copy(None, dst)


def _relay_response(upstream: socket.socket, client: socket.socket, head_only: bool) -> None:
    """Copy one HTTP/1.1 response (and any 1xx before it) to the client, up to its end."""
    reader = _Reader(upstream)
    while True:
        status_line, headers = _split_head(reader.until_blank_line())
        hop = ("connection", "keep-alive", "proxy-connection")
        client.sendall(
            _join_head(status_line, [(n, v) for n, v in headers if n.lower() not in hop] + [("Connection", "close")])
        )
        status = int(status_line.split(" ", 2)[1])
        if status >= 200:  # noqa: PLR2004 - 1xx answers come before the real one
            break
    if head_only or status in (204, 304):
        return
    _copy_body(reader, {n.lower(): v for n, v in headers}, client, until_eof=True)


_TLS_HANDSHAKE = 0x16
_CLIENT_HELLO = 0x01
_SERVER_NAME = 0x0000
_TLS_RECORD_MAX = 5 + (1 << 14) + 2048


def tls_server_name(record: bytes) -> str | None:
    """Return the server name (SNI) of a TLS ClientHello record, or None when it names none."""
    try:
        if record[0] != _TLS_HANDSHAKE or record[5] != _CLIENT_HELLO:
            return None
        i = 5 + 4 + 2 + 32  # record header, handshake header, version, random
        i += 1 + record[i]  # session id
        i += 2 + int.from_bytes(record[i : i + 2], "big")  # cipher suites
        i += 1 + record[i]  # compression methods
        end = i + 2 + int.from_bytes(record[i : i + 2], "big")
        i += 2
        while i + 4 <= end:
            kind, size = int.from_bytes(record[i : i + 2], "big"), int.from_bytes(record[i + 2 : i + 4], "big")
            i += 4
            if kind == _SERVER_NAME:
                # server_name_list: length (2), then name_type (1, 0 = host name), length (2), name.
                if record[i + 2] != 0:
                    return None
                length = int.from_bytes(record[i + 3 : i + 5], "big")
                return record[i + 5 : i + 5 + length].decode("ascii")
            i += size
    except (IndexError, UnicodeDecodeError):
        return None
    return None


def _check_server_name(client: socket.socket, rest: bytes, host: str) -> tuple[bytes, str | None]:
    """Read the client's first TLS record; return it and why it may not go on, if it may not.

    A tunnel to port 443 must carry TLS for ``host``: its ClientHello names ``host``, or names
    nothing when ``host`` is an address.
    """
    data = rest
    client.settimeout(15)
    try:
        while len(data) < 5 or len(data) < 5 + int.from_bytes(data[3:5], "big"):  # noqa: PLR2004 - record header
            if (
                (data and data[0] != _TLS_HANDSHAKE)
                or len(data) > _TLS_RECORD_MAX
                or not (chunk := client.recv(BUFFER))
            ):
                break
            data += chunk
    except OSError:
        return data, "no TLS handshake came"
    finally:
        with contextlib.suppress(OSError):
            client.settimeout(None)
    if not data or data[0] != _TLS_HANDSHAKE:
        return data, "not TLS"
    name = tls_server_name(data)
    if name is None:
        return data, None if _ip_literal(host) else "the TLS handshake names no host"
    if name.lower().rstrip(".") != host.lower().rstrip("."):
        return data, f"the TLS handshake is for {name!r}"
    return data, None


def _proxy_password_matches(headers: list[tuple[str, str]], secret: str) -> bool:
    """Whether a request's Proxy-Authorization carries ``secret`` as its password (basic auth)."""
    for name, value in headers:
        if name.lower() != "proxy-authorization":
            continue
        scheme, _, credentials = value.strip().partition(" ")
        if scheme.lower() != "basic":
            return False
        try:
            password = base64.b64decode(credentials.strip(), validate=True).decode().partition(":")[2]
        except (ValueError, UnicodeDecodeError):
            return False
        return hmac.compare_digest(password.encode(), secret.encode())
    return False


def _bad_request(sock: socket.socket) -> None:
    """Answer a request whose target is no host name or address, and close."""
    with contextlib.suppress(OSError):
        sock.sendall(b"HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
    with contextlib.suppress(OSError):
        sock.close()


def _refuse(sock: socket.socket, host: str, why: str) -> None:
    """Answer a refused connection with a reason the agent can read and repeat."""
    body = (
        f"odev blocked the connection to {host}: {why}\n"
        "The AI sandbox only reaches the hosts its profile allows. Ask the user to allow this host "
        "(via Odesk, a prompt, `odev ai-net`, or `odev ai-net allow <host>`), or to add it to "
        "`ai.net_allow` with `odev config`.\n"
    ).encode()
    head = (
        "HTTP/1.1 403 Forbidden\r\nContent-Type: text/plain\r\n"
        f"X-Odev-Blocked: {host}\r\nContent-Length: {len(body)}\r\nConnection: close\r\n\r\n"
    ).encode()
    with contextlib.suppress(OSError):
        sock.sendall(head + body)
    sock.close()


def _refuse_github_write(sock: ssl.SSLSocket, request_line: str) -> None:
    """Answer a GitHub write of a read-only session, with a reason the agent can read and repeat."""
    body = (
        f"odev refused this GitHub request ({request_line.rsplit(' ', 1)[0]}): this session only reads GitHub.\n"
        "It started from content pasted from a web page, which could steer the agent into acting there. "
        "Pushing, opening a pull request or commenting is left to the user: tell them what to do instead.\n"
    ).encode()
    head = (
        "HTTP/1.1 403 Forbidden\r\nContent-Type: text/plain\r\n"
        f"X-Odev-Blocked: github-write\r\nContent-Length: {len(body)}\r\nConnection: close\r\n\r\n"
    ).encode()
    with contextlib.suppress(OSError, ValueError):
        sock.sendall(head + body)
        sock.settimeout(1)
        sock.unwrap()
    with contextlib.suppress(OSError):
        sock.close()


# --- policy ------------------------------------------------------------------


@dataclass
class NetPolicy:
    """Which hosts the sandbox reaches: patterns from the config, plus this session's answers."""

    allow: list[str]
    deny: list[str] = field(default_factory=list)
    grants: dict[str, float | None] = field(default_factory=dict)
    """Hosts allowed by an answer: until a time, or for the whole session (None)."""
    refused: dict[str, float] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)

    @staticmethod
    def _match(host: str, patterns: list[str]) -> bool:
        return any(fnmatch.fnmatchcase(host, p.strip().lower()) for p in patterns if p.strip())

    def decide(self, host: str) -> str:
        """Return 'allow', 'deny' or 'ask' for a host name or address."""
        host = host.lower().rstrip(".")
        now = time.monotonic()
        with self.lock:
            if self._match(host, self.deny):
                return "deny"
            if host in self.grants:
                until = self.grants[host]
                if until is None or until > now:
                    return "allow"
                del self.grants[host]
            if self.refused.get(host, 0) > now:
                return "deny"
        with contextlib.suppress(ValueError):
            # An address is never matched by a pattern: it would bypass the names.
            ipaddress.ip_address(host.strip("[]"))
            return "ask"
        return "allow" if self._match(host, self.allow) else "ask"

    def record(self, host: str, decision: str) -> None:
        """Remember an answer: 'once', 'session', 'always' or 'deny'."""
        host = host.lower().rstrip(".")
        now = time.monotonic()
        with self.lock:
            if decision == "once":
                self.grants[host] = now + ONCE_SECONDS
                self.refused.pop(host, None)
            elif decision in ("session", "always"):
                self.grants[host] = None
                self.refused.pop(host, None)
                if decision == "always" and host not in [p.strip().lower() for p in self.allow]:
                    self.allow.append(host)
            else:
                self.refused[host] = now + DENIED_MEMO_SECONDS

    def revoke(self, host: str) -> bool:
        """Remove a previously granted or allowed host from this session; whether it was an allowed one."""
        host = host.lower().rstrip(".")
        with self.lock:
            self.grants.pop(host, None)
            self.refused.pop(host, None)
            kept = [p for p in self.allow if p.strip().lower() != host]
            was_allowed = len(kept) != len(self.allow)
            self.allow = kept
        return was_allowed

    def active_grants(self) -> list[dict[str, str]]:
        """Return currently active temporary/session grants."""
        now = time.monotonic()
        result: list[dict[str, str]] = []
        with self.lock:
            for host, until in sorted(self.grants.items()):
                if until is None:
                    result.append({"host": host, "scope": "session"})
                elif until > now:
                    result.append({"host": host, "scope": "once"})
        return result


# --- approval ----------------------------------------------------------------


class ApprovalHub:
    """Approval socket: one JSON object per line, both ways.

    To the client (Odesk or ``odev ai-net``): ``{"type": "hello", ...session}``,
    ``{"type": "ask", "id", "host", "port"}``, ``{"type": "settled", "id", "decision"}``,
    ``{"type": "ports", "ports": {"8069": 8069}}``, ``{"type": "granted", "host", "decision"}``.
    From the client: ``{"type": "answer", "id", "decision": "once" | "session" | "always" | "deny"}``
    or ``{"type": "grant", "host", "decision": "once" | "session" | "always"}``.
    """

    def __init__(
        self,
        path: Path,
        hello: Callable[[], dict],
        on_grant: Callable[[str, str], None] | None = None,
        on_revoke: Callable[[str], None] | None = None,
    ):
        self.path = path
        self.hello = hello
        self.on_grant = on_grant
        self.on_revoke = on_revoke
        self.clients: list[socket.socket] = []
        self.pending: dict[str, dict] = {}
        self.lock = threading.Lock()
        # Apart from ``lock``: a client slow to read holds up the messages, never the proxy's state.
        self.send_lock = threading.RLock()
        self.server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.server.bind(str(path))
        os.chmod(path, 0o600)
        self.server.listen(8)
        threading.Thread(target=self._accept, daemon=True).start()

    def close(self) -> None:
        with contextlib.suppress(OSError):
            self.server.close()
        for client in list(self.clients):
            with contextlib.suppress(OSError):
                client.close()

    def _send(self, client: socket.socket, message: dict) -> bool:
        """Send one line, giving up on a client that does not read it within ``SEND_TIMEOUT``.

        Every connection of the sandbox notifies the clients: one that stopped reading (a hung
        Odesk, a ``nc -U`` left open) must not block them all. It is dropped instead.
        """
        with self.send_lock:
            if _send_within(client, (json.dumps(message) + "\n").encode(), SEND_TIMEOUT):
                return True
        with contextlib.suppress(OSError):
            client.shutdown(socket.SHUT_RDWR)
        return False

    def notify(self, message: dict) -> None:
        with self.lock:
            clients = list(self.clients)
        dropped = [c for c in clients if not self._send(c, message)]
        if dropped:
            with self.lock:
                self.clients = [c for c in self.clients if c not in dropped]

    def _accept(self) -> None:
        _accept_forever(self.server, self._serve)

    def _serve(self, client: socket.socket) -> None:
        try:
            _bound_sends(client, SEND_BLOCK)
            self._welcome(client)
        except Exception:  # noqa: BLE001 - one client failing must not stop the others from connecting
            with contextlib.suppress(OSError):
                client.close()
            return
        self._read(client)

    def _welcome(self, client: socket.socket) -> None:
        """Send the session and the pending asks, before any message that comes after them."""
        with self.send_lock:
            hello = {"type": "hello", **self.hello()}
            with self.lock:
                asks = [ask["message"] for ask in self.pending.values()]
                self.clients.append(client)
            for message in (hello, *asks):
                if not self._send(client, message):
                    break

    def _read(self, client: socket.socket) -> None:
        # The session may end, and close the client, while a line is being read.
        with contextlib.suppress(OSError, ValueError), client.makefile("r", encoding="utf-8") as lines:
            for line in lines:
                with contextlib.suppress(ValueError, KeyError, TypeError):
                    message = json.loads(line)
                    msg_type = message.get("type")
                    if msg_type == "answer":
                        self._settle(message["id"], message["decision"])
                    elif msg_type == "grant":
                        self._handle_grant(client, str(message["host"]), str(message.get("decision", "session")))
                    elif msg_type == "revoke":
                        self._handle_revoke(client, str(message["host"]))
        with self.lock:
            self.clients = [c for c in self.clients if c is not client]

    def _handle_revoke(self, client: socket.socket, host: str) -> None:
        host = host.strip().lower().rstrip(".")
        if not valid_grant(host):
            return
        if self.on_revoke:
            self.on_revoke(host)
        self._send(client, {"type": "revoked", "host": host})

    def _handle_grant(self, client: socket.socket, host: str, decision: str) -> None:
        host = host.strip().lower().rstrip(".")
        if not valid_grant(host) or decision not in ("once", "session", "always"):
            return
        if self.on_grant:
            self.on_grant(host, decision)
        with self.lock:
            matching = [
                ask_id for ask_id, a in self.pending.items() if a["message"]["host"].lower().rstrip(".") == host
            ]
        for ask_id in matching:
            self._settle(ask_id, decision)
        self._send(client, {"type": "granted", "host": host, "decision": decision})

    def answer(self, ask_id: str, decision: str) -> None:
        """Settle a pending ask from an in-process prompter (desktop notification or tmux)."""
        self._settle(ask_id, decision)

    def _settle(self, ask_id: str, decision: str) -> None:
        if decision not in ("once", "session", "always", "deny"):
            decision = "deny"
        with self.lock:
            ask = self.pending.pop(ask_id, None)
        if ask:
            ask["decision"] = decision
            ask["event"].set()
            self.notify({"type": "settled", "id": ask_id, "decision": decision})

    @property
    def listening(self) -> bool:
        with self.lock:
            return bool(self.clients)

    def ask(self, host: str, port: int, on_fresh: Callable[[str], None] | None = None) -> str:
        """Ask the connected clients (and an optional local prompter) about a host."""
        with self.lock:
            # A client opening several connections at once is asked once.
            ask = next((a for a in self.pending.values() if a["message"]["host"] == host), None)
            if ask is None:
                ask_id = uuid.uuid4().hex[:8]
                ask = {
                    "event": threading.Event(),
                    "decision": "deny",
                    "message": {"type": "ask", "id": ask_id, "host": host, "port": port},
                }
                self.pending[ask_id] = ask
                fresh = True
            else:
                ask_id = ask["message"]["id"]
                fresh = False
        if fresh:
            self.notify(ask["message"])
            if on_fresh is not None:
                on_fresh(ask_id)
        if not ask["event"].wait(ASK_TIMEOUT):
            self._settle(ask_id, "deny")
        return ask["decision"]


# --- local prompters (used when Odesk / `odev ai-net` is not connected) ------

Prompter = Callable[[str, int, str, float], str]


@functools.lru_cache(maxsize=1)
def _notify_send_supports_actions() -> bool:
    """Return True when ``notify-send`` is installed and supports ``--action``."""
    binary = shutil.which("notify-send")
    if not binary:
        return False
    try:
        res = subprocess.run(  # noqa: S603 - fixed system binary
            [binary, "--help"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return "--action" in (res.stdout + res.stderr)


def _prompt_notify_send(host: str, port: int, profile: str, timeout: float) -> str:
    """Ask the user with a desktop notification carrying action buttons."""
    title = f"odev ai{f' ({profile})' if profile else ''}: allow {host}?"
    body = f"The sandboxed agent wants to connect to {host}:{port}."
    cmd = [
        "notify-send",
        "--app-name=odev ai",
        f"--expire-time={int(timeout * 1000)}",
        "--action=once=Once (2 min)",
        "--action=session=Session",
        "--action=always=Always",
        "--action=deny=Deny",
        title,
        body,
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout + 2, check=False)  # noqa: S603
    except (OSError, subprocess.SubprocessError):
        return "deny"
    choice = res.stdout.strip()
    return choice if choice in ("once", "session", "always", "deny") else "deny"


_TMUX_PROMPT_SCRIPT = """
import select, sys, termios, tty
host, port, profile, timeout, out_path = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), sys.argv[5]
label = f" ({profile})" if profile else ""
print(f"\\n  odev ai{label} — network request\\n")
print(f"  Host: {host}:{port}\\n")
print("  [o] Once (2 min)   [s] Session   [a] Always   [d] Deny\\n", flush=True)
choices = {"o": "once", "s": "session", "a": "always", "d": "deny"}
decision = "deny"
fd = sys.stdin.fileno()
old = termios.tcgetattr(fd)
try:
    tty.setraw(fd)
    ready, _, _ = select.select([fd], [], [], timeout)
    if ready:
        ch = sys.stdin.read(1).lower()
        decision = choices.get(ch, "deny")
finally:
    termios.tcsetattr(fd, termios.TCSADRAIN, old)
with open(out_path, "w") as f:
    f.write(decision)
""".strip()


def _prompt_tmux(host: str, port: int, profile: str, timeout: float) -> str:
    """Ask the user in a tmux popup over the agent without disturbing its terminal."""
    fd, out_path = tempfile.mkstemp(prefix="odev-net-tmux-")
    os.close(fd)
    try:
        cmd = [
            "tmux",
            "display-popup",
            "-E",
            "-w",
            "62",
            "-h",
            "10",
            "-T",
            " odev ai network ",
            sys.executable,
            "-c",
            _TMUX_PROMPT_SCRIPT,
            host,
            str(port),
            profile,
            str(timeout),
            out_path,
        ]
        subprocess.run(cmd, capture_output=True, text=True, timeout=timeout + 5, check=False)  # noqa: S603
        choice = Path(out_path).read_text().strip()
    except (OSError, subprocess.SubprocessError):
        return "deny"
    else:
        return choice if choice in ("once", "session", "always", "deny") else "deny"
    finally:
        with contextlib.suppress(OSError):
            os.unlink(out_path)


def _prompt_osascript(host: str, port: int, profile: str, timeout: float) -> str:
    """Ask the user with a macOS dialog."""
    label = f" ({profile})" if profile else ""
    text = f"odev ai{label} wants to connect to {host}:{port}."
    # The text is an argument, never part of the script: a quote in it cannot end the string.
    script = (
        "on run argv\n"
        'display dialog (item 1 of argv) with title "odev ai network" '
        f'buttons {{"Deny", "Once", "Session"}} default button "Deny" giving up after {int(timeout)}\n'
        "end run"
    )
    binary = shutil.which("osascript")
    if not binary:
        return "deny"
    try:
        res = subprocess.run(  # noqa: S603 - fixed system binary
            [binary, "-e", script, text], capture_output=True, text=True, timeout=timeout + 2, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return "deny"
    out = res.stdout
    if "button returned:Once" in out:
        return "once"
    if "button returned:Session" in out:
        return "session"
    return "deny"


def detect_local_prompter() -> Prompter | None:
    """Pick the best local approval prompt when no socket client (Odesk / `odev ai-net`) is open."""
    if os.environ.get("TMUX") and shutil.which("tmux"):
        return _prompt_tmux
    if (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")) and _notify_send_supports_actions():
        return _prompt_notify_send
    if sys.platform == "darwin" and shutil.which("osascript"):
        return _prompt_osascript
    return None


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def discover_sessions() -> list[dict]:
    """Return the descriptors of every live AI network session on this machine."""
    root = runtime_root()
    if not _is_private_dir(root):
        return []
    sessions: list[dict] = []
    for path in sorted(root.glob("*.json")):
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict):
            continue
        approve = data.get("approve")
        pid = data.get("pid", 0)
        if not approve or not Path(approve).exists() or not _pid_alive(int(pid)):
            continue
        sessions.append(data)
    return sessions


def grant_host(host: str, decision: str = "session") -> int:
    """Send a host grant to every live sandbox session; return how many acknowledged it."""
    notified = 0
    payload = (json.dumps({"type": "grant", "host": host, "decision": decision}) + "\n").encode()
    for session in discover_sessions():
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
                sock.settimeout(3)
                sock.connect(session["approve"])
                sock.sendall(payload)
                with sock.makefile("r", encoding="utf-8") as lines:
                    for line in lines:
                        msg = json.loads(line)
                        if msg.get("type") == "granted":
                            notified += 1
                            break
        except (OSError, ValueError):
            continue
    return notified


# --- GitHub ------------------------------------------------------------------


class SessionCA:
    """A certificate authority made for one session, to open GitHub's TLS in the proxy.

    Its certificate is what the sandbox trusts on top of the system's; its key stays in
    this process. Certificates last two days: a session that runs longer is restarted.
    """

    def __init__(self, key_dir: Path):
        from cryptography import x509  # noqa: PLC0415 - only a session with a GitHub token needs it
        from cryptography.hazmat.primitives import hashes, serialization  # noqa: PLC0415
        from cryptography.hazmat.primitives.asymmetric import ec  # noqa: PLC0415
        from cryptography.x509.oid import NameOID  # noqa: PLC0415

        self._x509, self._hashes, self._serialization, self._ec, self._oid = x509, hashes, serialization, ec, NameOID
        self.key_dir = key_dir
        self.key = ec.generate_private_key(ec.SECP256R1())
        name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "odev AI sandbox session CA")])
        now = datetime.datetime.now(datetime.UTC)
        self.cert = (
            x509.CertificateBuilder()
            .subject_name(name)
            .issuer_name(name)
            .public_key(self.key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - datetime.timedelta(minutes=5))
            .not_valid_after(now + datetime.timedelta(days=2))
            .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
            .add_extension(
                x509.KeyUsage(
                    digital_signature=True,
                    key_cert_sign=True,
                    crl_sign=True,
                    content_commitment=False,
                    key_encipherment=False,
                    data_encipherment=False,
                    key_agreement=False,
                    encipher_only=False,
                    decipher_only=False,
                ),
                critical=True,
            )
            .sign(self.key, hashes.SHA256())
        )
        self._contexts: dict[str, ssl.SSLContext] = {}
        self._lock = threading.Lock()

    @property
    def pem(self) -> bytes:
        return self.cert.public_bytes(self._serialization.Encoding.PEM)

    def write_bundle(self, path: Path) -> None:
        """Write the system CAs followed by this session's, for the sandbox to trust."""
        system = next((Path(p) for p in SYSTEM_CA_BUNDLES if Path(p).is_file()), None)
        if system is None and (cafile := ssl.get_default_verify_paths().cafile):
            system = Path(cafile)
        data = system.read_bytes() if system else b""
        path.write_bytes(data.rstrip(b"\n") + b"\n" + self.pem)

    def server_context(self, host: str) -> ssl.SSLContext:
        """Return a TLS server context presenting a certificate for ``host``."""
        with self._lock:
            if host in self._contexts:
                return self._contexts[host]
            x509, serialization = self._x509, self._serialization
            key = self._ec.generate_private_key(self._ec.SECP256R1())
            now = datetime.datetime.now(datetime.UTC)
            cert = (
                x509.CertificateBuilder()
                .subject_name(x509.Name([x509.NameAttribute(self._oid.COMMON_NAME, host)]))
                .issuer_name(self.cert.subject)
                .public_key(key.public_key())
                .serial_number(x509.random_serial_number())
                .not_valid_before(now - datetime.timedelta(minutes=5))
                .not_valid_after(now + datetime.timedelta(days=2))
                .add_extension(x509.SubjectAlternativeName([x509.DNSName(host)]), critical=False)
                .add_extension(x509.ExtendedKeyUsage([x509.oid.ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
                .sign(self.key, self._hashes.SHA256())
            )
            # load_cert_chain reads files: written in the host-only folder, gone right after.
            fd, pem_path = tempfile.mkstemp(dir=self.key_dir, suffix=".pem")
            try:
                with os.fdopen(fd, "wb") as f:
                    f.write(
                        key.private_bytes(
                            serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
                        )
                    )
                    f.write(cert.public_bytes(serialization.Encoding.PEM))
                    f.write(self.pem)
                context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
                context.load_cert_chain(pem_path)
            finally:
                os.unlink(pem_path)
            # One request per connection, rewritten as a whole: HTTP/1.1 only.
            context.set_alpn_protocols(["http/1.1"])
            self._contexts[host] = context
            return context


def _github_authorization(host: str, token: str) -> str:
    """The Authorization header GitHub expects from a token, for the API or for git."""
    if host == "github.com":
        # git smart HTTP: basic auth, any user name.
        return "Basic " + base64.b64encode(f"x-access-token:{token}".encode()).decode()
    return f"Bearer {token}"


def _carries_placeholder(authorization: str) -> bool:
    """Whether an Authorization header holds the placeholder odev gave the sandbox, in any form.

    `gh` sends ``token <t>``, other clients ``Bearer <t>``, and git basic auth with the
    placeholder as its password.
    """
    scheme, _, credentials = authorization.strip().partition(" ")
    credentials = credentials.strip()
    if scheme.lower() in ("bearer", "token"):
        return credentials == PLACEHOLDER_TOKEN
    if scheme.lower() == "basic":
        try:
            decoded = base64.b64decode(credentials, validate=True).decode()
        except (ValueError, UnicodeDecodeError):
            return False
        return decoded.partition(":")[2] == PLACEHOLDER_TOKEN
    return False


def _github_request_authorization(host: str, sent: str | None, token: str | None) -> str | None:
    """The Authorization header to send GitHub, from the one the client ``sent``.

    Only the placeholder is swapped for the token. A request without one stays anonymous,
    and one with a token of its own (Copilot signing in with its own account) keeps it:
    odev's token goes on no request that did not ask for it.
    """
    if sent is None:
        return None
    if _carries_placeholder(sent):
        return _github_authorization(host, token) if token else None
    return sent


def _bound_sends(sock: socket.socket, seconds: float) -> None:
    """Make a send on ``sock`` give up after ``seconds``, leaving its reads blocking.

    macOS ignores ``MSG_DONTWAIT`` on a blocking Unix socket: a send to a client that stopped
    reading would block, holding the lock every other message waits for. ``O_NONBLOCK`` is not an
    option: it is the descriptor's, and another thread reads the same socket blocking.
    """
    whole = int(seconds)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDTIMEO, struct.pack("ll", whole, int((seconds - whole) * 1e6)))


def _send_within(sock: socket.socket, data: bytes, timeout: float) -> bool:
    """Send all of ``data`` within ``timeout`` seconds, without ever blocking past it."""
    deadline = time.monotonic() + timeout
    view = memoryview(data)
    while view:
        try:
            view = view[sock.send(view, socket.MSG_DONTWAIT) :]
        except BlockingIOError:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not select.select([], [sock], [], remaining)[1]:
                return False
        except OSError:
            return False
    return True


# --- ports -------------------------------------------------------------------


def _replace_file(path: Path, text: str) -> None:
    """Write ``path`` in a folder the sandbox can write to, without writing through what it put there.

    A plain write follows a symlink the sandbox put in place of the file (to ``~/.bashrc``,
    say), and the host would overwrite its target. A new file made with ``O_EXCL`` (which
    never follows a symlink) then renamed over the name only ever replaces the entry itself.
    """
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        os.fchmod(fd, 0o644)
        with os.fdopen(fd, "w") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


_STATE = 3
"""Column of the connection state in /proc/net/tcp."""


def listening_ports(pid: int) -> set[int]:
    """Return the TCP ports listened on in the network namespace of ``pid``.

    The sandbox has a loopback only, so every listening socket in it is one a host
    browser may want to open.
    """
    ports: set[int] = set()
    for name in ("tcp", "tcp6"):
        try:
            lines = Path(f"/proc/{pid}/net/{name}").read_text().splitlines()[1:]
        except OSError:
            continue
        for line in lines:
            fields = line.split()
            if len(fields) > _STATE and fields[_STATE] == "0A":  # TCP_LISTEN
                port = int(fields[1].rsplit(":", 1)[1], 16)
                if port < EPHEMERAL_PORT_START:
                    ports.add(port)
    return ports


def _stop_listening(server: socket.socket) -> None:
    """Close ``server`` and free its port at once.

    A thread blocked in ``accept`` keeps a closed socket listening until the next connection:
    ``shutdown`` wakes it up first, otherwise the port stays taken for the rest of the run.
    """
    with contextlib.suppress(OSError):
        server.shutdown(socket.SHUT_RDWR)
    with contextlib.suppress(OSError):
        server.close()


class PortPublisher:
    """Mirror on the host's 127.0.0.1 the ports the sandbox listens on."""

    def __init__(self, info_file: Path, in_sock: Path, exclude: set[int], on_change: Callable[[dict[int, int]], None]):
        self.info_file = info_file
        self.in_sock = in_sock
        self.exclude = exclude
        self.on_change = on_change
        self.published: dict[int, tuple[int, socket.socket]] = {}
        # `mapping` is read from other threads (the approval hub's hello) while `_watch` changes it.
        self.lock = threading.Lock()
        self.stopped = threading.Event()
        threading.Thread(target=self._watch, daemon=True).start()

    @property
    def mapping(self) -> dict[int, int]:
        with self.lock:
            return {inner: outer for inner, (outer, _) in self.published.items()}

    def stop(self) -> None:
        self.stopped.set()
        with self.lock:
            servers = [server for _, server in self.published.values()]
            self.published.clear()
        for server in servers:
            _stop_listening(server)

    def _pid(self) -> int | None:
        with contextlib.suppress(OSError, ValueError, KeyError):
            return int(json.loads(self.info_file.read_text())["child-pid"])
        return None

    def _watch(self) -> None:
        pid = None
        while not self.stopped.wait(1):
            pid = pid or self._pid()
            if pid is None:
                continue
            if not Path(f"/proc/{pid}").exists():
                return
            current = listening_ports(pid) - self.exclude
            if self._sync(current):
                self.on_change(self.mapping)

    def _sync(self, current: set[int]) -> bool:
        """Publish the new ports and close the ones gone; whether anything changed."""
        changed = False
        with self.lock:
            if self.stopped.is_set():
                return False
            for port in current - self.published.keys():
                if (server := self._bind(port)) is not None:
                    self.published[port] = (server.getsockname()[1], server)
                    threading.Thread(target=self._accept, args=(port, server), daemon=True).start()
                    changed = True
            for port in set(self.published) - current:
                _stop_listening(self.published.pop(port)[1])
                changed = True
        return changed

    @staticmethod
    def _bind(port: int) -> socket.socket | None:
        """Listen on the host's loopback, on ``port`` or the next free one."""
        for candidate in range(port, min(port + 20, 65536)):
            with contextlib.suppress(OSError):
                return socket.create_server(("127.0.0.1", candidate))
        return None

    def _accept(self, port: int, server: socket.socket) -> None:
        _accept_forever(server, functools.partial(self._forward, port))

    def _forward(self, port: int, client: socket.socket) -> None:
        inner = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            inner.connect(str(self.in_sock))
            inner.sendall(f"{port}\n".encode())
        except OSError:
            client.close()
            inner.close()
            return
        _splice(client, inner)


# --- the proxy ---------------------------------------------------------------


class NetSession:
    """Everything the network of one sandboxed run needs, started and stopped together.

    ``shared_dir`` is mounted read-write in the sandbox at the same path: the proxy and
    relay sockets, the relay script, the CA bundle and the port mapping. ``host_dir``
    (approval socket, session file, bwrap's info file) is not.
    """

    def __init__(  # noqa: PLR0913 - one session, its whole configuration
        self,
        *,
        profile: str,
        allow: list[str],
        deny: list[str],
        github_token: str | None,
        cwd: str,
        on_always: Callable[[str], None],
        on_remove_always: Callable[[str], None] | None = None,
        github_token_for_org: Callable[[str | None], str | None] | None = None,
        github_home_org: str | None = None,
        github_read_only: bool = False,
        audit: bool = False,
        interactive: bool = True,
        prompter: Prompter | None = None,
        loopback: bool = False,
    ):
        self.id = uuid.uuid4().hex[:12]
        self.profile = profile
        self.cwd = cwd
        self.on_always = on_always
        self.on_remove_always = on_remove_always
        self.github_token = github_token
        self.github_token_for_org = github_token_for_org
        # The organisation of the folder: its token goes along without asking.
        self.github_home_org = github_home_org.lower() if github_home_org else None
        # No write to GitHub, whoever's token: the run started from content written by others.
        self.github_read_only = github_read_only
        # The organisation of the latest GitHub request that named one, once allowed: a request
        # that names none (`gh`'s GraphQL mutations, `/user`) most likely follows it.
        self.last_github_org: str | None = None
        self._org_lock = threading.Lock()
        self.audit = audit
        self.interactive = interactive
        self.prompter = prompter
        self.policy = NetPolicy(allow=allow, deny=deny)
        self.blocked: dict[str, int] = {}
        self.audited: dict[str, int] = {}
        self.history: list[dict] = []
        self._history_lock = threading.Lock()

        root = _private_runtime_root()
        # Short: a Unix socket path is limited to about a hundred bytes.
        self.host_dir = root / self.id
        self.host_dir.mkdir(mode=0o700)
        self.shared_dir = Path(tempfile.mkdtemp(prefix="odev-ai-net-"))
        # Locked for as long as the session runs: each `odev ai` that starts deletes the
        # `odev-ai-*` folders of earlier runs that nobody holds, and without this one the
        # agent's every connection would be dropped until it is restarted.
        self._claim = os.open(self.shared_dir, os.O_RDONLY)
        fcntl.flock(self._claim, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.out_sock = self.shared_dir / "proxy.sock"
        self.in_sock = self.shared_dir / "ports.sock"
        self.relay_script = self.shared_dir / "netrelay.py"
        self.ca_bundle = self.shared_dir / "ca-bundle.pem"
        self.ports_file = self.shared_dir / "ports.json"
        self.info_file = self.host_dir / "bwrap-info.json"
        self.session_file = root / f"{self.id}.json"
        self.log_file = self.host_dir / "net.log"

        shutil.copyfile(Path(__file__).with_name("netrelay.py"), self.relay_script)
        # Always: GitHub's TLS is opened to see where a request writes, token or not.
        self.ca = SessionCA(self.host_dir)
        self.ca.write_bundle(self.ca_bundle)

        self.hub = ApprovalHub(
            self.host_dir / "approve.sock",
            self._describe,
            on_grant=self._grant,
            on_revoke=self._revoke,
        )
        self.server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.server.bind(str(self.out_sock))
        self.server.listen(128)
        threading.Thread(target=self._accept, daemon=True).start()
        # Without a network namespace of its own (macOS), the sandbox reaches the proxy on the
        # host's loopback, where any program of the machine could too: a password of the
        # session's, in the proxy URL the agent gets, keeps them out.
        self.loopback_server, self.loopback_secret, self.proxy_port = None, "", RELAY_PORT
        if loopback:
            self._listen_on_loopback()
        self.publisher = PortPublisher(self.info_file, self.in_sock, {RELAY_PORT}, self._ports_changed)
        self._write_session_file()
        self._stopped = threading.Event()
        threading.Thread(target=self._keep_fresh, daemon=True).start()

    # --- what the sandbox gets ---

    def env(self, *, export_github_token: bool = True) -> dict[str, str]:
        """Environment for the sandbox: every client through the relay."""
        credentials = f"odev:{self.loopback_secret}@" if self.loopback_secret else ""
        proxy = f"http://{credentials}127.0.0.1:{self.proxy_port}"
        env = {
            **dict.fromkeys(("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"), proxy),
            "NO_PROXY": "localhost,127.0.0.1,::1",
            "no_proxy": "localhost,127.0.0.1,::1",
        }
        if not self.loopback_server:
            # On the host's own loopback, a port the agent listens on is already the host's.
            env["ODEV_AI_NET_PORTS"] = str(self.ports_file)
        if self.ca:
            bundle = str(self.ca_bundle)
            env.update(
                {
                    # Go (gh), OpenSSL, git, Python requests and Node all trust the bundle.
                    "SSL_CERT_FILE": bundle,
                    "GIT_SSL_CAINFO": bundle,
                    "REQUESTS_CA_BUNDLE": bundle,
                    "NODE_EXTRA_CA_CERTS": bundle,
                }
            )
        if self.github_token or self.github_token_for_org:
            # git asks a credential helper before its first push: give it the placeholder.
            env.update(
                {
                    "GIT_CONFIG_COUNT": "1",
                    "GIT_CONFIG_KEY_0": "credential.https://github.com.helper",
                    "GIT_CONFIG_VALUE_0": (
                        f"!f() {{ echo username=x-access-token; echo password={PLACEHOLDER_TOKEN}; }}; f"
                    ),
                }
            )
            if export_github_token:
                env.update({"GH_TOKEN": PLACEHOLDER_TOKEN, "GITHUB_TOKEN": PLACEHOLDER_TOKEN})
            else:
                # An agent that reads GH_TOKEN as its own login (Copilot) must not get the
                # placeholder there: `gh` gets it from a config of its own instead.
                env["GH_CONFIG_DIR"] = str(self._placeholder_gh_config())
        return env

    def _placeholder_gh_config(self) -> Path:
        """A `gh` config folder, in the sandbox's shared folder, logged in with the placeholder."""
        gh_dir = self.shared_dir / "gh"
        gh_dir.mkdir(exist_ok=True)
        (gh_dir / "hosts.yml").write_text(
            "github.com:\n"
            "    users:\n"
            "        x-access-token:\n"
            f"            oauth_token: {PLACEHOLDER_TOKEN}\n"
            "    git_protocol: https\n"
            f"    oauth_token: {PLACEHOLDER_TOKEN}\n"
            "    user: x-access-token\n"
        )
        # Marked as migrated already: otherwise `gh` first asks GitHub whose token it is, and stops.
        (gh_dir / "config.yml").write_text('version: "1"\n')
        return gh_dir

    def wrap(self, agent_cmd: list[str]) -> list[str]:
        """Run the agent behind the relay, with the system Python; as is on the host's loopback."""
        if self.loopback_server:
            return agent_cmd
        python = shutil.which("python3", path="/usr/bin:/bin") or "python3"
        return [
            python,
            "-I",
            str(self.relay_script),
            "--port",
            str(RELAY_PORT),
            "--out-sock",
            str(self.out_sock),
            "--in-sock",
            str(self.in_sock),
            "--",
            *agent_cmd,
        ]

    def note(self) -> str:
        """What the agent is told about its network."""
        return (
            "Network: only the hosts the user allowed are reachable, through the proxy set in HTTPS_PROXY; "
            "a refused host answers 403 with the reason, ask the user to allow it rather than working around it. "
            "A port you listen on (an Odoo server, say) is published on the user's 127.0.0.1, on the same port "
            f"when it is free: the mapping is in {self.ports_file}."
        )

    # --- lifecycle ---

    def stop(self) -> None:
        self._stopped.set()
        self.publisher.stop()
        if self.loopback_server:
            with contextlib.suppress(OSError):
                self.loopback_server.close()
        self.hub.close()
        with contextlib.suppress(OSError):
            self.server.close()
        self.session_file.unlink(missing_ok=True)
        shutil.rmtree(self.host_dir, ignore_errors=True)
        shutil.rmtree(self.shared_dir, ignore_errors=True)
        with contextlib.suppress(OSError):
            os.close(self._claim)

    def _keep_fresh(self) -> None:
        """Touch the session's files every hour while it runs.

        The system empties its temporary folders of what nobody touched for some days (10 in
        Fedora's /tmp, 3 on macOS), Unix sockets included: the relay would then find no proxy,
        and every connection of the agent would be dropped until it is restarted.
        """
        while not self._stopped.wait(KEEP_FRESH_SECONDS):
            self.touch()

    def touch(self) -> None:
        """Mark the session's folders and files as used now."""
        for folder in (self.shared_dir, self.host_dir):
            with contextlib.suppress(OSError):
                for path in (folder, *folder.iterdir(), self.session_file):
                    with contextlib.suppress(OSError):
                        os.utime(path)

    def _describe(self) -> dict:
        with self._history_lock:
            history = list(self.history)
        return {
            "id": self.id,
            "pid": os.getpid(),
            "profile": self.profile,
            "cwd": self.cwd,
            "approve": str(self.host_dir / "approve.sock"),
            "ports": {str(k): v for k, v in self.publisher.mapping.items()} if hasattr(self, "publisher") else {},
            "github": bool(self.github_token or self.github_token_for_org),
            "audit": self.audit,
            "allow": list(self.policy.allow),
            "deny": list(self.policy.deny),
            "grants": self.policy.active_grants(),
            "history": history,
        }

    def _write_session_file(self) -> None:
        tmp = self.session_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._describe()))
        os.chmod(tmp, 0o600)
        tmp.replace(self.session_file)

    def _ports_changed(self, mapping: dict[int, int]) -> None:
        ports = {str(k): v for k, v in mapping.items()}
        _replace_file(self.ports_file, json.dumps(ports))
        self._write_session_file()
        self.hub.notify({"type": "ports", "ports": ports})
        self._log(f"ports {ports}")

    def _log(self, line: str) -> None:
        with contextlib.suppress(OSError), self.log_file.open("a") as f:
            f.write(f"{time.strftime('%H:%M:%S')} {line}\n")

    # --- connections ---

    def _accept(self) -> None:
        _accept_forever(self.server, self._handle)

    def _record_event(self, kind: str, host: str, port: int, source: str) -> None:
        entry = {"ts": time.strftime("%H:%M:%S"), "kind": kind, "host": host, "port": port, "source": source}
        with self._history_lock:
            self.history.append(entry)
            if len(self.history) > MAX_HISTORY:
                del self.history[:-MAX_HISTORY]
        self.hub.notify({"type": "event", **entry})

    def _notify_rules(self) -> None:
        self.hub.notify(
            {
                "type": "rules",
                "allow": list(self.policy.allow),
                "deny": list(self.policy.deny),
                "grants": self.policy.active_grants(),
            }
        )

    def _grant(self, host: str, decision: str) -> None:
        self.policy.record(host, decision)
        if decision == "always":
            with contextlib.suppress(Exception):
                self.on_always(host)
        self._log(f"grant {decision} {host}")
        self._notify_rules()

    def _revoke(self, host: str) -> None:
        # A grant for this session only is not in the config: nothing to remove there.
        if self.policy.revoke(host) and self.on_remove_always:
            with contextlib.suppress(Exception):
                self.on_remove_always(host)
        self._log(f"revoke {host}")
        self._notify_rules()

    def _run_prompter(self, prompter: Prompter, ask_id: str, host: str, port: int) -> None:
        try:
            choice = prompter(host, port, self.profile, ASK_TIMEOUT)
        except Exception:  # noqa: BLE001 - a broken prompter must not crash the proxy
            choice = "deny"
        self.hub.answer(ask_id, choice)

    def _authorize(self, host: str, port: int) -> tuple[bool, str]:
        # An allowed name is allowed for the web (80, 443): any other port of it is asked about,
        # and the answer kept for that port only.
        key = host if port in (80, 443) or "/" in host else f"{host}:{port}"
        decision = self.policy.decide(key)
        source, why = "rule", "denied by the configuration"
        if decision == "ask" and self.audit and (_local_name(host) or (_ip_literal(host) and _inside(host))):
            # Audit lets the rest through unasked, never the host or its networks, by address or
            # by name: `localhost` is connected to as asked (see `_connect_upstream`).
            decision, why = "deny", "the host or its networks, never let through by audit"
        elif decision == "ask" and self.audit:
            self.audited[host] = self.audited.get(host, 0) + 1
            self._log(f"audit {host}:{port}")
            self._record_event("audit", host, port, "audit")
            return True, ""
        elif decision == "ask":
            decision, source, why = self._ask(host, port, key)
        self._log(f"{decision} {host}:{port}")
        self._record_event(decision, host, port, source)
        if decision != "allow":
            self.blocked[host] = self.blocked.get(host, 0) + 1
        return decision == "allow", why

    def _ask(self, host: str, port: int, key: str) -> tuple[str, str, str]:
        """Ask the user about ``host`` (through Odesk, `odev ai-net` or a local prompt); return
        the decision, its source, and why when refused. The answer is remembered for ``key``.
        """
        if self.hub.listening:
            answer = self.hub.ask(host, port)
        else:
            prompter = (
                self.prompter if self.prompter is not None else (detect_local_prompter() if self.interactive else None)
            )
            if prompter is None:
                self.policy.record(key, "deny")
                return (
                    "deny",
                    "no-client",
                    "not in the allowed hosts, and no approval client is available "
                    "(open Odesk, run `odev ai-net`, or allow it with `odev ai-net allow <host>`)",
                )
            answer = self.hub.ask(
                host,
                port,
                on_fresh=lambda ask_id: threading.Thread(
                    target=self._run_prompter, args=(prompter, ask_id, host, port), daemon=True
                ).start(),
            )
        self.policy.record(key, answer)
        if answer == "always":
            with contextlib.suppress(Exception):
                self.on_always(key)
        if answer != "deny":
            self._notify_rules()
        return ("deny" if answer == "deny" else "allow"), answer, "the user refused it, or did not answer"

    def _listen_on_loopback(self) -> None:
        """Serve the proxy on a free port of the host's loopback, behind a password of the session's."""
        self.loopback_secret = secrets.token_urlsafe(24)
        self.loopback_server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.loopback_server.bind(("127.0.0.1", 0))
        self.loopback_server.listen(128)
        self.proxy_port = self.loopback_server.getsockname()[1]
        threading.Thread(
            target=_accept_forever, args=(self.loopback_server, self._handle_loopback), daemon=True
        ).start()

    def _handle_loopback(self, client: socket.socket) -> None:
        """Serve a client of the loopback port: only one that gives the session's password."""
        self._handle(client, secret=self.loopback_secret)

    def _handle(self, client: socket.socket, secret: str = "") -> None:
        try:
            head, rest = _read_head(client)
            if not head:
                client.close()
                return
            request_line, headers = _split_head(head)
            if secret and not _proxy_password_matches(headers, secret):
                with contextlib.suppress(OSError):
                    client.sendall(
                        b"HTTP/1.1 407 Proxy Authentication Required\r\n"
                        b'Proxy-Authenticate: Basic realm="odev"\r\nContent-Length: 0\r\nConnection: close\r\n\r\n'
                    )
                client.close()
                return
            method, target, _version = [*request_line.split(" ", 2), "", ""][:3]
            if method == "CONNECT":
                self._connect(client, target, rest)
            else:
                self._forward_plain(client, request_line, headers, rest)
        except Exception as e:  # noqa: BLE001 - one broken connection must not stop the proxy
            self._log(f"error {e!r}")
            with contextlib.suppress(OSError):
                client.close()

    def _connect(self, client: socket.socket, target: str, rest: bytes) -> None:
        host, _, port_text = target.rpartition(":")
        host = host.strip("[]")
        if not valid_host(host) or not port_text.isdigit():
            _bad_request(client)
            return
        port = int(port_text)
        allowed, why = self._authorize(host, port)
        if not allowed:
            _refuse(client, host, why)
            return
        if self.ca and host in GITHUB_HOSTS and port == 443:  # noqa: PLR2004 - HTTPS
            if rest:
                # The TLS is opened here, on the socket: bytes the client sent along with the
                # CONNECT, before the 200, would never reach the handshake and it would hang.
                self._log(f"refused {host}: data sent before the tunnel was open")
                with contextlib.suppress(OSError):
                    client.sendall(b"HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                client.close()
                return
            client.sendall(b"HTTP/1.1 200 Connection Established\r\n\r\n")
            self._github(client, host)
            return
        try:
            upstream = _connect_upstream(host, port, timeout=15)
        except OSError as e:
            self._log(f"connect-error {host}:{port} {e!r}")
            self._record_event("error", host, port, type(e).__name__)
            with contextlib.suppress(OSError):
                client.sendall(b"HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
            client.close()
            return
        upstream.settimeout(None)
        _tune_tcp(upstream)
        client.sendall(b"HTTP/1.1 200 Connection Established\r\n\r\n")
        if port == 443:  # noqa: PLR2004 - HTTPS
            # The tunnel is for the host that was allowed: a TLS opened to another name (a site
            # sharing a CDN with it) would reach that one instead.
            rest, why = _check_server_name(client, rest, host)
            if why:
                self._log(f"refused {host}: {why}")
                self._record_event("deny", host, port, "server name")
                for sock in (client, upstream):
                    with contextlib.suppress(OSError):
                        sock.close()
                return
        if rest:
            upstream.sendall(rest)
        _splice(client, upstream)

    def _forward_plain(
        self, client: socket.socket, request_line: str, headers: list[tuple[str, str]], rest: bytes
    ) -> None:
        from urllib.parse import urlsplit  # noqa: PLC0415 - plain HTTP is the rare case

        method, target, version = request_line.split(" ", 2)
        url = urlsplit(target)
        try:
            host, port = url.hostname or "", url.port or 80
        except ValueError:
            host, port = "", 0
        if not valid_host(host):
            _bad_request(client)
            return
        allowed, why = self._authorize(host, port)
        if not allowed:
            _refuse(client, host, why)
            return
        path = url.path or "/"
        if url.query:
            path += f"?{url.query}"
        # The Host the request goes to is the one allowed: another would be served by the same
        # server under that other name.
        kept = [
            (n, v)
            for n, v in headers
            if n.lower() not in ("connection", "proxy-connection", "proxy-authorization", "host")
        ]
        kept.insert(0, ("Host", host if port == 80 else f"{host}:{port}"))  # noqa: PLR2004 - HTTP
        try:
            upstream = _connect_upstream(host, port, timeout=15)
        except OSError as e:
            self._log(f"connect-error {host}:{port} {e!r}")
            self._record_event("error", host, port, type(e).__name__)
            with contextlib.suppress(OSError):
                client.sendall(b"HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
            client.close()
            return
        upstream.settimeout(None)
        _tune_tcp(upstream)
        upstream.sendall(_join_head(f"{method} {path} {version}", [*kept, ("Connection", "close")]) + rest)
        _splice(client, upstream)

    def _request_org(self, host: str, target: str, body: bytes | None) -> tuple[str | None, bool]:
        """The organisation whose token a GitHub request gets, and whether it may have it.

        From its path or its GraphQL body, else the last one allowed. The token of another
        organisation than the folder's is asked about first, as a host is: a task or a page the
        agent read must not get it to use, unseen, the token of another client's organisation.
        """
        org = github_org_from_request(host, target) or (github_org_from_graphql(body) if body else None)
        if not org:
            with self._org_lock:
                return self.last_github_org, True
        if not self._github_org_allowed(org):
            return org, False
        with self._org_lock:
            self.last_github_org = org
        return org, True

    def _github_org_allowed(self, org: str) -> bool:
        """Whether the token for ``org`` may go along: the folder's own token, or the user said yes."""
        if not self.github_token_for_org or self.github_token_for_org(org) == self.github_token_for_org(
            self.github_home_org
        ):
            return True
        if not _GITHUB_ORG.fullmatch(org):
            return False
        allowed, _why = self._authorize(f"github.com/{org}", 443)
        return allowed

    def _github_write_allowed(self, org: str | None, target: str) -> bool:
        """Whether a request may write to ``org`` on GitHub: the folder's own, or the user said yes.

        A gist belongs to no organisation: one written is asked about as ``github.com/gists``.
        """
        if target.split("?", 1)[0].startswith("/gists"):
            allowed, _why = self._authorize("github.com/gists", 443)
            return allowed
        if org is None or not _GITHUB_ORG.fullmatch(org):
            return False
        if org == self.github_home_org:
            return True
        allowed, _why = self._authorize(f"github.com/{org}", 443)
        return allowed

    def _github_sender(
        self, host: str, parts: list[str], sent: str | None, body: bytes | None, org: str | None
    ) -> tuple[str | None, str | None, bool]:
        """The owner a GitHub request is for, the token it gets, and whether it may go out.

        ``org`` is the one its path or its body named. A request that writes is for the owner
        of what it writes to: for a mutation, the one of the nodes it names, not the latest seen.
        """
        method, target = parts[0], parts[1] if len(parts) >= 2 else ""  # noqa: PLR2004
        token = (self.github_token_for_org(org) if self.github_token_for_org else None) or self.github_token
        if not github_request_writes(method, host, target, body):
            return org, token, True
        if body is not None:
            org = github_mutation_owner(body, _github_request_authorization(host, sent, token), github_node_owners)
        if not self._github_write_allowed(org, target):
            return org, None, False
        token = (self.github_token_for_org(org) if self.github_token_for_org else None) or self.github_token
        return org, token, True

    def _refuse_github(self, tls: ssl.SSLSocket, host: str, org: str | None, request_line: str) -> None:
        """Answer 403 to a GitHub request whose organisation's token was refused, or whose path is ambiguous."""
        self._log(f"github {host} refused: {request_line.rsplit(' ', 1)[0]}")
        self._record_event("deny", host, 443, f"github {org or 'path'}")
        with contextlib.suppress(OSError):
            tls.sendall(b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
            tls.close()

    def _refused_read_only(
        self, tls: ssl.SSLSocket, host: str, target: str, body: bytes | None, request_line: str
    ) -> bool:
        """Refuse a write of a read-only session (started from content written by others); whether it was."""
        if not (self.github_read_only and github_request_writes(request_line.split(" ", 1)[0], host, target, body)):
            return False
        self._log(f"github {host} write refused (read-only session) {request_line.rsplit(' ', 1)[0]}")
        self._record_event("readonly", host, 443, "github write refused")
        _refuse_github_write(tls, request_line)
        return True

    def _route_github(
        self, host: str, parts: list[str], target: str, authorization: str | None, body: bytes | None
    ) -> tuple[str | None, str | None, bool]:
        """The owner a GitHub request goes to, the token it carries, and whether it is let through."""
        org, allowed = (None, False) if github_path_is_ambiguous(target) else self._request_org(host, target, body)
        if not allowed:
            return org, None, False
        return self._github_sender(host, parts, authorization, body, org)

    def _github(self, client: socket.socket, host: str) -> None:
        """Open the client's TLS, swap the placeholder of its request for the org/profile token, send it to GitHub."""
        assert self.ca  # noqa: S101 - only called with it
        tls = self.ca.server_context(host).wrap_socket(client, server_side=True)
        head, rest = _read_head(tls)
        if not head:
            tls.close()
            return
        request_line, headers = _split_head(head)
        fields = {n.lower(): v for n, v in headers}
        drop = ("authorization", "connection", "proxy-connection", "proxy-authorization", "keep-alive", "expect")
        headers = [(n, v) for n, v in headers if n.lower() not in drop]
        if fields.get("expect", "").lower() == "100-continue":
            # The body is read here before GitHub sees the request: the client must not wait for it.
            tls.sendall(b"HTTP/1.1 100 Continue\r\n\r\n")
        parts = request_line.split(" ", 2)
        reader = _Reader(tls, rest)
        body = None
        if host == "api.github.com" and parts[0] == "POST" and len(parts) >= 2 and parts[1] == "/graphql":  # noqa: PLR2004
            try:
                body = _read_graphql_body(reader, fields)
            except (EOFError, OSError):
                tls.close()
                return
        target = parts[1] if len(parts) >= 2 else ""  # noqa: PLR2004
        if self._refused_read_only(tls, host, target, body, request_line):
            return
        org, token, allowed = self._route_github(host, parts, target, fields.get("authorization"), body)
        if not allowed:
            self._refuse_github(tls, host, org, request_line)
            return
        # Kept alive towards GitHub so that it frames its answer (a length or chunks):
        # with Connection: close it may end the body by closing, and not close.
        if authorization := _github_request_authorization(host, fields.get("authorization"), token):
            headers.append(("Authorization", authorization))
        headers.append(("Connection", "keep-alive"))
        self._log(f"github {host} ({org or 'default'}) {request_line.rsplit(' ', 1)[0]}")
        self._record_event("github", host, 443, org or "default")

        raw_upstream = _connect_upstream(host, 443, timeout=15)
        _tune_tcp(raw_upstream)
        upstream = ssl.create_default_context().wrap_socket(raw_upstream, server_hostname=host)
        upstream.settimeout(None)
        # One thread per connection, in turn: the request body, the answer, the end. A TLS
        # socket must not be used by two threads at once (OpenSSL crashes the process).
        # The client is told Connection: close and opens a new one for its next request.
        try:
            upstream.sendall(_join_head(request_line, headers) + (body or b""))
            if body is None:
                _copy_body(reader, fields, upstream, until_eof=False)
            _relay_response(upstream, tls, head_only=request_line.startswith("HEAD "))
        finally:
            # A clean TLS end (close_notify), or strict clients report a truncated answer.
            with contextlib.suppress(OSError, ValueError):
                tls.settimeout(1)
                tls.unwrap()
            for sock in (upstream, tls):
                with contextlib.suppress(OSError):
                    socket.socket.shutdown(sock, socket.SHUT_RDWR)
                with contextlib.suppress(OSError):
                    sock.close()
