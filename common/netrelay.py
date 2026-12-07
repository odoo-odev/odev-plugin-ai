"""Network relay run inside the AI sandbox, in front of the agent. Standard library only.

The sandbox has a network namespace of its own: a loopback and nothing else. This
relay is the only way out, and the only way in:

- out: it listens on ``127.0.0.1:<port>`` inside the sandbox, where ``HTTP(S)_PROXY``
  points every client, and passes each connection to the host proxy's Unix socket. The
  host decides what reaches the internet (see ``common.netproxy``).
- in: it serves a Unix socket the host connects to when a browser on the host opens a
  port the sandbox listens on (an Odoo on 8069, say). The host writes the port on the
  first line; the relay opens ``127.0.0.1:<port>`` inside the sandbox and pipes the bytes.

It then runs the agent command, waits for it, and exits with its code. Copied into the
sandbox and run with the system Python (``python3 -I netrelay.py ...``): it must not
import anything from odev.
"""

import argparse
import contextlib
import os
import signal
import socket
import subprocess
import sys
import threading
import time


BUFFER = 65536
MAX_PORT_LINE = 32
MAX_PORT = 65535
ACCEPT_RETRY_SECONDS = 0.2


def _accept(server: socket.socket) -> socket.socket:
    """The next connection of ``server``, retrying a failed accept (too many open files, a
    connection gone before it was taken): giving up would cut the agent off for the rest of the run.
    """
    while True:
        try:
            return server.accept()[0]
        except OSError:
            time.sleep(ACCEPT_RETRY_SECONDS)


def _pipe(src: socket.socket, dst: socket.socket) -> None:
    """Copy bytes from ``src`` to ``dst`` until EOF, then half-close ``dst``."""
    try:
        while data := src.recv(BUFFER):
            dst.sendall(data)
    except OSError:
        pass
    finally:
        with contextlib.suppress(OSError):
            dst.shutdown(socket.SHUT_WR)


def _splice(a: socket.socket, b: socket.socket) -> None:
    """Pipe both directions between two sockets, closing both when done."""
    t = threading.Thread(target=_pipe, args=(b, a), daemon=True)
    t.start()
    _pipe(a, b)
    t.join()
    a.close()
    b.close()


def _serve_out(port: int, out_sock: str) -> None:
    """Forward every connection to the in-sandbox proxy port to the host proxy socket."""
    server = socket.create_server(("127.0.0.1", port), reuse_port=False)
    while True:
        client = _accept(server)
        with contextlib.suppress(OSError):
            client.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

        def handle(client: socket.socket = client) -> None:
            upstream = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                upstream.connect(out_sock)
            except OSError:
                client.close()
                return
            _splice(client, upstream)

        threading.Thread(target=handle, daemon=True).start()


def _read_line(sock: socket.socket) -> bytes:
    """Read one ``\\n``-terminated line, byte by byte so nothing past it is consumed."""
    line = b""
    while not line.endswith(b"\n") and len(line) < MAX_PORT_LINE:
        chunk = sock.recv(1)
        if not chunk:
            break
        line += chunk
    return line


def _serve_in(in_sock: str) -> None:
    """Accept host connections and open the requested port inside the sandbox."""
    if os.path.exists(in_sock):
        os.unlink(in_sock)
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(in_sock)
    os.chmod(in_sock, 0o600)
    server.listen(64)
    while True:
        host_conn = _accept(server)

        def handle(host_conn: socket.socket = host_conn) -> None:
            try:
                port = int(_read_line(host_conn).strip() or b"0")
                if not 0 < port <= MAX_PORT:
                    raise ValueError(port)
                local = socket.create_connection(("127.0.0.1", port))
            except (OSError, ValueError):
                host_conn.close()
                return
            _splice(host_conn, local)

        threading.Thread(target=handle, daemon=True).start()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--out-sock", required=True)
    parser.add_argument("--in-sock", required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command

    threading.Thread(target=_serve_out, args=(args.port, args.out_sock), daemon=True).start()
    threading.Thread(target=_serve_in, args=(args.in_sock,), daemon=True).start()

    # Ctrl+C goes to the whole foreground group: the agent handles it, the relay must
    # outlive it. The agent gets the default handlers back before it starts.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    child = subprocess.Popen(  # noqa: S603 - the agent command odev built
        command,
        preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_DFL),  # noqa: PLW1509 - no threads touch the child
    )
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lambda signum, _frame: child.send_signal(signum))
    return child.wait()


if __name__ == "__main__":
    sys.exit(main())
