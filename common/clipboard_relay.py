"""The images pasted into an agent run from a terminal, asked about on the host.

Without Odesk (see `common.clipboard`) nothing relays a pasted image: the Linux sandbox does
not reach the display, so the agent's ``xclip``/``wl-paste`` find no clipboard. Here odev puts
stand-ins first on the sandbox's PATH, in a folder mounted read-only, and they ask a socket of
that folder. On the host, odev answers: when the clipboard holds an image, it asks the user
(a dialog, a notification or a tmux popup) and reads the image only once they allowed it.

What the sandbox can learn without the user's yes is whether the clipboard holds an image at
all. Text is never served: a terminal pastes it as typed input. An image allowed is served for a
few seconds, the agent reading it more than once; a refusal stands for a few seconds too, so an
agent asking in a loop does not stack dialogs.
"""

from __future__ import annotations

import contextlib
import json
import os
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path


#: Seconds the user has to answer; the agent's request is refused after that.
ASK_TIMEOUT = 60
#: Seconds an allowed image stays served, and a refusal stays refused, without asking again.
GRANT_SECONDS = 5
#: Seconds reading the host clipboard may take: the app that made the copy answers it, and may hang.
READ_TIMEOUT = 5
#: The largest image served, in bytes.
MAX_IMAGE = 64 * 1024 * 1024
#: Maximum concurrent connections handled on the host socket (prevents thread exhaustion).
MAX_CONCURRENT = 4

#: Asks the user whether the agent may read the image; ``(text, timeout) -> allowed``.
Asker = Callable[[str, float], bool]

# The client the stand-ins run in the sandbox: standard library only, under `python -I`.
_CLIENT = r"""
import json, socket, sys

def want(tool, args):
    if tool == "xclip":
        out, target, i = False, "", 0
        while i < len(args):
            if args[i] in ("-o", "-out"):
                out = True
            elif args[i] in ("-t", "-target") and i + 1 < len(args):
                i += 1
                target = args[i]
            i += 1
        if not out:
            return None
        return "types" if target == "TARGETS" else "image" if target in ("image/png", "image/*") else None
    if tool == "wl-paste":
        kind, i = "", 0
        while i < len(args):
            if args[i] in ("-l", "--list-types"):
                return "types"
            if args[i] in ("-t", "--type") and i + 1 < len(args):
                i += 1
                kind = args[i]
            elif args[i].startswith("--type="):
                kind = args[i][len("--type="):]
            i += 1
        return "image" if kind in ("image/png", "image/*", "image") else None
    return None

asked = want(sys.argv[2], sys.argv[3:])
if asked is None:
    sys.exit(1)
try:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(%(timeout)d)
        sock.connect(sys.argv[1])
        sock.sendall(json.dumps({"want": asked}).encode() + b"\n")
        sock.shutdown(socket.SHUT_WR)
        chunks = []
        while chunk := sock.recv(65536):
            chunks.append(chunk)
except OSError:
    sys.exit(1)
status, _, body = b"".join(chunks).partition(b"\n")
if status != b"ok":
    sys.stderr.write(body.decode("utf-8", "replace") + "\n")
    sys.exit(1)
sys.stdout.buffer.write(body)
"""

_STAND_IN = """#!/bin/sh
# odev: asks odev, on the host, for the image the user pasted; never any text of the clipboard.
exec {python} -I {client} {socket} {tool} "$@"
"""

_XSEL = """#!/bin/sh
# odev: text is pasted through the terminal as typed input, never read from the clipboard.
exit 1
"""


def _host_command(kind: str) -> list[str] | None:
    """Return the command reading `kind` off the host clipboard: the image, or its list of types."""
    if os.environ.get("WAYLAND_DISPLAY") and shutil.which("wl-paste"):
        return ["wl-paste", "--list-types"] if kind == "types" else ["wl-paste", "--type", "image/png"]
    if os.environ.get("DISPLAY") and shutil.which("xclip"):
        target = "TARGETS" if kind == "types" else "image/png"
        return ["xclip", "-selection", "clipboard", "-o", "-t", target]
    return None


def _read_host(kind: str) -> bytes:
    """Return the image (or the types) on the host clipboard, or b"" when there is none."""
    command = _host_command(kind)
    if command is None:
        return b""
    try:
        result = subprocess.run(command, capture_output=True, check=True, timeout=READ_TIMEOUT)  # noqa: S603 - fixed argv
    except (OSError, subprocess.SubprocessError):
        return b""
    return result.stdout


def host_clipboard_readable() -> bool:
    """Return whether odev can read the host clipboard: wl-paste on Wayland, xclip on X11."""
    return _host_command("types") is not None


def host_has_image() -> bool:
    """Return whether the host clipboard holds a PNG image."""
    return "image/png" in _read_host("types").decode("utf-8", "replace").split()


def host_image() -> bytes:
    """Return the PNG image on the host clipboard, or b""."""
    data = _read_host("image")
    return data if data.startswith(b"\x89PNG") and len(data) <= MAX_IMAGE else b""


# --- asking the user -----------------------------------------------------------------------


def _ask_zenity(text: str, timeout: float) -> bool:
    command = ["zenity", "--question", "--no-markup", "--title=odev ai: clipboard", f"--text={text}"]
    command += ["--ok-label=Allow", "--cancel-label=Deny", "--default-cancel", f"--timeout={int(timeout)}"]
    return _answered_yes(command, timeout)


def _ask_kdialog(text: str, timeout: float) -> bool:
    command = ["kdialog", "--title", "odev ai: clipboard", "--yes-label", "Allow", "--no-label", "Deny"]
    return _answered_yes([*command, "--yesno", text], timeout)


def _ask_notify_send(text: str, timeout: float) -> bool:
    command = ["notify-send", "--app-name=odev ai", f"--expire-time={int(timeout * 1000)}"]
    command += ["--action=allow=Allow", "--action=deny=Deny", "odev ai: clipboard", text]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=timeout + 2, check=False)  # noqa: S603
    except (OSError, subprocess.SubprocessError):
        return False
    return result.stdout.strip() == "allow"


_TMUX_SCRIPT = """
import select, sys, termios, tty
text, timeout, out = sys.argv[1], float(sys.argv[2]), sys.argv[3]
print("\\n  " + text.replace("\\n", "\\n  ") + "\\n\\n  [a] Allow   [d] Deny\\n", flush=True)
fd = sys.stdin.fileno()
old = termios.tcgetattr(fd)
answer = "deny"
try:
    tty.setraw(fd)
    if select.select([fd], [], [], timeout)[0] and sys.stdin.read(1).lower() == "a":
        answer = "allow"
finally:
    termios.tcsetattr(fd, termios.TCSADRAIN, old)
with open(out, "w") as f:
    f.write(answer)
""".strip()


def _ask_tmux(text: str, timeout: float) -> bool:
    fd, out = tempfile.mkstemp(prefix="odev-clip-tmux-")
    os.close(fd)
    try:
        command = ["tmux", "display-popup", "-E", "-w", "66", "-h", "11", "-T", " odev ai: clipboard "]
        command += [sys.executable, "-I", "-c", _TMUX_SCRIPT, text, str(timeout), out]
        subprocess.run(command, capture_output=True, timeout=timeout + 5, check=False)  # noqa: S603
        return Path(out).read_text().strip() == "allow"
    except (OSError, subprocess.SubprocessError):
        return False
    finally:
        with contextlib.suppress(OSError):
            os.unlink(out)


def _answered_yes(command: list[str], timeout: float) -> bool:
    try:
        result = subprocess.run(command, capture_output=True, timeout=timeout + 2, check=False)  # noqa: S603
    except (OSError, subprocess.SubprocessError):
        return False
    return result.returncode == 0


def detect_asker() -> Asker | None:
    """Pick how to ask the user: tmux over the agent, else a dialog, else a notification."""
    if os.environ.get("TMUX") and shutil.which("tmux"):
        return _ask_tmux
    if shutil.which("zenity"):
        return _ask_zenity
    if shutil.which("kdialog"):
        return _ask_kdialog
    if shutil.which("notify-send"):
        return _ask_notify_send
    return None


# --- the relay -----------------------------------------------------------------------------


class ClipboardRelay:
    """The host side of the stand-ins: asks the user, then serves the image they allowed."""

    def __init__(  # noqa: PLR0913 - the relay's collaborators, swapped in tests
        self,
        folder: Path,
        agent_name: str,
        ask: Asker,
        has_image: Callable[[], bool] = host_has_image,
        read_image: Callable[[], bytes] = host_image,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.folder = folder
        self.socket_path = folder / "clip.sock"
        self.text = (
            f"{agent_name} (odev ai sandbox) wants the image on your clipboard.\n\n"
            "Did you just paste in the agent? If not: Deny."
        )
        self._ask, self._has_image, self._read_image, self._clock = ask, has_image, read_image, clock
        self._lock = threading.Lock()
        self._slots = threading.BoundedSemaphore(MAX_CONCURRENT)
        self._granted: tuple[float, bytes] | None = None
        self._refused_until = 0.0
        self._server: socket.socket | None = None

    def write_stand_ins(self) -> None:
        """Write the client and the ``xclip``, ``wl-paste`` and ``xsel`` stand-ins into the folder."""
        bin_dir = self.folder / "bin"
        bin_dir.mkdir(mode=0o700, exist_ok=True)
        client = self.folder / "client.py"
        client.write_text(_CLIENT % {"timeout": ASK_TIMEOUT + 2 * READ_TIMEOUT + 5})
        # Prefer the system python3 bound inside bwrap; a host virtualenv may not be mounted there.
        sandbox_python = "/usr/bin/python3" if Path("/usr/bin/python3").is_file() else sys.executable
        quoted = {"python": shlex.quote(sandbox_python), "client": shlex.quote(str(client))}
        for tool in ("xclip", "wl-paste"):
            script = _STAND_IN.format(socket=shlex.quote(str(self.socket_path)), tool=tool, **quoted)
            (bin_dir / tool).write_text(script)
        (bin_dir / "xsel").write_text(_XSEL)
        for tool in bin_dir.iterdir():
            tool.chmod(0o700)

    def start(self) -> None:
        self.write_stand_ins()
        server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        server.bind(str(self.socket_path))
        server.listen(4)
        self._server = server
        threading.Thread(target=self._accept, args=(server,), daemon=True).start()

    def stop(self) -> None:
        if self._server is not None:
            with contextlib.suppress(OSError):
                self._server.close()
            self._server = None
        with contextlib.suppress(OSError):
            self.socket_path.unlink()

    def _accept(self, server: socket.socket) -> None:
        while True:
            try:
                conn, _ = server.accept()
            except OSError:
                return
            if not self._slots.acquire(blocking=False):
                with contextlib.suppress(OSError):
                    conn.close()
                continue
            threading.Thread(target=self._serve, args=(conn,), daemon=True).start()

    def _serve(self, conn: socket.socket) -> None:
        try:
            with conn:
                try:
                    conn.settimeout(READ_TIMEOUT)
                    request = conn.makefile("rb").readline(1024)
                    want = json.loads(request).get("want") if request else None
                    # One request at a time: one dialog at a time, whatever the agent sends.
                    with self._lock:
                        status, body = self.answer(want)
                    conn.settimeout(ASK_TIMEOUT)
                    conn.sendall(status + b"\n" + body)
                except (OSError, ValueError, AttributeError):
                    return
        finally:
            self._slots.release()

    def answer(self, want: object) -> tuple[bytes, bytes]:
        """Return the status (``ok`` or ``no``) and the body answering one request of a stand-in."""
        now = self._clock()
        if self._granted and now >= self._granted[0]:
            self._granted = None
        granted = self._granted
        if want == "types":
            # Said without reading the clipboard: the image request reads it, and asks.
            return b"ok", b"image/png\n"
        if want != "image":
            return b"no", b"Only an image is served from the clipboard."
        if granted:
            return b"ok", granted[1]
        if now < self._refused_until:
            return b"no", b"The user refused to share the clipboard image."
        return self._ask_for_image()

    def _ask_for_image(self) -> tuple[bytes, bytes]:
        """Ask the user about the clipboard's image, and read it once they allowed it."""
        if not self._has_image():
            return b"no", b"There is no image on the clipboard."
        if not self._ask(self.text, ASK_TIMEOUT):
            self._refused_until = self._clock() + GRANT_SECONDS
            return b"no", b"The user refused to share the clipboard image."
        image = self._read_image()
        if not image:
            return b"no", b"The clipboard image could not be read."
        self._granted = (self._clock() + GRANT_SECONDS, image)
        return b"ok", image
