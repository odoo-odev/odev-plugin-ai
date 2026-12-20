"""The agent's login, kept in step between the host and a session's temporary home while it runs."""

import contextlib
import errno
import json
import os
import secrets
import stat
import tempfile
import threading
from pathlib import Path

from odev.common.logging import logging


logger = logging.getLogger(__name__)

MAX_LOGIN_SIZE = 1 << 20
"""The largest login file copied either way: one is a few kilobytes of JSON."""


def read_login(path: Path, *, dir_fd: int | None = None) -> bytes | None:
    """Return a login file's bytes: a regular file, not a link, small, holding JSON; else None."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=dir_fd)
    except OSError:
        return None
    with os.fdopen(fd, "rb") as file:
        info = os.fstat(file.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_LOGIN_SIZE:
            return None
        data = file.read(MAX_LOGIN_SIZE + 1)
    if len(data) > MAX_LOGIN_SIZE:
        return None
    try:
        json.loads(data)
    except ValueError:
        return None
    return data


def _open_dir_nofollow(root: Path, parts: tuple[str, ...]) -> int | None:
    """Open ``root / parts`` step by step without following any symlink (eliminates TOCTOU)."""
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    try:
        fd = os.open(root, flags)
    except OSError:
        return None
    for part in parts:
        if not part or part in (".", ".."):
            os.close(fd)
            return None
        try:
            nxt = os.open(part, flags, dir_fd=fd)
        except OSError:
            os.close(fd)
            return None
        os.close(fd)
        fd = nxt
    return fd


def _replace_in_dir(dir_fd: int, name: str, data: bytes) -> bool:
    """Atomically replace ``name`` inside ``dir_fd`` with ``data``, never following a link."""
    try:
        info = os.lstat(name, dir_fd=dir_fd)
    except OSError as error:
        if error.errno != errno.ENOENT:
            raise
    else:
        if stat.S_ISLNK(info.st_mode):
            return False

    tmp_name = f".{name}.{secrets.token_hex(8)}"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
    fd = os.open(tmp_name, flags, 0o600, dir_fd=dir_fd)
    try:
        with os.fdopen(fd, "wb") as out:
            out.write(data)
        os.replace(tmp_name, name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
    except OSError:
        with contextlib.suppress(OSError):
            os.unlink(tmp_name, dir_fd=dir_fd)
        raise
    return True


def _replace(target: Path, data: bytes) -> bool:
    """Atomically replace ``target`` with ``data``, never through a link: False when refused."""
    if target.is_symlink() or not target.parent.is_dir():
        return False
    fd, temporary = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.")
    try:
        with os.fdopen(fd, "wb") as out:
            out.write(data)
        os.replace(temporary, target)
    except OSError:
        with contextlib.suppress(OSError):
            os.unlink(temporary)
        raise
    return True


class LoginSync:
    """Keep each login file of a session in step with the host's, while the agent runs.

    The agent renews its login in its own copy, and a renewal voids the previous one: Claude's
    refresh token is single-use. Saved only when the session ended, a renewal was lost whenever
    the session was killed (its terminal closed), and every session started afterwards got a
    login that could no longer be renewed. So a copy the agent changed is written to the host
    at once, and a host file renewed elsewhere (another session, the agent run outside odev) is
    given to the session, whose own is then void.

    What crosses either way is what :func:`read_login` accepts, written without following links:
    the agent can already read its login and have it saved on the host when it ends.
    """

    INTERVAL = 2.0
    """Seconds between two looks at the files: a renewal happens every few hours."""

    def __init__(self, playground: Path, host_home: Path, synced: dict[str, bytes | None]) -> None:
        """:param playground: The session's temporary home.
        :param host_home: The user's home.
        :param synced: Each login file, relative to both homes, with its content when the session started.
        """
        self.playground = playground
        self.root = playground.resolve()
        self.host_home = host_home
        self._synced = dict(synced)
        self._lock = threading.Lock()
        self._stopped = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        """Follow the files in the background until :meth:`stop`."""
        if self._synced and self._thread is None:
            self._thread = threading.Thread(target=self._run, name="odev-ai-login-sync", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        """Stop following, then save on the host what the agent renewed since the last look."""
        self._stopped.set()
        if self._thread is not None:
            self._thread.join(timeout=self.INTERVAL * 2)
        self.sync(to_session=False)

    def _run(self) -> None:
        while not self._stopped.wait(self.INTERVAL):
            try:
                self.sync()
            except Exception as e:  # noqa: BLE001 - one failed look must not end the following ones
                logger.debug(f"Could not keep the login of the agent in step: {e}")

    def sync(self, *, to_session: bool = True) -> None:
        """Copy each login file changed on one side to the other: the session's copy first.

        :param to_session: Also give the session a login renewed on the host.
        """
        # While the agent runs, a failure is only logged in debug: a line printed now lands in its screen.
        log = logger.debug if to_session else logger.warning
        with self._lock:
            for rel, last in self._synced.items():
                rel_path = Path(rel)
                if rel_path.is_absolute() or not rel_path.parts:
                    continue
                # Pin the session's parent directory via O_NOFOLLOW FDs so a symlink swapped in by
                # the sandboxed agent cannot redirect reads or writes onto the host filesystem.
                dir_fd = _open_dir_nofollow(self.root, rel_path.parts[:-1])
                if dir_fd is None:
                    continue
                try:
                    name = rel_path.name
                    host = self.host_home / rel_path
                    session = read_login(Path(name), dir_fd=dir_fd)
                    if session is not None and session != last:
                        if self._write(host, session, log):
                            self._synced[rel] = session
                        continue
                    current = read_login(host)
                    if (
                        to_session
                        and current is not None
                        and current != last
                        and self._write_in_dir(dir_fd, name, self.playground / rel_path, current, log)
                    ):
                        self._synced[rel] = current
                finally:
                    os.close(dir_fd)

    @staticmethod
    def _write(target: Path, data: bytes, log) -> bool:
        try:
            return _replace(target, data)
        except OSError as e:
            log(f"Could not save the renewed login of the agent to {target}: {e}")
            return False

    @staticmethod
    def _write_in_dir(dir_fd: int, name: str, target: Path, data: bytes, log) -> bool:
        try:
            return _replace_in_dir(dir_fd, name, data)
        except OSError as e:
            log(f"Could not save the renewed login of the agent to {target}: {e}")
            return False
