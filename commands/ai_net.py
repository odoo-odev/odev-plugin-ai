"""Approve network requests from running `odev ai` sandboxes without Odesk.

Usage::

    odev ai-net                         # Watch running sandboxes and answer prompts interactively
    odev ai-net allow example.com       # Allow a host for the current session(s)
    odev ai-net allow example.com --once
    odev ai-net allow example.com --always
    odev ai-net status                  # List running sandboxes and their published ports
"""

from __future__ import annotations

import contextlib
import json
import queue
import socket
import threading
import time
from typing import Any

from odev.common import args
from odev.common.commands import Command
from odev.common.logging import logging

from odev.plugins.odev_plugin_ai.common.netproxy import discover_sessions, grant_host


logger = logging.getLogger(__name__)

DECISION_KEYS = {
    "o": "once",
    "once": "once",
    "s": "session",
    "session": "session",
    "a": "always",
    "always": "always",
    "d": "deny",
    "n": "deny",
    "deny": "deny",
    "r": "deny",
}


class _SessionWatcher:
    """Connect to every live sandbox's approval socket and queue incoming questions."""

    def __init__(self, on_event: Any):
        self.on_event = on_event
        self.stop_event = threading.Event()
        self.sockets: dict[str, socket.socket] = {}
        self.sessions: dict[str, dict] = {}
        self.lock = threading.Lock()

    def start(self) -> None:
        threading.Thread(target=self._poll, daemon=True).start()

    def stop(self) -> None:
        self.stop_event.set()
        with self.lock:
            for sock in list(self.sockets.values()):
                with contextlib.suppress(OSError):
                    sock.close()
            self.sockets.clear()

    def answer(self, session_id: str, ask_id: str, decision: str) -> bool:
        with self.lock:
            sock = self.sockets.get(session_id)
        if not sock:
            return False
        try:
            sock.sendall((json.dumps({"type": "answer", "id": ask_id, "decision": decision}) + "\n").encode())
        except OSError:
            return False
        return True

    def _poll(self) -> None:
        while not self.stop_event.is_set():
            for info in discover_sessions():
                sid = info.get("id")
                if not sid:
                    continue
                with self.lock:
                    already = sid in self.sockets
                if not already:
                    self._connect(info)
            self.stop_event.wait(0.5)

    def _connect(self, info: dict) -> None:
        sid = info["id"]
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            sock.connect(info["approve"])
        except OSError:
            sock.close()
            return
        with self.lock:
            self.sockets[sid] = sock
            self.sessions[sid] = info
        threading.Thread(target=self._read, args=(sid, sock), daemon=True).start()

    def _read(self, sid: str, sock: socket.socket) -> None:
        with contextlib.suppress(OSError, ValueError), sock.makefile("r", encoding="utf-8") as lines:
            for line in lines:
                with contextlib.suppress(ValueError):
                    msg = json.loads(line)
                    self.on_event(sid, msg)
        with self.lock:
            self.sockets.pop(sid, None)
            self.sessions.pop(sid, None)
        with contextlib.suppress(OSError):
            sock.close()
        self.on_event(sid, {"type": "closed"})


class AINetCommand(Command):
    """Watch or approve network requests from running `odev ai` sandboxes."""

    _name = "ai-net"

    action = args.String(
        description="Optional action: 'allow' to pre-approve a host, 'status' to list active sessions.",
        nargs="?",
        default="",
    )
    host = args.String(
        description="Host name to allow (used with 'allow').",
        nargs="?",
        default="",
    )
    once = args.Flag(
        aliases=["--once"],
        description="With 'allow': allow the host for 2 minutes only.",
        default=False,
    )
    session = args.Flag(
        aliases=["--session"],
        description="With 'allow': allow the host for the duration of the session (default).",
        default=False,
    )
    always = args.Flag(
        aliases=["--always"],
        description="With 'allow': allow the host permanently in the profile's configuration.",
        default=False,
    )

    def run(self) -> None:
        action = (self.args.action or "").strip().lower()
        if action == "allow":
            self._run_allow()
        elif action == "status":
            self._run_status()
        elif not action:
            self._run_watch()
        else:
            raise self.error(
                f"Unknown action {action!r}. Use `odev ai-net`, `odev ai-net allow <host>`, or `odev ai-net status`."
            )

    def _run_allow(self) -> None:
        host = (self.args.host or "").strip()
        if not host:
            raise self.error("Specify a host to allow: `odev ai-net allow <host> [--once|--session|--always]`.")
        if self.args.always:
            decision = "always"
        elif self.args.once:
            decision = "once"
        else:
            decision = "session"
        count = grant_host(host, decision)
        if count == 0:
            raise self.error("No running `odev ai` network session found.")
        logger.info(f"Allowed {host} ({decision}) in {count} running session(s).")

    def _run_status(self) -> None:
        sessions = discover_sessions()
        if not sessions:
            logger.info("No running `odev ai` network sessions.")
            return
        for s in sessions:
            profile = s.get("profile") or "default"
            ports = s.get("ports") or {}
            ports_str = ", ".join(f"{src}->{dst}" for src, dst in ports.items()) if ports else "none"
            logger.info(f"[{s['id']}] profile={profile} cwd={s.get('cwd', '')} ports={ports_str}")

    def _run_watch(self) -> None:
        asks: queue.Queue[tuple[str, dict]] = queue.Queue()
        settled: set[str] = set()
        settled_lock = threading.Lock()
        sessions: dict[str, dict] = {}

        def on_event(sid: str, msg: dict) -> None:
            mtype = msg.get("type")
            if mtype == "hello":
                sessions[sid] = msg
                profile = msg.get("profile") or "default"
                self.console.print(f"[dim]Connected to session {sid} ({profile}) — {msg.get('cwd', '')}[/dim]")
            elif mtype == "ports":
                ports = msg.get("ports") or {}
                if ports:
                    ports_str = ", ".join(f"127.0.0.1:{dst} (sandbox :{src})" for src, dst in ports.items())
                    self.console.print(f"[dim][{sid}] published ports: {ports_str}[/dim]")
            elif mtype == "event":
                kind = msg.get("kind", "")
                colour = {"allow": "green", "deny": "red", "audit": "yellow", "github": "cyan"}.get(kind, "dim")
                self.console.print(
                    f"[dim]{msg.get('ts', '')}[/dim] [{colour}]{kind:6}[/{colour}] "
                    f"{msg.get('host', '')}:{msg.get('port', '')} [dim]({msg.get('source', '')})[/dim]"
                )
            elif mtype == "ask":
                asks.put((sid, msg))
            elif mtype == "settled":
                with settled_lock:
                    settled.add(msg.get("id", ""))
            elif mtype == "closed":
                sessions.pop(sid, None)
                self.console.print(f"[dim]Session {sid} ended.[/dim]")

        watcher = _SessionWatcher(on_event)
        watcher.start()
        self.console.print("Watching `odev ai` network sessions (Ctrl+C to quit)...")
        try:
            self._watch_loop(watcher, asks, settled, settled_lock, sessions)
        except KeyboardInterrupt:
            self.console.print("\nStopped watching.")
        finally:
            watcher.stop()

    def _watch_loop(
        self,
        watcher: _SessionWatcher,
        asks: queue.Queue[tuple[str, dict]],
        settled: set[str],
        settled_lock: threading.Lock,
        sessions: dict[str, dict],
    ) -> None:
        while True:
            try:
                sid, msg = asks.get(timeout=0.5)
            except queue.Empty:
                continue
            ask_id = msg["id"]
            with settled_lock:
                if ask_id in settled:
                    continue
            profile = sessions.get(sid, {}).get("profile") or "default"
            prompt = (
                f"[{profile}] Allow {msg['host']}:{msg['port']}? (o) once / (s) session / (a) always / (d) deny [d]: "
            )
            try:
                raw = self.console.input(prompt).strip().lower()
            except EOFError:
                return
            decision = DECISION_KEYS.get(raw, "deny")
            with settled_lock:
                if ask_id in settled:
                    self.console.print("[dim](already settled elsewhere)[/dim]")
                    continue
            watcher.answer(sid, ask_id, decision)
            self.console.print(f"-> {msg['host']}: {decision}")
            time.sleep(0.01)
