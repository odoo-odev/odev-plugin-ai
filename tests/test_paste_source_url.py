"""The page a pasted description was copied on (`paste.read_clipboard_source_url`)."""

import subprocess
from types import SimpleNamespace

from odev.plugins.odev_plugin_ai.common import paste


TASK = "https://www.odoo.com/odoo/project/123/tasks/4567890"


def clipboard(flavours: dict[str, bytes]):
    """Return a `subprocess.run` answering wl-paste from `flavours`, failing for anything else."""

    def run(command, **_kwargs):
        if command[0] != "wl-paste":
            raise FileNotFoundError(command[0])
        if command[-1] not in flavours:
            raise subprocess.CalledProcessError(1, command)
        return SimpleNamespace(stdout=flavours[command[-1]])

    return run


def test_chromium(monkeypatch):
    monkeypatch.setattr(paste.subprocess, "run", clipboard({"chromium/x-source-url": TASK.encode()}))
    assert paste.read_clipboard_source_url() == TASK


def test_firefox_utf16(monkeypatch):
    monkeypatch.setattr(paste.subprocess, "run", clipboard({"text/x-moz-url-priv": TASK.encode("utf-16-le")}))
    assert paste.read_clipboard_source_url() == TASK


def test_firefox_url_and_title(monkeypatch):
    monkeypatch.setattr(paste.subprocess, "run", clipboard({"text/x-moz-url-priv": f"{TASK}\nThe task".encode()}))
    assert paste.read_clipboard_source_url() == TASK


def test_nothing_said(monkeypatch):
    monkeypatch.setattr(paste.subprocess, "run", clipboard({}))
    assert paste.read_clipboard_source_url() is None


def test_not_a_url(monkeypatch):
    monkeypatch.setattr(paste.subprocess, "run", clipboard({"chromium/x-source-url": b"about:blank"}))
    assert paste.read_clipboard_source_url() is None


def test_task_id_of_url():
    assert paste.task_id_of_url(TASK) == "4567890"
    assert paste.task_id_of_url("https://www.odoo.com/odoo/my-tasks/4567890") == "4567890"
    assert paste.task_id_of_url("https://www.odoo.com/odoo/project.task/4567890/") == "4567890"
    assert paste.task_id_of_url("https://www.odoo.com/my/tasks/4567890?access_token=abc") == "4567890"
    assert paste.task_id_of_url("https://www.odoo.com/web#id=4567890&model=project.task&view_type=form") == "4567890"


def test_task_id_of_url_no_task():
    assert paste.task_id_of_url(None) is None
    assert paste.task_id_of_url("https://www.odoo.com/odoo/project/123") is None
    assert paste.task_id_of_url("https://acme.odoo.com/odoo/action-123/4567890") is None
    assert paste.task_id_of_url("https://www.odoo.com/web#id=4567890&model=res.partner") is None
    assert paste.task_id_of_url("https://example.com/tasks/4567890") is None


def test_source_note():
    assert paste.source_note(None) == ""
    assert paste.source_note(TASK).startswith(f"Task: 4567890 ({TASK}).")
    assert paste.source_note("https://example.com/page") == "Copied from: https://example.com/page"
