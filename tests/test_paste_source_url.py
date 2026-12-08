"""The page a pasted description was copied on (`paste.read_clipboard_source_url`)."""

import subprocess
from types import SimpleNamespace

import pytest

from odev.plugins.odev_plugin_ai.common import paste


TASK = "https://www.odoo.com/odoo/project/123/tasks/4567890"


@pytest.fixture(autouse=True)
def wayland(monkeypatch):
    """A Wayland session with wl-paste and xclip both installed."""
    monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-0")
    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.setattr(paste.shutil, "which", lambda name: f"/usr/bin/{name}")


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


# What a copy out of Odoo's editor puts beside its HTML: Chromium pickles the custom types in
# UTF-16, Firefox prefixes each with its length; the mark has to be found through both.
CHROMIUM_ODOO = b"\x40\x00\x00\x00\x01\x00\x00\x00" + "application/vnd.odoo.odoo-editor".encode("utf-16-le")
FIREFOX_ODOO = b"\x00\x00\x00\x01\x00\x00\x00\x40" + "application/vnd.odoo.odoo-editor".encode("utf-16-be")


def test_odoo_copy_chromium(monkeypatch):
    monkeypatch.setattr(paste.subprocess, "run", clipboard({"chromium/x-web-custom-data": CHROMIUM_ODOO}))
    assert paste.clipboard_is_odoo_copy()


def test_odoo_copy_firefox(monkeypatch):
    monkeypatch.setattr(paste.subprocess, "run", clipboard({"application/x-moz-custom-clipdata": FIREFOX_ODOO}))
    assert paste.clipboard_is_odoo_copy()


def test_other_page_custom_data(monkeypatch):
    other = "text/x-other-editor".encode("utf-16-le")
    monkeypatch.setattr(paste.subprocess, "run", clipboard({"chromium/x-web-custom-data": other}))
    assert not paste.clipboard_is_odoo_copy()


def test_no_custom_data(monkeypatch):
    monkeypatch.setattr(paste.subprocess, "run", clipboard({"text/html": b"<p>task</p>"}))
    assert not paste.clipboard_is_odoo_copy()


def test_asks_only_the_session_tool(monkeypatch):
    calls = []

    def run(command, **kwargs):
        calls.append((command[0], kwargs["timeout"]))
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(paste.subprocess, "run", run)
    assert not paste.clipboard_is_odoo_copy()
    assert calls == [("wl-paste", paste.PROBE_TIMEOUT)] * len(paste.CUSTOM_DATA_TYPES)


def test_x11_uses_xclip(monkeypatch):
    monkeypatch.delenv("WAYLAND_DISPLAY")

    def run(command, **_kwargs):
        assert command[0] == "xclip"
        return SimpleNamespace(stdout=CHROMIUM_ODOO)

    monkeypatch.setattr(paste.subprocess, "run", run)
    assert paste.clipboard_is_odoo_copy()


def test_hung_clipboard_owner(monkeypatch):
    def run(command, **_kwargs):
        raise subprocess.TimeoutExpired(command, paste.PROBE_TIMEOUT)

    monkeypatch.setattr(paste.subprocess, "run", run)
    assert not paste.clipboard_is_odoo_copy()
    assert paste.read_clipboard_source_url() is None


def test_no_display(monkeypatch):
    monkeypatch.delenv("WAYLAND_DISPLAY")
    monkeypatch.delenv("DISPLAY")
    monkeypatch.setattr(paste.subprocess, "run", clipboard({"chromium/x-web-custom-data": CHROMIUM_ODOO}))
    assert not paste.clipboard_is_odoo_copy()
