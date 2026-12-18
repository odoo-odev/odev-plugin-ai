"""``--ro-dirs`` mounts folders the sandbox reads but cannot change, scanned like the others."""

from types import SimpleNamespace

import pytest

from odev.plugins.odev_plugin_ai.common import mixins
from odev.plugins.odev_plugin_ai.common.mixins import AICommandMixin


def test_ro_dirs_are_scanned_and_mounted_read_only(monkeypatch: pytest.MonkeyPatch) -> None:
    command = AICommandMixin.__new__(AICommandMixin)
    command.args = SimpleNamespace(version=None, dirs=["/work/extra"], ro_dirs=["/kit"])
    command._get_sandbox_dirs = lambda database, version: ["/work"]
    command._version_from_cwd = lambda: None
    command._skills_version = lambda database, version: None
    seen = {}

    def no_secrets(sandbox_dirs, extra):
        seen["scanned"] = extra
        return False

    command._ensure_no_secrets = no_secrets
    command.odev = SimpleNamespace()
    monkeypatch.setattr(mixins, "prefetch_git_entries", lambda paths: seen.setdefault("prefetched", list(paths)))

    assert command.run_ai_agent("hi") is False
    assert seen["scanned"] == ["/work/extra", "/kit"]
    # Read-only: no repository there to protect, nothing to look for.
    assert seen["prefetched"][-1] == "/work/extra"
    assert "/kit" not in seen["prefetched"]
