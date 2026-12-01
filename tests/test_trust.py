"""The working folders an agent is started in are trusted up front (`Sandbox._prepare_agent_config`)."""

from pathlib import Path
from types import SimpleNamespace

from odev.plugins.odev_plugin_ai.common.sandbox.base import Sandbox


class RecordingHandler:
    """An agent handler that keeps the paths it is asked to trust."""

    trusted: list[str]

    def get_config_dirs(self):
        return []

    def get_persistent_dirs(self):
        return []

    def get_global_config_name(self):
        return None

    def get_agent_config_rel_path(self):
        return ".agent"

    def inject_trust(self, target_dir, trusted_paths):
        self.trusted = list(trusted_paths)

    def cleanup_junk(self, target_dir):
        pass


def trusted(tmp_path: Path, paths: list[str]) -> list[str]:
    handler = RecordingHandler()
    sandbox = SimpleNamespace(
        handler=handler,
        odev=SimpleNamespace(home_path=tmp_path / "odev"),
        _copy_agent_credentials=lambda *args: None,
    )
    Sandbox._prepare_agent_config(sandbox, tmp_path / "playground", paths, tmp_path / "home")
    return handler.trusted


def test_working_folders_are_trusted(tmp_path):
    assert {"/work/project", "/work/other"} <= set(trusted(tmp_path, ["/work/project", "/work/other"]))


def test_each_path_once(tmp_path):
    paths = trusted(tmp_path, ["/work/project", "/work/project"])
    assert paths.count("/work/project") == 1
