"""Make the odev framework and this plugin importable, the latter has no meaning without the former."""

import shutil
import sys
from configparser import ConfigParser
from importlib.util import find_spec, module_from_spec, spec_from_file_location
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest


if find_spec("odev") is None and (odev_executable := shutil.which("odev")):
    sys.path.insert(0, Path(odev_executable).resolve().parent.as_posix())

import odev
import odev.common


PLUGIN_NAME = "odev.plugins.odev_plugin_ai"
PLUGIN_PATH = Path(__file__).resolve().parents[1]


def _load_plugin() -> None:
    """Register this checkout under `odev.plugins`, as odev does when it loads its plugins.

    Loaded from here rather than through odev, so that the tests run on this checkout whatever
    is installed, and without touching the developer's odev configuration.
    """
    plugins = sys.modules.setdefault("odev.plugins", ModuleType("odev.plugins"))
    plugins.__path__ = []
    odev.plugins = plugins
    spec = spec_from_file_location(
        PLUGIN_NAME, PLUGIN_PATH / "__init__.py", submodule_search_locations=[str(PLUGIN_PATH)]
    )
    module = module_from_spec(spec)
    sys.modules[PLUGIN_NAME] = module
    plugins.odev_plugin_ai = module
    spec.loader.exec_module(module)


_load_plugin()


@pytest.fixture(autouse=True)
def _fake_framework(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Stand in for the framework, holding the default settings in memory."""
    from odev.plugins.odev_plugin_ai.config import AiMacosSection  # noqa: PLC0415 - importable once loaded

    parser = ConfigParser()
    parser.add_section("ai_macos")
    config = SimpleNamespace(parser=parser, save=lambda: None)
    config.ai_macos = AiMacosSection("ai_macos", config)
    config.paths = SimpleNamespace(repositories=tmp_path / "repositories")
    home = tmp_path / "odev"
    framework = SimpleNamespace(
        config=config,
        path=home,
        home_path=home,
        venvs_path=home / "virtualenvs",
        worktrees_path=home / "worktrees",
        plugins_path=tmp_path / "plugins",
    )
    monkeypatch.setattr(odev.common, "framework", framework)
