"""Make the odev framework importable, plugins have no meaning without it."""

import shutil
import sys
from importlib.util import find_spec
from pathlib import Path


if find_spec("odev") is None and (odev_executable := shutil.which("odev")):
    sys.path.insert(0, Path(odev_executable).resolve().parent.as_posix())


def _bootstrap() -> None:
    """Load odev's plugins so that `odev.plugins.<plugin>` imports resolve under plain pytest.

    Without this, every test module that reaches into a plugin (this one included, under
    `odev.plugins.odev_plugin_ai`) fails to collect with "No module named 'odev.plugins'":
    that namespace only exists once odev's own plugin loader has registered it, which does
    not happen by just importing `odev`.
    """
    from odev.common import init_framework  # noqa: PLC0415 - only importable once sys.path is patched above

    init_framework().load_plugins()


_bootstrap()
