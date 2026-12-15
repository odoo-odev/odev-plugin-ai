"""`Sandbox._write_secrets`, shared by every backend that needs a sourceable env file.

Only Seatbelt and Apple container need this (bwrap passes secrets through a protected file
descriptor instead), but it is one shared implementation either uses.
"""

import os
import stat
import subprocess
from pathlib import Path

from odev.plugins.odev_plugin_ai.common.sandbox.apple_container import AppleContainerSandbox
from odev.plugins.odev_plugin_ai.common.sandbox.base import Sandbox
from odev.plugins.odev_plugin_ai.common.sandbox.seatbelt import SeatbeltSandbox


SECRETS_MODE = 0o600


def test_no_secrets_writes_nothing(tmp_path: Path):
    assert Sandbox._write_secrets(tmp_path, []) is None
    assert list(tmp_path.iterdir()) == []


def test_secrets_file_is_private_and_sourceable(tmp_path: Path):
    env_file = Sandbox._write_secrets(tmp_path, [("API_KEY", "se'cr et$1"), ("OTHER", "x")])

    assert env_file is not None
    assert stat.S_IMODE(env_file.stat().st_mode) == SECRETS_MODE
    cmd = ["bash", "-c", f'. {env_file}; printf %s "$API_KEY|$OTHER"']
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)  # noqa: S603 - a fixed, trusted command
    assert result.stdout == "se'cr et$1|x"


def test_secrets_file_never_readable_by_others(tmp_path: Path, monkeypatch):
    modes = []
    real_open = os.open

    def spy(path, flags, mode=0o777):
        modes.append(mode)
        return real_open(path, flags, mode)

    monkeypatch.setattr(os, "open", spy)
    Sandbox._write_secrets(tmp_path, [("K", "v")])

    assert modes == [0o600]


def test_seatbelt_and_apple_container_share_the_same_writer():
    assert SeatbeltSandbox._write_secrets is AppleContainerSandbox._write_secrets is Sandbox._write_secrets
