"""macOS refuses to run the agent until its sandbox denies by default."""

from odev.plugins.odev_plugin_ai.common.sandbox.seatbelt import MACOS_NOT_CONFINED, SeatbeltSandbox


def test_macos_sandbox_refuses_to_start() -> None:
    assert SeatbeltSandbox.check_support() == (False, MACOS_NOT_CONFINED)
