"""macOS refuses to run the agent until its sandbox denies by default."""

from odev.plugins.odev_plugin_ai.common.sandbox.seatbelt import MACOS_NOT_CONFINED, SeatbeltSandbox


def test_macos_sandbox_refuses_to_start() -> None:
    assert SeatbeltSandbox.check_support() == (False, MACOS_NOT_CONFINED)


def test_a_mac_tester_can_try_it(monkeypatch) -> None:
    from odev.plugins.odev_plugin_ai.common.sandbox import seatbelt  # noqa: PLC0415

    monkeypatch.setenv(seatbelt.TRY_ENV, "1")
    monkeypatch.setattr(seatbelt, "_check_seatbelt_support", lambda: (True, ""))
    assert SeatbeltSandbox.check_support() == (True, "")
