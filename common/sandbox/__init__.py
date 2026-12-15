"""AI sandbox backends.

Selects the appropriate sandbox implementation based on the host platform:
- Linux  -> bwrap (bubblewrap)
- macOS  -> Apple container (Linux microVM) or Seatbelt (sandbox-exec), see below
- other  -> RuntimeError

All backends expose the same `Sandbox` interface defined in `base.py`.
"""

import functools
import os
import sys

from odev import common as _common
from odev.common.console import console
from odev.common.errors import OdevError
from odev.common.logging import logging

from .base import ExecutionSpec, Sandbox


logger = logging.getLogger(__name__)

BACKEND_ENV = "ODEV_AI_SANDBOX_BACKEND"
"""Environment variable picking the macOS backend for one run, without touching the remembered one."""

MACOS_BACKENDS = ("apple-container", "seatbelt")

__all__ = ["ExecutionSpec", "Sandbox", "get_sandbox", "get_sandbox_class"]


def get_sandbox_class() -> type[Sandbox]:
    """Return the Sandbox subclass for the current platform.

    Raises a clear `RuntimeError` on unsupported platforms.
    """
    if sys.platform.startswith("linux"):
        from .bwrap import BwrapSandbox

        return BwrapSandbox
    if sys.platform == "darwin":
        return _macos_sandbox_class()
    raise RuntimeError(f"AI sandbox is only supported on Linux and macOS (detected platform: {sys.platform!r}).")


@functools.cache
def _macos_sandbox_class() -> type[Sandbox]:
    """Return the macOS backend to use: the remembered `ai_macos.sandbox_backend` choice (see `AiMacosSection`).

    Cached for the odev run, which asks for the backend more than once: the choice is made, and any
    question or warning about it shown, a single time.

    The first time it is still 'ask', the user is asked once and the answer is remembered;
    afterwards, only re-validates that the remembered backend still works. If it does not (the image
    was removed, the daemon is down, ...), a backend the user chose is an error: Seatbelt hides far less
    from the agent, so it never stands in for the microVM on its own. Only a run that picked the microVM
    itself, with nobody to ask, falls back to Seatbelt with a warning.
    """
    preference = _macos_backend_preference()
    if preference == "apple-container":
        from .apple_container import AppleContainerSandbox  # noqa: PLC0415 - deferred, cycles through odev

        supported, message = AppleContainerSandbox.check_support()
        if supported:
            return AppleContainerSandbox
        if BACKEND_ENV in os.environ or _common.framework.config.ai_macos.sandbox_backend != "ask":
            raise OdevError(
                f"The Apple container sandbox is unavailable.\n{message}\n"
                f"To run the agent with the weaker isolation of Seatbelt this time, set {BACKEND_ENV}=seatbelt."
            )
        logger.warning(f"Apple container sandbox unavailable, falling back to Seatbelt.\n{message}")

    from .seatbelt import SeatbeltSandbox  # noqa: PLC0415 - same

    return SeatbeltSandbox


def _macos_backend_preference() -> str:
    """Return 'apple-container' or 'seatbelt': the remembered macOS choice, asking once if there is none yet.

    While the Apple `container` CLI is not installed, nothing is remembered: the question is asked on every
    run, so the setting stays 'ask'. Picking Apple container then stops with the steps to install it, and
    picking Seatbelt uses it for that run only.
    """
    if override := os.environ.get(BACKEND_ENV):
        if override not in MACOS_BACKENDS:
            raise OdevError(f"{BACKEND_ENV} must be one of {', '.join(MACOS_BACKENDS)}, got {override!r}")
        return override

    framework = _common.framework
    preference = framework.config.ai_macos.sandbox_backend

    if preference != "ask":
        return preference

    from .apple_container import INSTALL_HINT, find_container_bin  # noqa: PLC0415

    installed = find_container_bin() is not None

    if console.bypass_prompt:
        # Nobody to ask (headless, non-interactive, or --headless): prefer the stronger isolation for
        # this run when it is there, but remember nothing, so an interactive run still gets asked.
        return "apple-container" if installed else "seatbelt"

    preference = console.select(
        "Which sandbox should `odev ai` run the AI agent in?",
        choices=[
            (
                "apple-container",
                "Apple container - Linux microVM, the strongest isolation, needs a one-time image build",
            ),
            ("seatbelt", "Seatbelt - macOS sandbox-exec, lighter, nothing to build"),
        ],
        default="apple-container",
    )

    if not installed:
        # Nothing can be remembered yet: the setting stays 'ask' until the CLI is installed.
        if preference == "apple-container":
            raise OdevError(f"{INSTALL_HINT}\nRun odev again once it is installed.")
        return "seatbelt"

    framework.config.ai_macos.sandbox_backend = preference

    if preference == "apple-container":
        _ask_container_settings(framework.config.ai_macos)

    logger.info("Remembered for next time. Change it with `odev config ai_macos`.")
    return preference


def _ask_container_settings(settings) -> None:
    """Offer the Apple container (macOS) microVM settings, once, right after it was chosen as the backend.

    Each question is prefilled with its current value, so pressing Enter all the way through keeps the
    defaults. An invalid memory or image is explained and asked again.
    """
    settings.container_cpus = str(
        console.integer("CPUs of the microVM:", default=int(settings.container_cpus), min_value=1)
    )

    questions = (
        ("container_memory", "Memory of the microVM (e.g. 4g, 2048m)"),
        ("container_image", "Image the microVM runs (the default one is built for you)"),
    )

    for option, message in questions:
        while True:
            answer = console.text(f"{message}:", default=getattr(settings, option))

            try:
                setattr(settings, option, answer)
            except ValueError as error:
                logger.error(str(error))
            else:
                break


def get_sandbox(
    cli: str,
    handler,
    model: str = "auto",
    yolo: bool = False,
    headless: bool = False,
) -> Sandbox:
    """Instantiate the appropriate Sandbox backend for the current platform."""
    return get_sandbox_class()(cli=cli, handler=handler, model=model, yolo=yolo, headless=headless)
