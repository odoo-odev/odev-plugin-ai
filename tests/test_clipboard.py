"""The xclip / wl-paste stand-ins serve the image Odesk saved, and nothing else."""

import subprocess
from pathlib import Path

import pytest

from odev.plugins.odev_plugin_ai.common.clipboard import ClipboardFolderError, prepare_clipboard


PNG = b"\x89PNG\r\n\x1a\nfake"


def _run(folder: Path, *argv: str) -> subprocess.CompletedProcess:
    return subprocess.run([str(folder / "bin" / argv[0]), *argv[1:]], capture_output=True, check=False)  # noqa: S603


@pytest.fixture
def clip(tmp_path: Path) -> Path:
    return prepare_clipboard(tmp_path / "clip with space")


def test_nothing_is_served_until_odesk_saves_an_image(clip: Path) -> None:
    assert _run(clip, "xclip", "-selection", "clipboard", "-o", "-t", "TARGETS").returncode == 1
    assert _run(clip, "wl-paste", "--list-types").returncode == 1


def test_the_saved_image_is_served_as_claude_code_asks_for_it(clip: Path) -> None:
    (clip / "image.png").write_bytes(PNG)

    assert _run(clip, "xclip", "-selection", "clipboard", "-o", "-t", "TARGETS").stdout == b"image/png\n"
    assert _run(clip, "xclip", "-selection", "clipboard", "-o", "-t", "image/png").stdout == PNG
    assert _run(clip, "wl-paste", "--list-types").stdout == b"image/png\n"
    assert _run(clip, "wl-paste", "--type", "image/png").stdout == PNG


def test_text_and_copies_are_never_served(clip: Path) -> None:
    (clip / "image.png").write_bytes(PNG)

    assert _run(clip, "wl-paste", "--no-newline").returncode == 1
    assert _run(clip, "xclip", "-selection", "clipboard", "-o").returncode == 1
    assert _run(clip, "xclip", "-selection", "clipboard").returncode == 1
    assert _run(clip, "xsel", "--clipboard", "--output").returncode == 1


def test_a_folder_of_the_user_is_refused(tmp_path: Path) -> None:
    (tmp_path / "notes.txt").write_text("mine")

    with pytest.raises(ClipboardFolderError):
        prepare_clipboard(tmp_path)
    assert not (tmp_path / "bin").exists()


def test_a_prepared_folder_is_accepted_again(clip: Path) -> None:
    (clip / "image.png").write_bytes(PNG)
    assert prepare_clipboard(clip) == clip
