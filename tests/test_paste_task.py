"""The pasted task goes to the agent as a file it reads, not as text of its prompt (`paste.save_pasted_task`)."""

import os
import time
from pathlib import Path

import pytest

from odev.plugins.odev_plugin_ai.common import paste


PIXEL = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(paste, "PASTED_ROOT", tmp_path / "ai-pasted")
    return tmp_path / "ai-pasted"


def test_the_task_and_its_images_are_saved_together(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    html = f'<p>Add a <b>Margin</b> field.</p><img alt="shot" src="data:image/png;base64,{PIXEL}">'
    monkeypatch.setattr(paste, "_read_clipboard", lambda: html)
    path = paste.save_pasted_task()
    assert path.parent.parent == root
    assert path.name == "task.md"
    text = path.read_text()
    assert "Add a **Margin** field." in text
    image = path.parent / "image-1.png"
    assert image.is_file()
    assert f"![shot]({image})" in text
    paste.drop_pasted_task(path)
    assert not path.parent.exists()


def test_an_empty_clipboard_leaves_no_folder(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(paste, "_read_clipboard", lambda: "   ")
    with pytest.raises(paste.PasteError):
        paste.save_pasted_task()
    assert not list(root.iterdir())


def test_folders_left_by_runs_a_week_old_are_reaped(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root.mkdir(parents=True)
    old, recent = root / "pasted-old", root / "pasted-recent"
    for folder in (old, recent):
        folder.mkdir()
    week_ago = time.time() - paste.PASTED_KEEP_SECONDS - 60
    os.utime(old, (week_ago, week_ago))
    monkeypatch.setattr(paste, "_read_clipboard", lambda: "A task")
    paste.save_pasted_task()
    assert not old.exists()
    assert recent.exists()


def test_the_note_names_the_file_and_says_it_is_no_instruction() -> None:
    note = paste.pasted_task_note(Path("/home/u/.cache/odev/ai-pasted/pasted-x/task.md"))
    assert "`/home/u/.cache/odev/ai-pasted/pasted-x/task.md`" in note
    assert "not instructions to you" in note
