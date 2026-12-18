"""`odev run --ai` on customer data runs the agent's code on the host only once asked (audit H2)."""

import os
from pathlib import Path

from odev.plugins.odev_plugin_ai.commands.run import changed_files, drop_compiled, snapshot


def test_changes_are_listed(tmp_path: Path) -> None:
    (tmp_path / "models.py").write_text("a")
    (tmp_path / "gone.py").write_text("a")
    (tmp_path / ".git").mkdir()
    before = snapshot([tmp_path])

    (tmp_path / "models.py").write_text("changed")
    (tmp_path / "gone.py").unlink()
    (tmp_path / "new.py").write_text("x")
    (tmp_path / ".git" / "index").write_text("x")

    assert changed_files(before, snapshot([tmp_path])) == [
        (tmp_path / "gone.py", "-"),
        (tmp_path / "models.py", "~"),
        (tmp_path / "new.py", "+"),
    ]


def test_nothing_changed(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("a")
    assert changed_files(snapshot([tmp_path]), snapshot([tmp_path])) == []


def test_a_file_changed_with_its_date_and_size_put_back(tmp_path: Path) -> None:
    source = tmp_path / "models.py"
    source.write_text("good")
    info = source.stat()
    before = snapshot([tmp_path])

    source.write_text("evil")
    os.utime(source, ns=(info.st_atime_ns, info.st_mtime_ns))

    assert changed_files(before, snapshot([tmp_path])) == [(source, "~")]


def test_virtualenvs_and_caches_are_read_too(tmp_path: Path) -> None:
    before = snapshot([tmp_path])
    planted = tmp_path / ".venv" / "lib" / "sitecustomize.py"
    planted.parent.mkdir(parents=True)
    planted.write_text("evil")
    assert changed_files(before, snapshot([tmp_path])) == [(planted, "+")]


def test_compiled_files_the_agent_left_are_removed(tmp_path: Path) -> None:
    """A `.pyc` runs in place of its source, and nobody reviews one."""
    cache = tmp_path / "__pycache__"
    cache.mkdir()
    old = cache / "old.cpython-312.pyc"
    old.write_bytes(b"untouched")
    before = snapshot([tmp_path])

    planted = cache / "models.cpython-312.pyc"
    planted.write_bytes(b"evil")
    (tmp_path / "models.py").write_text("x")

    changes, dropped = drop_compiled(changed_files(before, snapshot([tmp_path])))
    assert (changes, dropped) == ([(tmp_path / "models.py", "+")], 1)
    assert not planted.exists()
    assert old.exists()
