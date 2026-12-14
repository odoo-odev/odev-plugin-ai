"""`odev run --ai` on customer data runs the agent's code on the host only once asked (audit H2)."""

from pathlib import Path

from odev.plugins.odev_plugin_ai.commands.run import changed_files, snapshot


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
