"""Pulling the Odoo worktree of a run on the `repositories.interval` schedule (`AICommandMixin`)."""

from configparser import ConfigParser
from contextlib import suppress
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from odev.plugins.odev_plugin_ai import config as ai_config
from odev.plugins.odev_plugin_ai.common import mixins
from odev.plugins.odev_plugin_ai.common.mixins import AICommandMixin


def ai_section() -> ai_config.AiSection:
    """The `ai` section of a config kept in memory."""
    parser = ConfigParser()
    parser.add_section("ai")
    config = SimpleNamespace(parser=parser, save=lambda: None, delete=parser.remove_option)
    return ai_config.AiSection("ai", config)


def command(tmp_path: Path, due: bool = True, cwd_version: str | None = None) -> SimpleNamespace:
    """A command whose odev records the commands it runs instead of running them."""
    commands: list[tuple[str, ...]] = []

    def run_command(*argv: str) -> bool:
        commands.append(argv)
        return True

    cmd = SimpleNamespace(
        commands=commands,
        odev=SimpleNamespace(
            worktrees_path=tmp_path,
            config=SimpleNamespace(repositories=SimpleNamespace(is_pull_needed=lambda _name: due), ai=ai_section()),
            run_command=run_command,
        ),
        _version_from_cwd=lambda: cwd_version,
    )
    cmd._pull_odoo_worktree = AICommandMixin._pull_odoo_worktree.__get__(cmd)
    cmd._odoo_worktree_of_run = AICommandMixin._odoo_worktree_of_run.__get__(cmd)
    return cmd


def test_due_worktree_is_pulled(tmp_path: Path) -> None:
    (tmp_path / "18.0").mkdir()
    cmd = command(tmp_path)
    cmd._pull_odoo_worktree("18.0")
    assert cmd.commands == [("pull", "-V", "18.0")]


def test_worktree_not_due_is_left_alone(tmp_path: Path) -> None:
    (tmp_path / "18.0").mkdir()
    cmd = command(tmp_path, due=False)
    cmd._pull_odoo_worktree("18.0")
    assert cmd.commands == []


def test_missing_worktree_is_not_created(tmp_path: Path) -> None:
    """Pulling is not cloning: a worktree the developer never made stays unmade."""
    cmd = command(tmp_path)
    cmd._pull_odoo_worktree("18.0")
    assert cmd.commands == []


def test_failed_pull_does_not_stop_the_run(tmp_path: Path) -> None:
    (tmp_path / "18.0").mkdir()
    cmd = command(tmp_path)

    def fail(*_argv: str) -> None:
        raise RuntimeError("offline")

    cmd.odev.run_command = fail
    cmd._pull_odoo_worktree("18.0")


@pytest.mark.parametrize("error", [None, RuntimeError("offline"), KeyboardInterrupt()])
def test_unfinished_pull_waits_a_day(tmp_path: Path, error: BaseException | None) -> None:
    """Failed or interrupted, a pull that takes minutes is not started again by every launch."""
    (tmp_path / "18.0").mkdir()
    cmd = command(tmp_path)
    succeed = cmd.odev.run_command

    def fail(*_argv: str) -> bool:
        if error is not None:
            raise error
        return False

    cmd.odev.run_command = fail
    with suppress(KeyboardInterrupt):
        cmd._pull_odoo_worktree("18.0")

    cmd.odev.run_command = succeed
    cmd._pull_odoo_worktree("18.0")
    assert cmd.commands == []

    cmd.odev.config.ai.set_pull_attempt("18.0", datetime.now() - timedelta(days=1, minutes=1))
    cmd._pull_odoo_worktree("18.0")
    assert cmd.commands == [("pull", "-V", "18.0")]


def test_finished_pull_leaves_the_schedule_to_odev(tmp_path: Path) -> None:
    """With `repositories.interval` at 0, every launch pulls."""
    (tmp_path / "18.0").mkdir()
    cmd = command(tmp_path)
    cmd._pull_odoo_worktree("18.0")
    cmd._pull_odoo_worktree("18.0")
    assert cmd.commands == [("pull", "-V", "18.0")] * 2


def test_attempt_is_kept_by_worktree(tmp_path: Path) -> None:
    (tmp_path / "19.0").mkdir()
    cmd = command(tmp_path)
    cmd.odev.config.ai.set_pull_attempt("18.0", datetime.now())
    cmd._pull_odoo_worktree("19.0")
    assert cmd.commands == [("pull", "-V", "19.0")]


def test_database_worktree_is_the_one_it_runs_on(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A database on a custom worktree pulls that one, not the one named after its version."""
    process = SimpleNamespace(worktree="18.0-custom")
    monkeypatch.setattr(mixins, "LocalDatabase", lambda _name: SimpleNamespace(exists=True, process=process))
    assert command(tmp_path, cwd_version="17.0")._odoo_worktree_of_run("db") == "18.0-custom"


def test_unknown_database_pulls_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The checkout must not stand in for a database's version."""
    monkeypatch.setattr(mixins, "LocalDatabase", lambda _name: SimpleNamespace(exists=False, process=None))
    assert command(tmp_path, cwd_version="17.0")._odoo_worktree_of_run("db") is None


def test_without_database_the_checkout_names_the_worktree(tmp_path: Path) -> None:
    assert command(tmp_path, cwd_version="17.0")._odoo_worktree_of_run(None) == "17.0"
