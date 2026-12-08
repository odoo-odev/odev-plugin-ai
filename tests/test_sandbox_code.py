"""odev's own code (odev and its plugins) in the sandbox: read-only, unless the user opened it.

The agent must not change code odev runs outside the sandbox, so odev and its plugins are
mounted read-only over whatever holds them. A folder the user opened read-write that holds
them is a choice made knowingly: there they are writable.
"""

from pathlib import Path

from odev.plugins.odev_plugin_ai.common.sandbox.base import open_code_inside_workspaces


REPOS = Path("/home/u/repos/odoo-odev")
ODEV = REPOS / "odev"
PLUGIN = REPOS / "odev-plugin-ai"
CODE = {ODEV, PLUGIN}


def bind(path: Path, ro: bool, primary: bool = False) -> tuple[Path, Path, bool, bool]:
    return (path, path, ro, primary)


def modes(binds: list[tuple[Path, Path, bool, bool]]) -> dict[Path, bool]:
    """Read-only flag of each bind, by path."""
    return {dst: ro for _src, dst, ro, _primary in binds}


def test_code_stays_read_only_outside_workspaces() -> None:
    binds = [bind(Path("/home/u/project"), ro=False, primary=True), bind(ODEV, ro=True), bind(PLUGIN, ro=True)]
    assert modes(open_code_inside_workspaces(binds, CODE)) == {Path("/home/u/project"): False, ODEV: True, PLUGIN: True}


def test_code_inside_an_opened_folder_is_writable() -> None:
    binds = [bind(REPOS, ro=False, primary=True), bind(ODEV, ro=True), bind(PLUGIN, ro=True)]
    assert modes(open_code_inside_workspaces(binds, CODE)) == {REPOS: False, ODEV: False, PLUGIN: False}


def test_plugin_opened_itself_is_writable() -> None:
    binds = [bind(PLUGIN, ro=False, primary=True), bind(ODEV, ro=True), bind(PLUGIN, ro=True)]
    assert modes(open_code_inside_workspaces(binds, CODE))[ODEV] is True
    assert all(not ro for _s, dst, ro, _p in open_code_inside_workspaces(binds, CODE) if dst == PLUGIN)


def test_read_only_folders_open_nothing() -> None:
    """A folder given read-only (source shown to the agent) does not make the code writable."""
    binds = [bind(REPOS, ro=True, primary=True), bind(PLUGIN, ro=True)]
    assert modes(open_code_inside_workspaces(binds, CODE))[PLUGIN] is True


def test_only_odev_code_is_opened() -> None:
    """Other infrastructure (odev's virtualenv, browsers...) stays read-only inside a workspace."""
    venv = REPOS / "venv"
    binds = [bind(REPOS, ro=False, primary=True), bind(venv, ro=True)]
    assert modes(open_code_inside_workspaces(binds, CODE))[venv] is True


def test_infrastructure_folders_do_not_count_as_workspaces() -> None:
    """Odev's worktrees are writable but not opened by the user: code under them is not opened."""
    worktrees = Path("/home/u/odev/worktrees")
    inside = worktrees / "odev-plugin-ai"
    binds = [bind(worktrees, ro=False), bind(inside, ro=True)]
    assert modes(open_code_inside_workspaces(binds, {inside}))[inside] is True
