"""Recursive .git protection in the AI sandbox.

Writable workspaces may contain one or many git repositories (nested folders,
worktrees, submodules). ``.git/hooks`` and ``.git/config`` (plus worktree ``.git``
pointer files) are mounted read-only so the agent cannot plant hooks or config
options that execute on the host outside the sandbox, while ``.git`` itself stays
read-write (and pinned as a mountpoint) so ``git commit`` and ``git checkout`` work.
"""

import shutil
import subprocess
from pathlib import Path

import pytest

from odev.plugins.odev_plugin_ai.common.sandbox import base
from odev.plugins.odev_plugin_ai.common.sandbox.base import (
    ExecutionSpec,
    collect_git_protection_binds,
    collect_protected_config_masks,
    forget_git_entries,
    prefetch_git_entries,
)
from odev.plugins.odev_plugin_ai.common.sandbox.bwrap import BwrapSandbox
from odev.plugins.odev_plugin_ai.common.sandbox.seatbelt import SeatbeltSandbox


def _make_repo(path: Path, *, with_worktree_config: bool = False) -> Path:
    git_dir = path / ".git"
    (git_dir / "hooks").mkdir(parents=True)
    (git_dir / "objects").mkdir(parents=True)
    (git_dir / "HEAD").write_text("ref: refs/heads/main\n")
    (git_dir / "config").write_text("[core]\n\trepositoryformatversion = 0\n")
    if with_worktree_config:
        (git_dir / "config.worktree").write_text("[core]\n")
    return git_dir


@pytest.fixture(autouse=True)
def _no_leftover_scans():
    base._git_scans.clear()
    yield
    base._git_scans.clear()


def _wait_for_scans() -> None:
    for _started, future in list(base._git_scans.values()):
        future.result(timeout=10)


def _bind(src: Path, dst: Path | None = None, ro: bool = False, primary: bool = True) -> tuple[Path, Path, bool, bool]:
    return (src, dst or src, ro, primary)


def test_single_repo_pins_git_dir_and_protects_hooks_and_config(tmp_path: Path) -> None:
    git_dir = _make_repo(tmp_path, with_worktree_config=True)

    result = collect_git_protection_binds([_bind(tmp_path)])

    assert result == [
        (git_dir, git_dir, False),
        (git_dir / "hooks", git_dir / "hooks", True),
        (git_dir / "config", git_dir / "config", True),
        (git_dir / "config.worktree", git_dir / "config.worktree", True),
    ]


def test_missing_hooks_folder_is_created_and_protected(tmp_path: Path) -> None:
    """A repository without a hooks folder must not let the agent create one git would run on the host."""
    git_dir = _make_repo(tmp_path)
    (git_dir / "hooks").rmdir()

    result = collect_git_protection_binds([_bind(tmp_path)])

    assert (git_dir / "hooks").is_dir()
    assert (git_dir / "hooks", git_dir / "hooks", True) in result


def test_recursive_discovery_finds_nested_repos_and_worktrees(tmp_path: Path) -> None:
    repo_a = _make_repo(tmp_path / "repo_a")
    nested = _make_repo(tmp_path / "repo_a" / "vendor" / "nested_repo")
    group_b = _make_repo(tmp_path / "group" / "repo_b")

    # Worktree directory with a .git file pointing to repo_a/.git/worktrees/wt1
    wt_dir = tmp_path / "repo_a_wt"
    wt_dir.mkdir()
    wt_git_file = wt_dir / ".git"
    wt_git_file.write_text(f"gitdir: {repo_a / 'worktrees' / 'wt1'}\n")
    wt_meta = repo_a / "worktrees" / "wt1"
    wt_meta.mkdir(parents=True)
    (wt_meta / "gitdir").write_text(str(wt_git_file))
    (wt_meta / "config.worktree").write_text("[core]\n")
    (wt_meta / "commondir").write_text("../..\n")

    result = collect_git_protection_binds([_bind(tmp_path)])
    by_dst = {dst: ro for _src, dst, ro in result}

    assert by_dst[repo_a] is False
    assert by_dst[repo_a / "hooks"] is True
    assert by_dst[repo_a / "config"] is True
    assert by_dst[wt_meta / "gitdir"] is True
    assert by_dst[wt_meta / "config.worktree"] is True
    assert by_dst[wt_meta / "commondir"] is True

    assert by_dst[nested] is False
    assert by_dst[nested / "hooks"] is True
    assert by_dst[nested / "config"] is True

    assert by_dst[group_b] is False
    assert by_dst[group_b / "hooks"] is True
    assert by_dst[group_b / "config"] is True

    assert by_dst[wt_git_file] is True


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(  # noqa: S603 - fixed argv, test-owned arguments
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],  # noqa: S607 - git resolved on PATH
        cwd=cwd,
        check=True,
        capture_output=True,
        env={"GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_NOSYSTEM": "1", "PATH": "/usr/bin:/bin"},
    )


def test_worktree_outside_writable_binds_has_its_metadata_read_only(tmp_path: Path) -> None:
    """A worktree the sandbox cannot see looks prunable there: its metadata must not be deletable."""
    workspace = tmp_path / "workspace"
    repo = workspace / "repo"
    repo.mkdir(parents=True)
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "commit", "-q", "--allow-empty", "-m", "init")
    _git(repo, "worktree", "add", "-q", "-b", "inside", str(workspace / "inside"))
    _git(repo, "worktree", "add", "-q", "-b", "outside", str(tmp_path / "outside"))
    _git(repo, "worktree", "add", "-q", "-b", "dead", str(tmp_path / "dead"))
    shutil.rmtree(tmp_path / "dead")
    admin = repo / ".git" / "worktrees"

    result = collect_git_protection_binds([_bind(workspace), _bind(tmp_path / "outside", ro=True)])
    by_dst = {dst: ro for _src, dst, ro in result}

    assert by_dst[admin / "outside"] is True
    assert admin / "outside" / "gitdir" not in by_dst
    # Commits in a visible worktree write HEAD, index and logs into its metadata folder.
    assert admin / "inside" not in by_dst
    assert by_dst[admin / "inside" / "gitdir"] is True
    assert admin / "dead" not in by_dst
    assert by_dst[admin / "dead" / "gitdir"] is True


def test_submodules_under_git_modules_are_protected(tmp_path: Path) -> None:
    git_dir = _make_repo(tmp_path)
    sub_mod = git_dir / "modules" / "my_sub"
    (sub_mod / "hooks").mkdir(parents=True)
    (sub_mod / "HEAD").write_text("ref: refs/heads/main\n")
    (sub_mod / "config").write_text("[core]\n")

    result = collect_git_protection_binds([_bind(tmp_path)])
    by_dst = {dst: ro for _src, dst, ro in result}

    assert by_dst[sub_mod] is False
    assert by_dst[sub_mod / "hooks"] is True
    assert by_dst[sub_mod / "config"] is True


def test_read_only_binds_and_skipped_dirs_are_ignored(tmp_path: Path) -> None:
    ro_repo = tmp_path / "ro_repo"
    _make_repo(ro_repo)

    rw_workspace = tmp_path / "rw_workspace"
    _make_repo(rw_workspace / "node_modules" / "pkg")
    _make_repo(rw_workspace / ".venv" / "pkg")

    result = collect_git_protection_binds([_bind(ro_repo, ro=True), _bind(rw_workspace, ro=False)])
    assert result == []


def test_overlapping_rw_binds_are_deduplicated(tmp_path: Path) -> None:
    sub = tmp_path / "odev-plugin-ai"
    git_dir = _make_repo(sub)

    result = collect_git_protection_binds([_bind(tmp_path), _bind(sub)])
    dsts = [dst for _src, dst, _ro in result]

    assert len(dsts) == len(set(dsts))
    assert (git_dir, git_dir, False) in result
    assert (git_dir / "hooks", git_dir / "hooks", True) in result
    assert (git_dir / "config", git_dir / "config", True) in result


def test_remapped_bind_preserves_guest_destination(tmp_path: Path) -> None:
    host_ws = tmp_path / "host"
    git_dir = _make_repo(host_ws / "repo")
    guest_ws = Path("/workspace")

    result = collect_git_protection_binds([_bind(host_ws, guest_ws)])

    assert result == [
        (git_dir, guest_ws / "repo" / ".git", False),
        (git_dir / "hooks", guest_ws / "repo" / ".git" / "hooks", True),
        (git_dir / "config", guest_ws / "repo" / ".git" / "config", True),
    ]


def test_scan_started_ahead_of_time_is_used(tmp_path: Path) -> None:
    git_dir = _make_repo(tmp_path / "repo")
    prefetch_git_entries([tmp_path])
    _wait_for_scans()

    # Made after the scan: proves the result comes from the scan started ahead of time.
    _make_repo(tmp_path / "later")

    result = collect_git_protection_binds([_bind(tmp_path)])

    assert [dst for _src, dst, ro in result if not ro] == [git_dir]
    assert base._git_scans == {}


def test_stale_or_forgotten_scans_are_walked_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    stale_root, skills_root = tmp_path / "stale", tmp_path / "skills"
    _make_repo(stale_root / "repo")
    _make_repo(skills_root / "repo")
    prefetch_git_entries([stale_root, skills_root])
    _wait_for_scans()

    late_stale = _make_repo(stale_root / "later")
    late_skills = _make_repo(skills_root / "cloned")
    started, future = base._git_scans[stale_root]
    base._git_scans[stale_root] = (started - base._GIT_SCAN_MAX_AGE - 1, future)
    forget_git_entries([skills_root / "cloned"])

    result = collect_git_protection_binds([_bind(stale_root), _bind(skills_root)])
    pinned = [dst for _src, dst, ro in result if not ro]

    assert late_stale in pinned
    assert late_skills in pinned


def test_bwrap_layers_git_protection_after_workspace_binds(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    git_dir = _make_repo(workspace / "repo")
    wt = workspace / "wt"
    wt.mkdir()
    wt_git = wt / ".git"
    wt_git.write_text(f"gitdir: {git_dir}\n")

    sandbox = BwrapSandbox.__new__(BwrapSandbox)
    cmd: list[str] = []
    spec = ExecutionSpec(
        agent_cmd=["claude"],
        final_binds=[_bind(workspace)],
        agent_dirs=[],
        env={},
        secrets=[],
        cwd=str(workspace),
        playground=tmp_path / "playground",
        sandbox_tmp=tmp_path / "tmp",
        proxy_dir=tmp_path / "pg",
        pg_data_dir=tmp_path / "pgdata",
    )
    sandbox._apply_final_bindings(cmd, spec, tmp_path / "home")

    ws_idx = cmd.index(str(workspace))
    git_idx = cmd.index(str(git_dir))
    hooks_idx = cmd.index(str(git_dir / "hooks"))
    config_idx = cmd.index(str(git_dir / "config"))
    wt_idx = cmd.index(str(wt_git))

    assert ws_idx < git_idx < hooks_idx < config_idx
    assert cmd[git_idx - 1] == "--bind-try"
    assert cmd[hooks_idx - 1] == "--ro-bind-try"
    assert cmd[config_idx - 1] == "--ro-bind-try"
    assert cmd[wt_idx - 1] == "--ro-bind-try"


def test_seatbelt_denies_git_hooks_and_config_after_rw_allow(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    git_dir = _make_repo(workspace / "repo")
    wt = workspace / "wt"
    wt.mkdir()
    wt_git = wt / ".git"
    wt_git.write_text(f"gitdir: {git_dir}\n")

    sandbox = SeatbeltSandbox.__new__(SeatbeltSandbox)
    spec = ExecutionSpec(
        agent_cmd=["claude"],
        final_binds=[_bind(workspace)],
        agent_dirs=[],
        env={},
        secrets=[],
        cwd=str(workspace),
        playground=tmp_path / "playground",
        sandbox_tmp=tmp_path / "tmp",
        proxy_dir=tmp_path / "pg",
        pg_data_dir=tmp_path / "pgdata",
    )

    profile = sandbox._build_profile(
        spec=spec,
        host_home=tmp_path / "home",
        chrome_wrapper=tmp_path / "chrome",
        secrets_file=None,
        launcher=tmp_path / "launcher.sh",
    )

    allow_line = f'(allow file-write* (subpath "{workspace.resolve()}"))'
    deny_hooks = f'(deny file-write* (subpath "{(git_dir / "hooks").resolve()}"))'
    deny_config = f'(deny file-write* (literal "{(git_dir / "config").resolve()}"))'
    deny_wt = f'(deny file-write* (literal "{wt_git.resolve()}"))'

    assert allow_line in profile
    assert deny_hooks in profile
    assert deny_config in profile
    assert deny_wt in profile
    assert profile.index(allow_line) < profile.index(deny_hooks)
    assert profile.index(allow_line) < profile.index(deny_config)
    assert profile.index(allow_line) < profile.index(deny_wt)


def test_collect_protected_config_masks_covers_odesk_dirs(tmp_path):
    """Writable binds exposing Odesk's config or storage are masked; RO or unrelated binds are not."""
    home = tmp_path / "home"
    odesk_cfg = home / ".config" / "odev-desk"
    odesk_cfg.mkdir(parents=True)
    other = tmp_path / "project"
    other.mkdir()

    # Broad parent bind (~/.config) masks the nested Odesk directory.
    masks = collect_protected_config_masks([_bind(home / ".config")], home)
    assert odesk_cfg in masks

    # Direct bind of a subdirectory inside Odesk's config masks that bind itself.
    sub = odesk_cfg / "profiles"
    sub.mkdir()
    assert collect_protected_config_masks([_bind(sub)], home) == [sub]

    # Read-only or unrelated binds produce no mask.
    assert collect_protected_config_masks([_bind(odesk_cfg, ro=True), _bind(other)], home) == []


def test_seatbelt_secrets_stay_denied_under_a_writable_parent(tmp_path: Path) -> None:
    """A writable home or ~/.config must not lift the deny on ~/.ssh or Odesk's settings (last rule wins)."""
    home = tmp_path / "home"
    (home / ".ssh").mkdir(parents=True)
    sandbox = SeatbeltSandbox.__new__(SeatbeltSandbox)
    spec = ExecutionSpec(
        agent_cmd=["claude"],
        final_binds=[_bind(home)],
        agent_dirs=[],
        env={},
        secrets=[],
        cwd=str(home),
        playground=tmp_path / "playground",
        sandbox_tmp=tmp_path / "tmp",
        proxy_dir=tmp_path / "pg",
        pg_data_dir=tmp_path / "pgdata",
        pg_process=object(),
    )

    profile = sandbox._build_profile(
        spec=spec,
        host_home=home,
        chrome_wrapper=tmp_path / "chrome",
        secrets_file=None,
        launcher=tmp_path / "launcher.sh",
    ).splitlines()

    allow_home = profile.index(f'(allow file-write* (subpath "{home.resolve()}"))')
    deny_ssh = profile.index(f'(deny file-write* (subpath "{(home / ".ssh").resolve()}"))')
    assert allow_home < deny_ssh
    assert not any(str((tmp_path / "pgdata").resolve()) in line for line in profile)
