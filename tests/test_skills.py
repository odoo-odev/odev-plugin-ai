"""Behaviours of the git-based skills installation in `common/skills.py`.

One test per behaviour, each asserting a single property of the install so the first failure
never hides the rest. They share two fixtures that build a representative file tree on `tmp_path`:

- :func:`installed` installs a set of skills once.
- :func:`pruned` then removes one skill from the sources and disables another, and installs again.

The tree deliberately mixes, in a single home:

- skills from the PS repository, one whose declared name differs from its directory name;
- a version-specific skill shipped under a worktree's Odoo source;
- an `npx skills add` installation (ours, another source's, and the user's own);
- a skill the user symlinks himself, and a plain directory, that must both survive;
- a copy-only agent (`agy`) holding one of the user's own skills.
"""

import json
from configparser import ConfigParser
from pathlib import Path
from types import SimpleNamespace

import pytest

from odev.plugins.odev_plugin_ai.common.skills import (
    MANAGED_MARKER,
    NPM_LOCK,
    SKILL_TARGETS,
    SKILLS_REPO,
    _managed_roots,
    _refresh_repository,
    _skills_in,
    ensure_skills,
    extra_skill_repositories,
    install_skills,
    prune_npm_install,
)


def _target(link: Path) -> Path:
    """Return the path a symlink points to, without resolving it."""
    return link.readlink()


def _make_skill(directory: Path, name: str | None = None) -> None:
    """Create a skill directory with a `SKILL.md` declaring `name` (its directory name by default)."""
    directory.mkdir(parents=True)
    (directory / "SKILL.md").write_text(f"---\nname: {name or directory.name}\n---\n")


@pytest.fixture
def tree(tmp_path: Path) -> SimpleNamespace:
    """Build the representative skills tree and return the paths the tests assert on."""
    clone_root = tmp_path / "repo" / "skills"
    worktrees_root = tmp_path / "worktrees"
    home = tmp_path / "home"
    managed_roots = [clone_root, worktrees_root]
    claude_dir = home / ".claude/skills"
    agy_dir = home / ".gemini/antigravity-cli/skills"

    # Every agent but copilot is installed, hence its configuration directory exists.
    for relative_dir, _ in SKILL_TARGETS:
        if not relative_dir.startswith(".copilot"):
            (home / relative_dir).parent.mkdir(parents=True, exist_ok=True)

    for name in ("odev", "test_skill", "gone"):
        _make_skill(clone_root / name)
    (clone_root / "not_a_skill").mkdir()
    # A skill whose declared name differs from its directory name, as agents see it.
    _make_skill(clone_root / "guidelines_dir", name="'guidelines'")

    # A version-specific skill shipped with the Odoo 20.0 source.
    version_root = worktrees_root / "20.0" / "odoo" / "skills"
    _make_skill(version_root / "odoo-guidelines")

    # An 'npx skills add' installation of two of our skills, plus one from another source and one
    # of the user's own: only ours may be unlinked.
    npm_dir = home / ".agents/skills"
    npm_dir.mkdir(parents=True)
    claude_dir.mkdir()
    for name in ("odev", "guidelines", "find-skills", "mine"):
        (npm_dir / name).mkdir()
        (claude_dir / name).symlink_to(npm_dir / name, target_is_directory=True)
    (home / NPM_LOCK).write_text(
        json.dumps(
            {
                "version": 3,
                "skills": {
                    "odev": {"source": SKILLS_REPO},
                    "guidelines": {"source": SKILLS_REPO},
                    "find-skills": {"source": "obra/superpowers"},
                    "mine": {"source": SKILLS_REPO},  # not in the repository (anymore)
                },
            }
        )
    )

    # A skill the user manages himself, and a real directory: both must survive untouched.
    foreign = tmp_path / "elsewhere" / "test_skill"
    foreign.mkdir(parents=True)
    (claude_dir / "test_skill").symlink_to(foreign, target_is_directory=True)
    (claude_dir / "keep_me").mkdir()

    # A user's own copy sitting in a copy-only (agy) agent: it has no marker, so it must survive.
    agy_dir.mkdir()
    (agy_dir / "mine").mkdir()
    (agy_dir / "mine" / "SKILL.md").write_text("user's own\n")

    skills = {name: path for name, path in _skills_in(clone_root, set()).items() if name in {"odev", "guidelines"}}
    skills.update(_skills_in(version_root, set()))

    return SimpleNamespace(
        home=home,
        claude_dir=claude_dir,
        agy_dir=agy_dir,
        clone_root=clone_root,
        version_root=version_root,
        npm_dir=npm_dir,
        foreign=foreign,
        managed_roots=managed_roots,
        skills=skills,
    )


@pytest.fixture
def installed(tree: SimpleNamespace) -> SimpleNamespace:
    """Install the skills once into the tree."""
    install_skills(tree.skills, tree.home, tree.managed_roots)
    return tree


@pytest.fixture
def pruned(installed: SimpleNamespace) -> SimpleNamespace:
    """Remove `odev` from the repository, disable `guidelines`, and install again."""
    for path in (installed.clone_root / "odev").iterdir():
        path.unlink()
    (installed.clone_root / "odev").rmdir()

    skills = {
        name: path
        for name, path in _skills_in(installed.clone_root, {"guidelines_dir"}).items()
        if name == "guidelines"
    }
    install_skills(skills, installed.home, installed.managed_roots)
    return installed


# --- Links and copies left alone -------------------------------------------------------------


def test_foreign_link_is_kept(installed: SimpleNamespace) -> None:
    """A symlink the user points elsewhere is never overwritten, even under a skill's name."""
    assert _target(installed.claude_dir / "test_skill") == installed.foreign


def test_plain_directory_is_kept(installed: SimpleNamespace) -> None:
    """A real directory the user dropped in is not replaced by a link."""
    keep_me = installed.claude_dir / "keep_me"
    assert keep_me.is_dir() and not keep_me.is_symlink()


def test_other_source_skill_is_not_pruned(installed: SimpleNamespace) -> None:
    """A skill the npm lock attributes to another source keeps its own link."""
    assert _target(installed.claude_dir / "find-skills") == installed.npm_dir / "find-skills"


def test_directory_without_skill_md_is_not_linked(installed: SimpleNamespace) -> None:
    """A directory carrying no `SKILL.md` is not a skill and is not linked."""
    assert not (installed.claude_dir / "not_a_skill").exists()


# --- npm leftovers taken over ----------------------------------------------------------------


def test_npm_leftover_is_relinked_to_git(installed: SimpleNamespace) -> None:
    """One of our skills installed by npm is relinked to the git clone so it updates from now on."""
    assert _target(installed.claude_dir / "odev") == installed.clone_root / "odev"


def test_npm_copy_is_unlinked_not_deleted(installed: SimpleNamespace) -> None:
    """Only the leftover link is removed; the copy npm keeps in `~/.agents/skills` is left alone."""
    assert (installed.npm_dir / "odev").is_dir()


# --- Declared name honoured ------------------------------------------------------------------


def test_declared_name_is_used(installed: SimpleNamespace) -> None:
    """A skill is linked under the name it declares in `SKILL.md`, not its directory name."""
    assert _target(installed.claude_dir / "guidelines") == installed.clone_root / "guidelines_dir"


def test_skill_not_linked_under_directory_name(installed: SimpleNamespace) -> None:
    """The directory name is not used when a declared name differs from it."""
    assert not (installed.claude_dir / "guidelines_dir").exists()


# --- Version skills --------------------------------------------------------------------------


def test_version_skill_is_linked(installed: SimpleNamespace) -> None:
    """A skill shipped with the Odoo source of the version is linked next to the shared ones."""
    assert _target(installed.claude_dir / "odoo-guidelines") == installed.version_root / "odoo-guidelines"


# --- Copy-only agents (agy) ------------------------------------------------------------------


def test_agy_gets_a_copy_not_a_link(installed: SimpleNamespace) -> None:
    """An agent that does not follow symlinks gets a real copy of the skill."""
    odev = installed.agy_dir / "odev"
    assert odev.is_dir() and not odev.is_symlink()


def test_agy_copy_is_marked_managed(installed: SimpleNamespace) -> None:
    """A copy we create carries the marker that lets a later run refresh or prune it."""
    assert (installed.agy_dir / "odev" / MANAGED_MARKER).is_file()


def test_agy_version_skill_is_copied(installed: SimpleNamespace) -> None:
    """Version skills reach copy-only agents too."""
    assert (installed.agy_dir / "odoo-guidelines").is_dir()


def test_agy_user_copy_is_not_overwritten(installed: SimpleNamespace) -> None:
    """An unmarked copy in a copy-only agent is the user's own and is never overwritten."""
    assert (installed.agy_dir / "mine" / "SKILL.md").read_text() == "user's own\n"


# --- Installed-agent detection ---------------------------------------------------------------


def test_uninstalled_agent_is_skipped(installed: SimpleNamespace) -> None:
    """No skills directory is created for an agent whose configuration directory is absent."""
    copilot_dir = next(relative for relative, _ in SKILL_TARGETS if relative.startswith(".copilot"))
    assert not (installed.home / copilot_dir).exists()


# --- Idempotence -----------------------------------------------------------------------------


def test_install_is_idempotent(installed: SimpleNamespace) -> None:
    """A second install leaves the links untouched."""
    install_skills(installed.skills, installed.home, installed.managed_roots)
    assert _target(installed.claude_dir / "odev") == installed.clone_root / "odev"


def test_own_links_are_not_reported_as_leftovers(installed: SimpleNamespace) -> None:
    """The npm-leftover pruning does not report the links we already own."""
    assert not prune_npm_install({"odev", "guidelines"}, installed.home, installed.managed_roots)


# --- Pruning on removal and disabling --------------------------------------------------------


def test_orphan_link_is_pruned(pruned: SimpleNamespace) -> None:
    """A link is removed once its skill disappears from the sources."""
    assert not (pruned.claude_dir / "odev").exists()


def test_orphan_copy_is_pruned(pruned: SimpleNamespace) -> None:
    """A managed copy is removed once its skill disappears from the sources."""
    assert not (pruned.agy_dir / "odev").exists()


def test_disabled_skill_is_removed(pruned: SimpleNamespace) -> None:
    """A skill disabled by its directory name is no longer linked."""
    assert not (pruned.claude_dir / "guidelines").is_symlink()


def test_version_skill_removed_when_out_of_set(pruned: SimpleNamespace) -> None:
    """A version skill is removed once a run no longer asks for it (e.g. a run without '-V')."""
    assert not (pruned.claude_dir / "odoo-guidelines").exists()


def test_foreign_link_survives_pruning(pruned: SimpleNamespace) -> None:
    """Pruning never touches a link the user points elsewhere."""
    assert _target(pruned.claude_dir / "test_skill") == pruned.foreign


def test_agy_user_copy_survives_pruning(pruned: SimpleNamespace) -> None:
    """Pruning never touches an unmarked copy the user owns in a copy-only agent."""
    assert (pruned.agy_dir / "mine" / "SKILL.md").exists()


# --- Extra skill repositories ----------------------------------------------------------------


def _config(repositories: list[str], **options: str) -> SimpleNamespace:
    """A stand-in config with the real `[skills]` section, kept in memory."""
    from odev.plugins.odev_plugin_ai.config import SkillsSection  # noqa: PLC0415

    parser = ConfigParser()
    parser.read_dict({"skills": {"repositories": ",".join(repositories), **options}})
    manager = SimpleNamespace(parser=parser, save=lambda: None, delete=parser.remove_option)
    return SimpleNamespace(skills=SkillsSection("skills", manager))


def test_extra_repositories_are_returned() -> None:
    """Well-formed `organization/name` entries are returned in order."""
    assert extra_skill_repositories(_config(["my-org/skills", "other/more"])) == ["my-org/skills", "other/more"]


def test_builtin_repository_is_dropped() -> None:
    """The built-in PS repository is never returned: it is installed unconditionally anyway."""
    assert extra_skill_repositories(_config([SKILLS_REPO, "my-org/skills"])) == ["my-org/skills"]


def test_malformed_repositories_are_ignored() -> None:
    """Entries not shaped like `organization/name` are skipped rather than failing a run."""
    repos = ["not-a-repo", "a/b/c", "/x", "x/", "ok/one"]
    assert extra_skill_repositories(_config(repos)) == ["ok/one"]


@pytest.mark.parametrize("repo", ["../..", "../.ssh", "org/..", "./x", "org/.", ".ssh/keys", "-x/y", "org/a b"])
def test_repositories_leading_out_of_the_clones_are_ignored(repo: str) -> None:
    """The clone path is built from the name and mounted in the sandbox: it must stay a clone."""
    assert extra_skill_repositories(_config([repo, "ok/one"])) == ["ok/one"]


def test_dotted_repository_names_are_kept() -> None:
    """GitHub allows dots, dashes and underscores in a repository name."""
    assert extra_skill_repositories(_config(["my-org/ai.skills_v2"])) == ["my-org/ai.skills_v2"]


def test_branch_of_a_repository() -> None:
    """`organization/name:branch` names the branch, slashes included, and none means the default one."""
    config = _config([f"{SKILLS_REPO}:imp/x", "my-org/skills : beta", "other/more"])
    assert config.skills.sources() == {SKILLS_REPO: "imp/x", "my-org/skills": "beta", "other/more": None}
    assert extra_skill_repositories(config) == ["my-org/skills", "other/more"]


def test_former_branch_options_are_merged() -> None:
    """`branch` and `branches` move into `repositories` and are gone; a branch named there wins."""
    config = _config(
        ["my-org/skills", "my-org/pinned:mine"],
        branch="wip",
        branches="my-org/skills:beta,my-org/pinned:old,not/listed:x",
    )
    config.skills.merge_branch_options(SKILLS_REPO)
    assert config.skills.repositories == ["my-org/skills:beta", "my-org/pinned:mine", f"{SKILLS_REPO}:wip"]
    assert config.skills.get("branch") is None
    assert config.skills.get("branches") is None


def test_empty_former_branch_options_change_nothing() -> None:
    config = _config(["my-org/skills"], branch="", branches="")
    config.skills.merge_branch_options(SKILLS_REPO)
    assert config.skills.repositories == ["my-org/skills"]
    assert config.skills.get("branch") is None


@pytest.fixture
def clones(tmp_path: Path) -> SimpleNamespace:
    """Three clones under the repositories directory, each with one skill linked into Claude's.

    The built-in one and `my-org/old`, an extra repository a previous run installed from, are ours.
    `other/clone` is linked by the user himself.
    """
    repositories = tmp_path / "repositories"
    claude_dir = tmp_path / "home" / ".claude" / "skills"
    claude_dir.mkdir(parents=True)

    for repo, name in ((SKILLS_REPO, "odev"), ("my-org/old", "old"), ("other/clone", "mine")):
        _make_skill(repositories / repo / "skills" / name)
        (claude_dir / name).symlink_to(repositories / repo / "skills" / name, target_is_directory=True)

    odev = SimpleNamespace(config=SimpleNamespace(paths=SimpleNamespace(repositories=repositories)), home_path=tmp_path)
    config = SimpleNamespace(skills=SimpleNamespace(installed_repositories=["my-org/old"]))
    install_skills(
        {"odev": repositories / SKILLS_REPO / "skills" / "odev"}, tmp_path / "home", _managed_roots(odev, config, [])
    )
    return SimpleNamespace(claude_dir=claude_dir)


def test_link_to_another_clone_is_kept(clones: SimpleNamespace) -> None:
    """A link the user made into a clone we do not install from is not ours to prune."""
    assert (clones.claude_dir / "mine").is_symlink()


def test_dropped_repository_skills_are_pruned(clones: SimpleNamespace) -> None:
    """A repository removed from the config takes its skills away on the next run."""
    assert not (clones.claude_dir / "old").is_symlink()


def test_builtin_skill_stays_linked(clones: SimpleNamespace) -> None:
    assert (clones.claude_dir / "odev").is_symlink()


@pytest.fixture
def skills_git(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """A cloned skills repository on `main` whose refresh is due, recording the git calls."""
    calls: list[str] = []

    class FakeGit:
        exists = True
        path = Path("/nowhere")
        full_branch = "main"
        default_branch = "main"

        def __init__(self, *_args) -> None:
            self.repository = SimpleNamespace(
                head=SimpleNamespace(is_detached=False),
                active_branch=SimpleNamespace(name=self.full_branch),
                git=SimpleNamespace(checkout=lambda revision, **_: calls.append(f"git checkout {revision}")),
            )

        @property
        def branch(self) -> str:
            """The last part of the name only, as the one of odev."""
            return self.full_branch.split("/")[-1]

        def checkout(self, revision=None, **_kwargs) -> None:
            calls.append(f"checkout {revision}")

        def fetch(self, **_kwargs) -> None:
            calls.append("fetch")

        def pull(self, **_kwargs) -> None:
            calls.append("pull")

    monkeypatch.setattr("odev.common.connectors.git.GitConnector", FakeGit)
    monkeypatch.setattr("odev.plugins.odev_plugin_ai.common.skills.install_skills", lambda *a, **k: None)
    config = SimpleNamespace(
        skills=SimpleNamespace(
            date=None,
            is_refresh_needed=lambda: True,
            disabled=[],
            merge_branch_options=lambda _builtin: None,
            sources=dict,
            installed_repositories=[],
        )
    )
    odev = SimpleNamespace(
        config=SimpleNamespace(paths=SimpleNamespace(repositories=Path("/nowhere"))), home_path=Path("/nowhere")
    )
    return SimpleNamespace(calls=calls, config=config, odev=odev, git_cls=FakeGit)


def test_due_refresh_pulls(skills_git: SimpleNamespace) -> None:
    ensure_skills(skills_git.odev, skills_git.config, [])
    assert skills_git.calls == ["fetch", "pull"]
    assert skills_git.config.skills.date is not None


def test_headless_run_does_not_pull(skills_git: SimpleNamespace) -> None:
    """A headless run reads the clone as it is: no git wait, no git logs in its output."""
    ensure_skills(skills_git.odev, skills_git.config, [], refresh=False)
    assert skills_git.calls == []
    assert skills_git.config.skills.date is None


def test_no_pull_leaves_the_clone_alone(skills_git: SimpleNamespace) -> None:
    _refresh_repository(skills_git.odev, SKILLS_REPO, pull=False)
    assert skills_git.calls == []


def test_configured_branch_is_checked_out_before_pull(skills_git: SimpleNamespace) -> None:
    _refresh_repository(skills_git.odev, SKILLS_REPO, pull=False, branch="wip")
    assert skills_git.calls == ["fetch", "checkout wip", "pull"]


def test_current_branch_is_not_checked_out_again(skills_git: SimpleNamespace) -> None:
    _refresh_repository(skills_git.odev, SKILLS_REPO, pull=True, branch="main")
    assert skills_git.calls == ["fetch", "pull"]


def test_current_branch_with_a_slash_is_not_checked_out_again(skills_git: SimpleNamespace) -> None:
    """`imp/x` is not mistaken for `x`, which had every run fetch and check it out again."""
    skills_git.git_cls.full_branch = "imp/x"
    _refresh_repository(skills_git.odev, SKILLS_REPO, pull=False, branch="imp/x")
    assert skills_git.calls == []


def test_branch_ending_like_the_target_is_switched(skills_git: SimpleNamespace) -> None:
    """On `x/main`, `main` is still to be checked out."""
    skills_git.git_cls.full_branch = "x/main"
    _refresh_repository(skills_git.odev, SKILLS_REPO, pull=False, branch=None)
    assert skills_git.calls == ["fetch", "git checkout main", "pull"]


def test_headless_run_does_not_switch_branch(skills_git: SimpleNamespace) -> None:
    """A changed branch waits for the next interactive run: a headless one never runs git."""
    skills_git.config.skills.sources = lambda: {SKILLS_REPO: "wip"}
    ensure_skills(skills_git.odev, skills_git.config, [], refresh=False)
    assert skills_git.calls == []


def test_clearing_branch_switches_back_to_default(skills_git: SimpleNamespace) -> None:
    skills_git.git_cls.full_branch = "beta"
    _refresh_repository(skills_git.odev, SKILLS_REPO, pull=False, branch=None)
    assert skills_git.calls == ["fetch", "checkout main", "pull"]


def _version_command(monkeypatch: pytest.MonkeyPatch, cwd_version: str | None) -> SimpleNamespace:
    from odev.plugins.odev_plugin_ai.common.mixins import AICommandMixin  # noqa: PLC0415

    cmd = SimpleNamespace(args=SimpleNamespace(version=None))
    cmd._version_from_cwd = lambda: cwd_version
    cmd._skills_version = AICommandMixin._skills_version.__get__(cmd)
    return cmd


def test_skills_version_falls_back_to_the_checkout(monkeypatch: pytest.MonkeyPatch) -> None:
    """A module of 20.0 in the current folder brings the 20.0 skills, as it does the 20.0 venv."""
    assert _version_command(monkeypatch, "20.0")._skills_version(None, None) == "20.0"


def test_skills_version_prefers_the_explicit_one(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _version_command(monkeypatch, "20.0")._skills_version(None, "18.0") == "18.0"


def test_skills_version_ignores_the_checkout_with_a_database(monkeypatch: pytest.MonkeyPatch) -> None:
    """A database runs on its own version: the folder must not stand in for it."""
    from odev.plugins.odev_plugin_ai.common import mixins  # noqa: PLC0415

    monkeypatch.setattr(mixins, "LocalDatabase", lambda name: SimpleNamespace(exists=False, version=None))
    assert _version_command(monkeypatch, "20.0")._skills_version("db", None) is None


def test_version_skills_are_announced(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Adding an Odoo version's own skills is said, so a run shows which guidelines the agent got."""
    from odev.plugins.odev_plugin_ai.common import skills as module  # noqa: PLC0415

    _make_skill(tmp_path / "odoo" / "skills" / "odoo-git")
    messages: list[str] = []
    monkeypatch.setattr(module, "_refresh_repository", lambda *a, **k: SimpleNamespace(path=tmp_path / "ps"))
    monkeypatch.setattr(module, "_version_skills_root", lambda odev, version: tmp_path / "odoo" / "skills")
    monkeypatch.setattr(module, "install_skills", lambda *a, **k: None)
    monkeypatch.setattr(module.logger, "info", messages.append)
    config = SimpleNamespace(
        skills=SimpleNamespace(
            is_refresh_needed=lambda: False,
            disabled=[],
            merge_branch_options=lambda _builtin: None,
            sources=dict,
            installed_repositories=[],
        )
    )
    odev = SimpleNamespace(config=SimpleNamespace(paths=SimpleNamespace(repositories=tmp_path)), home_path=tmp_path)

    module.ensure_skills(odev, config, [], version="20.0")

    assert messages == ["Adding the skills of Odoo 20.0: odoo-git"]


def test_a_skill_name_that_is_a_path_is_skipped(tmp_path: Path) -> None:
    """A declared name becomes a link in the agents' folders: `../x` would put it elsewhere (audit H4)."""
    for folder, name in (("evil", "../../.bashrc"), ("slash", "a/b"), ("good", "good-skill")):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "SKILL.md").write_text(f"---\nname: {name}\n---\n")
    assert list(_skills_in(tmp_path, set())) == ["good-skill"]


def test_git_on_a_skills_clone_runs_none_of_its_commands(tmp_path: Path) -> None:
    """A hook planted in a clone must not run when odev refreshes it on the host (audit C5)."""
    import subprocess  # noqa: PLC0415

    from odev.plugins.odev_plugin_ai.common import skills  # noqa: PLC0415

    def git(*args: str) -> None:
        subprocess.run(["git", "-C", str(tmp_path), *args], check=True, capture_output=True)  # noqa: S603, S607

    git("init", "-q")
    marker = tmp_path / "ran"
    hook = tmp_path / ".git/hooks/pre-commit"
    hook.write_text(f"#!/bin/sh\ntouch {marker}\n")
    hook.chmod(0o755)
    with skills._safe_git_env():
        git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "x")
    assert not marker.exists()
    # The environment is back as it was: the same commit runs the hook.
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "y")
    assert marker.exists()


def test_extra_repository_gets_its_own_branch(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """`skills.repositories` picks the branch of an extra repository as of the built-in one."""
    from odev.plugins.odev_plugin_ai.common import skills as module  # noqa: PLC0415

    asked: dict[str, str | None] = {}

    def refresh(odev, repo, pull, branch=None, refresh=True):
        asked[repo] = branch
        return SimpleNamespace(path=tmp_path / repo)

    monkeypatch.setattr(module, "_refresh_repository", refresh)
    monkeypatch.setattr(module, "install_skills", lambda *a, **k: None)
    config = _config([f"{module.SKILLS_REPO}:wip", "my-org/skills:beta", "my-org/other"])
    monkeypatch.setattr(type(config.skills), "is_refresh_needed", lambda _self: False)
    odev = SimpleNamespace(config=SimpleNamespace(paths=SimpleNamespace(repositories=tmp_path)), home_path=tmp_path)

    module.ensure_skills(odev, config, [])

    assert asked == {module.SKILLS_REPO: "wip", "my-org/skills": "beta", "my-org/other": None}
