"""Install and update the PS agent skills from git, without npm or npx.

Replaces `npx skills add odoo-ps/ps-ai-skills -g`: the repository is cloned once under the odev
repositories directory, then the skills a command asks for are brought into the global skills directory
of every supported AI CLI. Agents that resolve a symlinked skill directory get a symlink, so a
weekly `git pull` updates them for free; the ones that do not (Antigravity / `agy`) get a copy.

On top of the repository, the skills shipped with the Odoo source of the version the agent runs
against are installed too: they live under `<worktrees>/<version>/odoo/skills`, change from one
version to the next, and are picked up from whichever worktree the run selected.

Links left behind by a previous npm installation are removed so skills keep being updated here.
"""

import contextlib
import json
import os
import re
import shutil
from datetime import datetime
from pathlib import Path

from odev.common.logging import logging


logger = logging.getLogger(__name__)


SKILLS_REPO = "odoo-ps/ps-ai-skills"
"""Repository holding the PS agent skills."""

_REPOSITORY_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*/[A-Za-z0-9_][A-Za-z0-9_.-]*")
"""What an extra skills repository may be called, as ``organization/name``.

Its clone path is built from it and the agent sandbox mounts that path, so nothing may lead out of
the repositories directory: no `..`, no `.`, no leading dot or dash, no other separator.
"""

# Global skills directory of each supported AI CLI, and whether that agent resolves a symlinked
# skill directory. Antigravity (its IDE and the 'agy' CLI) reads the files directly and does not
# follow symlinks, so its skills are copied in rather than linked.
SKILL_TARGETS = (
    (".claude/skills", True),
    (".gemini/antigravity/skills", False),  # Antigravity IDE
    (".gemini/antigravity-cli/skills", False),  # 'agy', the Antigravity CLI
    (".copilot/skills", True),
    (".config/opencode/skills", True),
)
"""Where skills go per agent, relative to the user home, and whether they are linked or copied."""

NPM_LOCK = ".agents/.skill-lock.json"
"""State file of the `skills` npm CLI, listing the skills it installed and their source."""

MANAGED_MARKER = ".odev-skill-source"
"""Marks a copied skill as managed here, and records the source mtime it was copied at.

Only copies carrying this file are refreshed or pruned: a skill a user dropped in by hand, or
one another tool copied, has no marker and is left untouched.
"""


def _link_target(link: Path) -> Path:
    """Return the path a symlink points to, without resolving it (may be broken)."""
    return Path(os.readlink(link))


def _is_managed(link: Path, roots: list[Path]) -> bool:
    """Whether a symlink points inside one of the directories we install skills from."""
    return link.is_symlink() and any(root in _link_target(link).parents for root in roots)


def _newest_mtime(directory: Path) -> float:
    """Return the most recent mtime found anywhere under the given directory."""
    return max((p.stat().st_mtime for p in directory.rglob("*")), default=0.0)


_SKILL_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,99}")
"""What a skill may be called: its name becomes a link in the agents' folders, on the host."""


def _skill_name(path: Path) -> str | None:
    """Return the name a skill declares in its `SKILL.md`, defaulting to its directory name.

    Agents identify a skill by that name, and it does not always match the directory name.
    None for a name that is not a plain one (``../x``, ``a/b``): it would put the link
    elsewhere than in the skills folder.
    """
    name = path.name
    for line in (path / "SKILL.md").read_text(errors="replace").splitlines()[:20]:
        if line.startswith("name:"):
            name = line.removeprefix("name:").strip().strip("\"'") or path.name
            break

    if _SKILL_NAME.fullmatch(name):
        return name
    logger.warning(f"Skipping the skill in {path}: {name!r} is not a name a skill may have.")
    return None


def _unlink(path: Path) -> bool:
    """Remove a symlink, even a broken one. False if there was none."""
    if not path.is_symlink():
        return False

    path.unlink()
    return True


def _skills_in(skills_root: Path, disabled: set[str]) -> dict[str, Path]:
    """Map the declared name of every skill found under `skills_root` to its directory.

    A skill can be disabled by its declared name as well as by its directory name.
    """
    skills: dict[str, Path] = {}

    if not skills_root.is_dir():
        return skills

    for path in sorted(skills_root.iterdir()):
        if not (path / "SKILL.md").is_file() or path.is_symlink() or path.name in disabled:
            continue

        name = _skill_name(path)

        if name is not None and name not in disabled:
            skills[name] = path

    return skills


def _version_skills_root(odev, version: str) -> Path | None:
    """Return the `skills` directory shipped with the Odoo source of `version`, if present.

    Odoo ships version-specific skills under `<worktrees>/<version>/odoo/skills`. The version is
    normalized the way the rest of the plugin resolves a worktree, but the raw name is tried too
    so a worktree created under an exact string is still found.
    """
    from odev.common.version import OdooVersion  # noqa: PLC0415

    worktrees = odev.home_path / "worktrees"
    names = [version]

    try:
        names.append(str(OdooVersion(version)))
    except Exception as e:  # noqa: BLE001 - a free-form version is not worth failing a run over
        logger.debug(f"Could not normalize version {version!r}: {e}")

    for name in dict.fromkeys(names):
        root = worktrees / name / "odoo" / "skills"
        if root.is_dir():
            return root

    return None


def prune_npm_install(skills: set[str], home: Path, managed_roots: list[Path]) -> list[str]:
    """Unlink from the agents the skills a previous `npx skills add` installation left behind.

    They shadow ours under the same name, which would freeze them to the version installed back
    then. Only skills the npm lock file attributes to our repository and that we are about to
    install ourselves are unlinked, so skills coming from another source or managed by the user
    are never touched.

    Only symlinks are removed, and the copies the npm CLI keeps in `~/.agents/skills` are
    deliberately left alone: users do edit them, and nothing else reads that directory. Deleting
    them is `npx skills remove`'s job, not ours.

    :param skills: Names of the skills we are installing.
    :param home: The user home directory in which agent directories live.
    :param managed_roots: The directories our own links point into, to tell them from leftovers.
    :return: The names of the unlinked skills.
    """
    lock = home / NPM_LOCK

    if not lock.exists():
        return []

    try:
        entries = json.loads(lock.read_text())["skills"]
    except (ValueError, KeyError) as e:
        logger.debug(f"Ignoring unreadable {lock.as_posix()}: {e}")
        return []

    removed: list[str] = []

    for name, entry in sorted(entries.items()):
        if not isinstance(entry, dict) or entry.get("source") != SKILLS_REPO or name not in skills:
            continue

        unlinked = False

        for relative_dir, follows_symlinks in SKILL_TARGETS:
            # npm leaves symlinks behind; the copy-only agents keep their own marked copies.
            if not follows_symlinks:
                continue

            path = home / relative_dir / name

            if _is_managed(path, managed_roots):
                continue  # a link we already own, not a leftover

            if path.exists() and not path.is_symlink():
                logger.warning(
                    f"Skill {name!r} in {relative_dir!r} is a copy, not a link: it will not be updated. "
                    f"Delete {path.as_posix()} to get the version managed by git."
                )
                continue

            unlinked = _unlink(path) or unlinked

        # Only report what was actually there: the lock file keeps listing the skills long after
        # we unlinked them, and this runs before every agent execution.
        if unlinked:
            removed.append(name)

    return removed


def _prune_managed(
    target_dir: Path, wanted: dict[str, Path], managed_roots: list[Path], follows_symlinks: bool
) -> None:
    """Remove our own entries whose skill disappeared from the sources or was disabled."""
    for entry in target_dir.iterdir():
        if entry.name in wanted:
            continue

        if follows_symlinks:
            if _is_managed(entry, managed_roots):
                logger.debug(f"Removing outdated skill {entry.name!r} from {target_dir.as_posix()}")
                entry.unlink()
        elif entry.is_dir() and (entry / MANAGED_MARKER).is_file():
            logger.debug(f"Removing outdated skill {entry.name!r} from {target_dir.as_posix()}")
            shutil.rmtree(entry, ignore_errors=True)


def _install_link(name: str, path: Path, target_dir: Path, managed_roots: list[Path]) -> None:
    """Symlink one skill into an agent that resolves symlinks, never over something we do not own."""
    link = target_dir / name

    if link.is_symlink():
        if not _is_managed(link, managed_roots):
            logger.debug(f"Skipping skill {name!r} in {target_dir.as_posix()}: linked to another location")
        elif _link_target(link) != path:
            link.unlink()
            link.symlink_to(path, target_is_directory=True)
        return

    if link.exists():
        logger.debug(f"Skipping skill {name!r} in {target_dir.as_posix()}: {link.as_posix()} already exists")
        return

    link.symlink_to(path, target_is_directory=True)


def _install_copy(name: str, src: Path, target_dir: Path) -> None:
    """Copy one skill into an agent that does not follow symlinks, refreshing only our own copies."""
    dst = target_dir / name
    marker = dst / MANAGED_MARKER

    if dst.exists() and not (dst.is_dir() and marker.is_file()):
        # A directory or file we did not create: a user's own skill, left untouched.
        logger.debug(f"Skipping skill {name!r} in {target_dir.as_posix()}: {dst.as_posix()} is not managed here")
        return

    source_mtime = _newest_mtime(src)

    if marker.is_file():
        try:
            if float(marker.read_text().strip() or "0") >= source_mtime:
                return  # already up to date
        except ValueError:
            pass  # unreadable marker: refresh anyway
        shutil.rmtree(dst, ignore_errors=True)

    shutil.copytree(src, dst)
    (dst / MANAGED_MARKER).write_text(str(source_mtime))
    logger.debug(f"Copied skill {name!r} into {target_dir.as_posix()}")


def install_skills(skills: dict[str, Path], home: Path, managed_roots: list[Path]) -> None:
    """Install the given `{name: directory}` skills into every supported, installed agent.

    Agents the user does not have are skipped, as `npx skills` does. Existing directories and
    symlinks that we do not own are never overwritten, our own entries are removed once their
    skill disappears from the sources or is disabled, and links a previous npm installation left
    behind are pruned so they stop shadowing ours.

    :param skills: The skills to install, declared name mapped to source directory.
    :param home: The user home directory in which agent directories live.
    :param managed_roots: The directories the sources live under, to tell our links from others'.
    """
    if pruned := prune_npm_install(set(skills), home, managed_roots):
        logger.info(
            f"Unlinked npm-installed skills, now managed by git: {', '.join(pruned)} "
            f"(their former copies remain in {(home / '.agents/skills').as_posix()})"
        )

    for relative_dir, follows_symlinks in SKILL_TARGETS:
        target_dir = home / relative_dir

        # An agent is considered installed if its configuration directory exists, the very check
        # the `skills` npm CLI does before installing anything for it.
        if not target_dir.parent.is_dir():
            continue

        target_dir.mkdir(exist_ok=True)

        _prune_managed(target_dir, skills, managed_roots, follows_symlinks)

        for name, path in skills.items():
            if follows_symlinks:
                _install_link(name, path, target_dir, managed_roots)
            else:
                _install_copy(name, path, target_dir)


def skills_clone_path(odev, repo: str = SKILLS_REPO) -> Path:
    """Local path of a skills repository clone.

    It sits under the odev repositories directory, next to the Odoo repositories and following the
    same `<organization>/<repository>` layout, which is also where :class:`GitConnector` clones it
    by default. The agent sandbox mounts this directory so the skill symlinks pointing into it
    resolve from inside it.

    Defaults to the built-in PS repository; pass one of :func:`extra_skill_repositories` to get the
    clone path of a user-configured one.
    """
    return odev.config.paths.repositories / repo


def extra_skill_repositories(config) -> list[str]:
    """Return the user-configured extra skill repositories, as validated ``organization/name``.

    The built-in PS repository is dropped if listed - it is always installed anyway - and entries
    not shaped like ``organization/name`` (see :data:`_REPOSITORY_NAME`) are skipped with a warning
    rather than failing a run.
    """
    repos: list[str] = []

    for repo in config.skills.sources():
        if repo == SKILLS_REPO:
            continue  # the built-in repository, installed unconditionally

        if not _REPOSITORY_NAME.fullmatch(repo):
            logger.warning(f"Ignoring invalid skills repository {repo!r}: expected 'organization/name[:branch]'.")
            continue

        repos.append(repo)

    return repos


_SAFE_GIT = {
    "core.hooksPath": "/dev/null",
    "core.fsmonitor": "false",
    "protocol.ext.allow": "never",
}
"""What git on the host is told when it runs in a clone a sandbox reads: run no command of the
clone's (hooks, fsmonitor) and no `ext::` remote, whatever its config says. As `git -c`, through
the environment: odev's GitConnector takes no options."""


@contextlib.contextmanager
def _safe_git_env():
    """Run the block with :data:`_SAFE_GIT` in force for every git it starts, then restore the environment."""
    names = (
        "GIT_CONFIG_COUNT",
        *(f"GIT_CONFIG_{kind}_{i}" for i in range(len(_SAFE_GIT)) for kind in ("KEY", "VALUE")),
    )
    saved = {name: os.environ.get(name) for name in names}
    os.environ["GIT_CONFIG_COUNT"] = str(len(_SAFE_GIT))
    for i, (key, value) in enumerate(_SAFE_GIT.items()):
        os.environ[f"GIT_CONFIG_KEY_{i}"], os.environ[f"GIT_CONFIG_VALUE_{i}"] = key, value
    try:
        yield
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _checked_out_branch(git) -> str | None:
    """Return the full name of the branch a clone is on, `None` when it is on none.

    Not `git.branch`, which keeps the last part of the name only: `imp/x` would read as `x`.
    """
    if git.repository is None or git.repository.head.is_detached:
        return None

    return git.repository.active_branch.name


def _switch_branch(git, branch: str) -> None:
    """Check out a branch, also when `git.branch` mistakes the current one for it (`x/main` for `main`)."""
    if git.branch == branch:
        git.repository.git.checkout(branch, quiet=True)
    else:
        git.checkout(branch)


def _refresh_repository(odev, repo: str, pull: bool, branch: str | None = None, refresh: bool = True):
    """Clone or update a skills repository with git's command-running settings off (see `_SAFE_GIT`)."""
    with _safe_git_env():
        return _update_clone(odev, repo, pull, branch, refresh)


def _update_clone(odev, repo: str, pull: bool, branch: str | None = None, refresh: bool = True):
    """Clone a skills repository, or pull it when `pull` is set and the clone already exists.

    Whether a pull is due is decided once by the caller and shared across repositories, so every
    skill clone is refreshed together on the same daily schedule. A `branch` that is not the one
    checked out is switched to right away, whatever the schedule says.

    :param pull: Whether a clone already there is pulled.
    :param branch: Branch to install skills from, the default branch of the repository if `None`.
        An unknown branch is reported and the clone stays on the one it is on.
    :param refresh: Whether git may run at all on a clone already there, to pull it or switch its
        branch. A headless run passes `False`: its output is read by a program, which must get the
        agent's answer only, without waiting for git or reading its logs. The next interactive run
        does the refresh.
    :return: A :class:`GitConnector` to the local clone.
    """
    from odev.common.connectors.git import GitConnector  # noqa: PLC0415

    git = GitConnector(repo, skills_clone_path(odev, repo))

    if not git.exists:
        git.clone(revision=branch)
        return git

    target = branch or getattr(git, "default_branch", None)
    current = _checked_out_branch(git)
    switch = refresh and target is not None and current != target

    if (pull and refresh) or switch:
        git.fetch(detached=False)

        if switch:
            try:
                _switch_branch(git, target)
            except Exception as e:  # noqa: BLE001 - a wrong branch must not leave the agent without skills
                logger.warning(f"Could not switch {repo!r} to branch {target!r}, staying on {current!r}: {e}")

        git.pull(force=True)

    return git


def _managed_roots(odev, config, extras: list[str]) -> list[Path]:
    """Return the directories our skill links point into, to tell them from anyone else's.

    Only the exact `skills` directories of the clones we install from count, never the whole
    repositories directory: a link the user made to another clone there is not ours to prune. The
    extra repositories a previous run installed from are listed too, so that the links of one
    dropped from the config are pruned on the next run. The worktrees directory, where the
    version skills live, is always listed, so those of a '-V' no longer passed are pruned as well.
    """
    previous = [repo for repo in config.skills.installed_repositories if _REPOSITORY_NAME.fullmatch(repo)]
    repos = dict.fromkeys([SKILLS_REPO, *extras, *previous])
    return [*(skills_clone_path(odev, repo) / "skills" for repo in repos), odev.home_path / "worktrees"]


def ensure_skills(odev, config, required: list[str], version: str | None = None, refresh: bool = True) -> None:
    """Install the skills a command needs into the supported agents, from git and the Odoo source.

    The requested skills are taken from the PS repository, cloned and pulled here rather than from
    npm. Every skill of the extra repositories configured in `skills.repositories` is added on top,
    as are the skills shipped with the Odoo source of `version`, so an agent working on a checkout
    gets that version's own guidelines next to the shared and user-provided ones.

    Failures are logged and swallowed: a missing network or SSH key must never prevent an AI agent
    from starting. One bad extra repository does not hold back the others or the built-in skills.

    :param odev: The odev framework instance.
    :param config: The odev configuration.
    :param required: Declared names of the skills the command needs from the PS repository.
    :param version: The Odoo version the agent runs against, whose source skills to add, if any.
    :param refresh: Whether the skills repositories may be pulled (see :func:`_refresh_repository`).
    """
    try:
        config.skills.merge_branch_options(SKILLS_REPO)
        branches = config.skills.sources()

        # Decided once: all skill clones share a single daily refresh schedule and date. A headless
        # run never pulls (see `refresh`).
        pull = refresh and config.skills.is_refresh_needed()
        disabled = set(config.skills.disabled)
        wanted = set(required)

        git = _refresh_repository(odev, SKILLS_REPO, pull, branches.get(SKILLS_REPO), refresh=refresh)

        skills = {name: path for name, path in _skills_in(git.path / "skills", disabled).items() if name in wanted}

        # Every skill of a user-configured repository is installed, not only the required ones:
        # a repository is added here precisely to bring its own skills in.
        extras = extra_skill_repositories(config)

        for repo in extras:
            try:
                extra = _refresh_repository(odev, repo, pull, branches.get(repo), refresh=refresh)
            except Exception as e:  # noqa: BLE001 - a broken extra repo must not sink the others
                logger.warning(f"Could not install skills from {repo!r}: {e}")
                continue

            skills.update(_skills_in(extra.path / "skills", disabled))

        if version and (version_root := _version_skills_root(odev, version)):
            version_skills = _skills_in(version_root, disabled)
            skills.update(version_skills)

            if version_skills:
                logger.info(f"Adding the skills of Odoo {version}: {', '.join(version_skills)}")

        if pull:
            config.skills.date = datetime.now()

        install_skills(skills, Path.home(), _managed_roots(odev, config, extras))

        if config.skills.installed_repositories != extras:
            config.skills.installed_repositories = extras
    except Exception as e:  # noqa: BLE001
        logger.warning(f"Could not install the {SKILLS_REPO!r} skills: {e}")
