"""The pre-launch secret scan reports where secrets are, never what they are."""

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from odev.plugins.odev_plugin_ai.commands import ai_scan
from odev.plugins.odev_plugin_ai.commands.ai_scan import AIScanCommand
from odev.plugins.odev_plugin_ai.common import secret_scan
from odev.plugins.odev_plugin_ai.common.mixins import AICommandMixin


LEAK = {"RuleID": "aws-access-token", "File": "/w/a.env", "StartLine": 3, "Secret": "REDACTED", "Match": "KEY=REDACTED"}


def completed(code, out=""):
    return subprocess.CompletedProcess([], code, stdout=out, stderr="")


def test_scan_keeps_rule_file_line_only(monkeypatch, tmp_path):
    monkeypatch.setattr(secret_scan.subprocess, "run", lambda *a, **k: completed(1, json.dumps([LEAK])))
    findings = secret_scan.scan_path(tmp_path)
    assert findings == [secret_scan.Finding("aws-access-token", "/w/a.env", 3)]
    assert "REDACTED" not in json.dumps([vars(f) for f in findings])


def test_scan_command_is_redacted_and_ungited(monkeypatch, tmp_path):
    seen = []
    envs = []
    monkeypatch.delenv("GITLEAKS_CONFIG", raising=False)
    monkeypatch.delenv("GITLEAKS_CONFIG_TOML", raising=False)

    def fake_run(cmd, **k):
        seen.append(cmd)
        envs.append(k.get("env", {}))
        return completed(0, "[]")

    monkeypatch.setattr(secret_scan.subprocess, "run", fake_run)
    assert secret_scan.scan_path(tmp_path) == []
    assert {"--no-git", "--redact", "--max-target-megabytes"} <= set(seen[0])
    assert "GITLEAKS_CONFIG_TOML" in envs[0]
    assert "node_modules" in envs[0]["GITLEAKS_CONFIG_TOML"]


def test_scan_errors(monkeypatch, tmp_path):
    monkeypatch.setattr(secret_scan.subprocess, "run", lambda *a, **k: completed(2))
    with pytest.raises(secret_scan.ScanError):
        secret_scan.scan_path(tmp_path)


def test_report_without_gitleaks(monkeypatch, tmp_path):
    monkeypatch.setattr(secret_scan.shutil, "which", lambda name: None)
    assert secret_scan.build_report([tmp_path])["status"] == "unavailable"


def test_report_schema(monkeypatch, tmp_path):
    monkeypatch.setattr(secret_scan.shutil, "which", lambda name: "/bin/gitleaks")
    monkeypatch.setattr(secret_scan.subprocess, "run", lambda *a, **k: completed(1, json.dumps([LEAK])))
    assert secret_scan.build_report([tmp_path, tmp_path / "missing"]) == {
        "status": "findings",
        "scanned": [str(tmp_path)],
        "findings": [{"rule": "aws-access-token", "file": "/w/a.env", "line": 3}],
        "failed": [],
    }


def test_a_failed_scan_is_not_clean(monkeypatch, tmp_path):
    """Gitleaks giving up on a folder (timeout, bad config...) must not let an agent start as if it were clean."""
    monkeypatch.setattr(secret_scan.shutil, "which", lambda name: "/bin/gitleaks")
    monkeypatch.setattr(secret_scan.subprocess, "run", lambda *a, **k: completed(2, ""))
    report = secret_scan.build_report([tmp_path])
    assert report["status"] == "error"
    assert report["failed"] == [str(tmp_path)]
    assert report["scanned"] == []


@pytest.mark.parametrize(
    ("status", "findings", "failed", "code"),
    [("clean", [], [], 0), ("findings", [{}], [], 1), ("unavailable", [], [], 2), ("clean", [], ["/x"], 2)],
)
def test_exit_code(status, findings, failed, code):
    assert ai_scan.exit_code({"status": status, "findings": findings, "failed": failed}) == code


def test_json_format_prints_only_the_report(monkeypatch, capsys, tmp_path):
    report = {"status": "findings", "scanned": [], "findings": [{"rule": "r", "file": "f", "line": 1}], "failed": []}

    def noisy(paths, **kwargs):
        print("log line")  # noqa: T201 - odev logs on stdout
        return report

    monkeypatch.setattr(ai_scan, "build_report", noisy)
    cmd = AIScanCommand.__new__(AIScanCommand)
    cmd.args = SimpleNamespace(paths=[str(tmp_path)], format="json", mode=None)

    with pytest.raises(SystemExit) as exit_info:
        cmd.run()

    captured = capsys.readouterr()
    assert exit_info.value.code == 1
    assert json.loads(captured.out) == report
    assert "log line" in captured.err


def command(monkeypatch, *, headless=False, answer=False):
    monkeypatch.setattr(secret_scan.shutil, "which", lambda name: "/bin/gitleaks")
    return SimpleNamespace(
        args=SimpleNamespace(headless=headless),
        console=SimpleNamespace(confirm=lambda *a, **k: answer),
        odev=SimpleNamespace(worktrees_path=Path("/nonexistent/worktrees")),
    )


@pytest.mark.parametrize(
    ("headless", "answer", "expected"),
    [(True, True, False), (False, True, True), (False, False, False)],
)
def test_findings_gate(monkeypatch, tmp_path, headless, answer, expected):
    cmd = command(monkeypatch, headless=headless, answer=answer)
    report = {"status": "findings", "failed": [], "findings": [{"rule": "r", "file": "f", "line": 1}]}
    monkeypatch.setattr("odev.plugins.odev_plugin_ai.common.mixins.build_report", lambda paths, **k: report)
    assert AICommandMixin._ensure_no_secrets(cmd, [str(tmp_path)], []) is expected


def test_missing_gitleaks_blocks_headless(monkeypatch, tmp_path):
    cmd = command(monkeypatch, headless=True)
    monkeypatch.setattr(
        "odev.plugins.odev_plugin_ai.common.mixins.build_report",
        lambda paths, **k: {"status": "unavailable", "failed": [], "findings": []},
    )
    assert AICommandMixin._ensure_no_secrets(cmd, [str(tmp_path)], []) is False


def git(repo, *args):
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)  # noqa: S603, S607


@pytest.fixture
def worktree(tmp_path):
    """An odev-like worktree: one git checkout with every kind of uncommitted file, and a loose file."""
    root = tmp_path / "worktrees" / "20.0"
    repo = root / "odoo"
    repo.mkdir(parents=True)
    git(repo, "init", "-q")
    (repo / ".gitignore").write_text(".env\nnode_modules/\n")
    (repo / "committed.py").write_text("x = 1\n")
    (repo / "changed.py").write_text("y = 1\n")
    git(repo, "add", ".")
    git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "init")
    (repo / "changed.py").write_text("y = 2\n")
    (repo / "addons").mkdir()
    (repo / "addons" / "new.py").write_text("z = 1\n")
    (repo / ".env").write_text("KEY=1\n")
    (repo / "node_modules").mkdir()
    (repo / "node_modules" / "dep.js").write_text("1\n")
    (root / "notes.txt").write_text("hello\n")
    return root


def test_uncommitted_files_leave_committed_code_out(worktree):
    files = {f.relative_to(worktree).as_posix() for f in secret_scan._uncommitted_files(worktree)}
    assert files == {"odoo/changed.py", "odoo/addons/new.py", "odoo/.env", "notes.txt"}


def test_scan_uncommitted_reports_real_paths(monkeypatch, worktree):
    seen = []

    def fake_scan(path):
        seen.extend(sorted(p.relative_to(path).as_posix() for p in Path(path).rglob("*") if p.is_file()))
        return [secret_scan.Finding("generic-api-key", str(Path(path) / "odoo" / ".env"), 1)]

    monkeypatch.setattr(secret_scan, "scan_path", fake_scan)
    findings = secret_scan.scan_uncommitted(worktree)
    assert "odoo/committed.py" not in seen
    assert "odoo/.env" in seen
    assert findings == [secret_scan.Finding("generic-api-key", str(worktree / "odoo" / ".env"), 1)]


def test_trusted_roots_only_narrow_what_is_under_them(monkeypatch, tmp_path, worktree):
    calls = []
    monkeypatch.setattr(secret_scan, "scan_path", lambda path: calls.append(("full", str(path))) or [])
    monkeypatch.setattr(secret_scan, "scan_uncommitted", lambda path: calls.append(("narrow", str(path))) or [])
    other = tmp_path / "project"
    other.mkdir()
    secret_scan.scan_paths([worktree, other], trusted=[tmp_path / "worktrees"])
    assert sorted(calls) == [("full", str(other)), ("narrow", str(worktree))]


def test_uncommitted_git_narrows_every_directory(monkeypatch, tmp_path, worktree):
    calls = []
    monkeypatch.setattr(secret_scan, "scan_path", lambda path: calls.append(("full", str(path))) or [])
    monkeypatch.setattr(secret_scan, "scan_uncommitted", lambda path: calls.append(("narrow", str(path))) or [])
    other = tmp_path / "project"
    other.mkdir()
    secret_scan.scan_paths([worktree, other], uncommitted_git=True)
    assert sorted(calls) == [("narrow", str(other)), ("narrow", str(worktree))]


def test_uncommitted_files_inside_git_subdirectory(worktree):
    sub = worktree / "odoo" / "addons"
    files = {f.relative_to(sub).as_posix() for f in secret_scan._uncommitted_files(sub)}
    assert files == {"new.py"}


def test_trusted_scan_roots_include_worktrees_and_odoo_core_repos(tmp_path):
    odev = SimpleNamespace(
        worktrees_path=tmp_path / "worktrees",
        config=SimpleNamespace(
            paths=SimpleNamespace(repositories=tmp_path / "repos", upgrade=tmp_path / "repos" / "odoo" / "upgrade")
        ),
    )
    roots = secret_scan.trusted_scan_roots(odev)
    assert tmp_path / "worktrees" in roots
    assert tmp_path / "repos" / "odoo" / "odoo" in roots
    assert tmp_path / "repos" / "odoo" / "enterprise" in roots


def test_already_scanned_env_skips_redundant_scan(monkeypatch, tmp_path):
    child = tmp_path / "proj"
    child.mkdir()
    monkeypatch.setenv("ODEV_SCANNED_DIRS", str(tmp_path))
    called = []
    monkeypatch.setattr(
        "odev.plugins.odev_plugin_ai.common.mixins.build_report",
        lambda paths, **k: called.append(paths) or {"status": "clean", "failed": [], "findings": []},
    )
    cmd = command(monkeypatch)
    assert AICommandMixin._ensure_no_secrets(cmd, [str(child)], []) is True
    assert called == []


def test_dedupe_drops_descendants(tmp_path):
    child = tmp_path / "sub" / "project"
    child.mkdir(parents=True)
    sibling = tmp_path / "other"
    sibling.mkdir()
    assert secret_scan._dedupe_paths([str(child), str(tmp_path), str(sibling)]) == [str(tmp_path)]
