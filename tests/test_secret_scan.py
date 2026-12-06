"""The pre-launch secret scan reports where secrets are, never what they are."""

import json
import subprocess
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


@pytest.mark.parametrize(
    ("status", "findings", "failed", "code"),
    [("clean", [], [], 0), ("findings", [{}], [], 1), ("unavailable", [], [], 2), ("clean", [], ["/x"], 2)],
)
def test_exit_code(status, findings, failed, code):
    assert ai_scan.exit_code({"status": status, "findings": findings, "failed": failed}) == code


def test_json_format_prints_only_the_report(monkeypatch, capsys, tmp_path):
    report = {"status": "findings", "scanned": [], "findings": [{"rule": "r", "file": "f", "line": 1}], "failed": []}

    def noisy(paths):
        print("log line")  # noqa: T201 - odev logs on stdout
        return report

    monkeypatch.setattr(ai_scan, "build_report", noisy)
    cmd = AIScanCommand.__new__(AIScanCommand)
    cmd.args = SimpleNamespace(paths=[str(tmp_path)], format="json")

    with pytest.raises(SystemExit) as exit_info:
        cmd.run()

    captured = capsys.readouterr()
    assert exit_info.value.code == 1
    assert json.loads(captured.out) == report
    assert "log line" in captured.err


def command(monkeypatch, *, headless=False, allow=False, answer=False):
    monkeypatch.setattr(secret_scan.shutil, "which", lambda name: "/bin/gitleaks")
    cmd = SimpleNamespace(
        args=SimpleNamespace(headless=headless, allow_secrets=allow, scan_files=[]),
        console=SimpleNamespace(confirm=lambda *a, **k: answer),
    )
    cmd._confirm_secret_scan = AICommandMixin._confirm_secret_scan.__get__(cmd)
    return cmd


@pytest.mark.parametrize(
    ("headless", "allow", "answer", "expected"),
    [(True, False, True, False), (True, True, False, True), (False, False, True, True), (False, False, False, False)],
)
def test_findings_gate(monkeypatch, tmp_path, headless, allow, answer, expected):  # noqa: PLR0913, PLR0917
    cmd = command(monkeypatch, headless=headless, allow=allow, answer=answer)
    report = {"status": "findings", "failed": [], "findings": [{"rule": "r", "file": "f", "line": 1}]}
    monkeypatch.setattr("odev.plugins.odev_plugin_ai.common.mixins.build_report", lambda paths: report)
    assert AICommandMixin._ensure_no_secrets(cmd, [str(tmp_path)], []) is expected


def test_missing_gitleaks_blocks_headless(monkeypatch, tmp_path):
    cmd = command(monkeypatch, headless=True)
    monkeypatch.setattr(
        "odev.plugins.odev_plugin_ai.common.mixins.build_report",
        lambda paths: {"status": "unavailable", "failed": [], "findings": []},
    )
    assert AICommandMixin._ensure_no_secrets(cmd, [str(tmp_path)], []) is False
