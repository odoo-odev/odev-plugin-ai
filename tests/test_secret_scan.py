"""The pre-launch secret scan reports where secrets are, never what they are."""

import json
import subprocess
from types import SimpleNamespace

import pytest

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
    monkeypatch.setattr(secret_scan.subprocess, "run", lambda cmd, **k: seen.append(cmd) or completed(0, "[]"))
    assert secret_scan.scan_path(tmp_path) == []
    assert {"--no-git", "--redact"} <= set(seen[0])


def test_scan_errors(monkeypatch, tmp_path):
    monkeypatch.setattr(secret_scan.subprocess, "run", lambda *a, **k: completed(2))
    with pytest.raises(secret_scan.ScanError):
        secret_scan.scan_path(tmp_path)


def test_report_line(capsys):
    secret_scan.emit_report("findings", ["/w"], [secret_scan.Finding("r", "f", 1)], [])
    out = capsys.readouterr().out
    assert out.startswith("ODEV_SECRET_SCAN ")
    assert json.loads(out.split(" ", 1)[1])["findings"] == [{"rule": "r", "file": "f", "line": 1}]


def command(monkeypatch, *, headless=False, allow=False, answer=False):
    monkeypatch.setattr(secret_scan.shutil, "which", lambda name: "/bin/gitleaks")
    cmd = SimpleNamespace(
        args=SimpleNamespace(headless=headless, allow_secrets=allow, scan_files=[]),
        console=SimpleNamespace(confirm=lambda *a, **k: answer),
    )
    cmd._confirm_secret_scan = AICommandMixin._confirm_secret_scan.__get__(cmd)
    cmd._print_findings = lambda findings: None
    return cmd


@pytest.mark.parametrize(
    ("headless", "allow", "answer", "expected"),
    [(True, False, True, False), (True, True, False, True), (False, False, True, True), (False, False, False, False)],
)
def test_findings_gate(monkeypatch, tmp_path, headless, allow, answer, expected):  # noqa: PLR0913, PLR0917
    cmd = command(monkeypatch, headless=headless, allow=allow, answer=answer)
    monkeypatch.setattr(
        "odev.plugins.odev_plugin_ai.common.mixins.scan_paths",
        lambda paths: ([secret_scan.Finding("r", "f", 1)], []),
    )
    assert AICommandMixin._ensure_no_secrets(cmd, [str(tmp_path)], []) is expected


def test_missing_gitleaks_blocks_headless(monkeypatch, tmp_path):
    cmd = command(monkeypatch, headless=True)
    monkeypatch.setattr("odev.plugins.odev_plugin_ai.common.mixins.gitleaks_available", lambda: False)
    assert AICommandMixin._ensure_no_secrets(cmd, [str(tmp_path)], []) is False
