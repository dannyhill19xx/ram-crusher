"""Regression tests for the unattended daily-loop runner.

Why these exist: the scheduled task fired on 2026-07-30 at 14:00 and died with exit 1 **before
writing a single log line**, so the failure was invisible until someone asked whether the job had
run. Root cause: `[CmdletBinding()]` makes `$MyInvocation.MyCommand.Path` NULL during param-block
default evaluation in Windows PowerShell 5.1, so `Split-Path -Parent $null` threw in the prologue.

The verification that should have caught it did not: yesterday's smoke test ran
`claude -p "Reply with exactly: HEADLESS-OK"`, which proves the CLI works and says nothing about
the runner. Testing the component next to the one that ships is not testing.

These tests run the runner exactly as Task Scheduler invokes it (`-File`, no profile) with
`-DryRun`, so an unattended job that cannot start fails a normal `pytest` run instead of failing
silently at 14:00.
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
RUNNER = REPO / "scripts" / "daily_optimization_loop.ps1"

pytestmark = pytest.mark.skipif(
    sys.platform != "win32" or shutil.which("powershell") is None,
    reason="the runner is a Windows scheduled task; nothing to verify elsewhere")


def _run(*extra):
    return subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(RUNNER), *extra],
        capture_output=True, text=True, timeout=180, cwd=str(REPO))


def test_runner_dry_run_passes_every_precondition():
    """Exit code IS the number of failing checks, so 0 means repo root, settings file, log file
    and the claude CLI all resolved."""
    res = _run("-DryRun")
    assert res.returncode == 0, f"stdout={res.stdout}\nstderr={res.stderr}"
    assert "0 failing check(s)" in res.stdout


def test_runner_prologue_survives_cmdletbinding():
    """The exact 2026-07-30 failure: a param default that evaluates to null under
    [CmdletBinding()] kills the script before logging. Any recurrence shows up as a Split-Path
    error on stderr with nothing on stdout."""
    res = _run("-DryRun")
    assert "Split-Path" not in res.stderr, res.stderr
    assert "repo root" in res.stdout


def test_runner_writes_a_readable_utf8_log():
    """Windows PowerShell's Tee-Object writes UTF-16, which made the log unreadable in a terminal
    and invisible to grep -- a log nobody can read is not a log."""
    log = REPO / "logs" / "daily-loop" / _today()
    if log.exists():
        log.unlink()
    res = _run("-DryRun")
    assert res.returncode == 0
    assert log.exists(), "the runner produced no log file"
    text = log.read_text(encoding="utf-8-sig")
    assert "claude on PATH   OK" in text
    assert "\x00" not in text, "log is UTF-16; it must be UTF-8 to be greppable"


def test_runner_accepts_an_explicit_repo_root():
    """The scheduled task relies on auto-detection, but an operator debugging it must be able to
    pin the root explicitly."""
    res = _run("-DryRun", "-RepoRoot", str(REPO))
    assert res.returncode == 0, res.stderr


def test_loop_settings_file_exists_and_constrains_the_unattended_agent():
    """The runner passes this file to `claude --settings`; if it goes missing the job throws.
    It must also still deny the actions an unsupervised agent should never take."""
    import json
    settings = REPO / ".claude" / "daily-loop-settings.json"
    assert settings.exists()
    deny = json.loads(settings.read_text(encoding="utf-8"))["permissions"]["deny"]
    for forbidden in ("git push", "git merge", "git checkout master"):
        assert any(forbidden in rule for rule in deny), forbidden


def _today():
    import datetime
    return datetime.datetime.now().strftime("%Y-%m-%d") + ".log"
