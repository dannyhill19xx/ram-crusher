<#
.SYNOPSIS
  Runs one iteration of the daily optimization loop headlessly (docs/DAILY-OPTIMIZATION-LOOP.md).

.DESCRIPTION
  Invoked by the Windows scheduled task registered by scripts/schedule_daily_loop.ps1, or by
  hand. Everything the agent is allowed to do is declared in .claude/daily-loop-settings.json,
  passed explicitly below -- this script deliberately does NOT pass
  --dangerously-skip-permissions; an allowlist that can be read and reviewed is the point.

  Those boundaries live in their OWN settings file rather than the project's .claude/settings.json
  because they are rules for an agent running unsupervised (never push, never touch master), not
  universal safety rules. Project-wide they also blocked a human operator who had explicitly asked
  for a push.

  Output is teed to logs/daily-loop/<date>.log so a failed unattended run is diagnosable.
  The agent's own findings go to docs/optimization/daily/<date>.md, committed on a branch.

.PARAMETER RepoRoot
  Repository root. Defaults to the parent of this script's directory.

.PARAMETER Model
  Model alias passed to claude (default: the CLI's configured default).

.EXAMPLE
  pwsh -File scripts/daily_optimization_loop.ps1
#>
[CmdletBinding()]
param(
  # Resolved in the BODY, not here. Windows PowerShell 5.1 leaves $PSScriptRoot EMPTY during
  # param-block default evaluation (it is populated in the body, and in PS7 everywhere), so a
  # default referencing it throws before the script can log anything — measured, not assumed.
  [string]$RepoRoot = "",
  [string]$Model = "",
  # Verify the job can run (paths, settings file, claude on PATH) without spending an agent run.
  # Without this the only way to test the scheduled task was to let it do a full day's work.
  [switch]$DryRun
)

$ErrorActionPreference = "Stop"
if (-not $RepoRoot) {
  $here = if ($PSScriptRoot) { $PSScriptRoot } else { Split-Path -Parent $MyInvocation.MyCommand.Path }
  $RepoRoot = Split-Path -Parent $here
}
Set-Location -LiteralPath $RepoRoot

$stamp   = Get-Date -Format "yyyy-MM-dd"
$logDir  = Join-Path $RepoRoot "logs/daily-loop"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$logFile = Join-Path $logDir "$stamp.log"

# Tee-Object in Windows PowerShell 5.1 writes UTF-16 with no -Encoding switch, which makes the log
# unreadable in a terminal and un-greppable. Write UTF-8 explicitly instead.
function Write-Log {
  param([Parameter(ValueFromPipeline = $true)][string]$Line)
  process {
    Write-Output $Line
    Add-Content -LiteralPath $script:logFile -Value $Line -Encoding UTF8
  }
}

# The prompt stays SHORT and points at the committed protocol: a prompt is not a good place to
# keep a process, because it cannot be reviewed in a diff. The protocol file can.
$prompt = @"
Run one iteration of this repository's daily optimization loop.

Read docs/DAILY-OPTIMIZATION-LOOP.md first and follow it exactly, including its hard
boundaries (never commit to master, never report a number no command produced, never gate on a
run marked contaminated, never install system software or download >5GB without asking).

Today is $stamp. Work on branch opt/$stamp.

Mission context: this project serves a long-context Russian RAG product on cheap, GPU-less CPU
boxes. An optimization only counts if it measurably improves prefill/TTFT, decode speed, RAM
footprint, or retrieval quality on THIS class of hardware, verified by bench/ with the quality
gate intact. Check the protocol's standing backlog before scouting for something new -- several
items there are already scored and only blocked on effort.

Finish by appending docs/optimization/daily/$stamp.md, committing on the branch, and printing a
short report: what improved, by how much, measured how, and what you rejected and why. If
nothing improved today, say so plainly -- an honest negative result is a successful run.
"@

$settings = Join-Path $RepoRoot ".claude/daily-loop-settings.json"
if (-not (Test-Path $settings)) { throw "loop settings not found: $settings" }

$claudeArgs = @("-p", $prompt, "--settings", $settings)
if ($Model) { $claudeArgs += @("--model", $Model) }

# [datetime]::UtcNow, not Get-Date -Format 'u': .NET's "u" specifier appends a literal Z WITHOUT
# converting, so on a UTC+5 box it stamped local time and labelled it UTC. A log that lies about
# its own timestamps is worse than one with no timestamps.
"=== daily optimization loop: $([datetime]::UtcNow.ToString('yyyy-MM-dd HH:mm:ss')) UTC ===" | Write-Log

if ($DryRun) {
  $claudeCmd = Get-Command claude -ErrorAction SilentlyContinue
  $checks = [ordered]@{
    "repo root"      = (Test-Path (Join-Path $RepoRoot ".git"))
    "loop settings"  = (Test-Path $settings)
    "log writable"   = (Test-Path $logFile)
    "claude on PATH" = [bool]$claudeCmd
  }
  foreach ($k in $checks.Keys) {
    "{0,-16} {1}" -f $k, $(if ($checks[$k]) { "OK" } else { "FAIL" }) | Write-Log
  }
  "claude path      $(if ($claudeCmd) { $claudeCmd.Source } else { '(not found)' })" | Write-Log
  $bad = @($checks.Values | Where-Object { -not $_ }).Count
  "=== dry run finished: $bad failing check(s) ===" | Write-Log
  exit $bad
}

try {
  & claude @claudeArgs 2>&1 | Write-Log
  $code = $LASTEXITCODE
} catch {
  $_ | Out-String | Write-Log
  $code = 1
}
"=== finished: $([datetime]::UtcNow.ToString('yyyy-MM-dd HH:mm:ss')) UTC exit=$code ===" | Write-Log
exit $code
