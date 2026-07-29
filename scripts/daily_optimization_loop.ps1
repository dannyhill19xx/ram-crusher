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
  [string]$RepoRoot = (Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)),
  [string]$Model = ""
)

$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $RepoRoot

$stamp   = Get-Date -Format "yyyy-MM-dd"
$logDir  = Join-Path $RepoRoot "logs/daily-loop"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$logFile = Join-Path $logDir "$stamp.log"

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

"=== daily optimization loop: $(Get-Date -Format 'u') ===" | Tee-Object -FilePath $logFile
try {
  & claude @claudeArgs 2>&1 | Tee-Object -FilePath $logFile -Append
  $code = $LASTEXITCODE
} catch {
  $_ | Out-String | Tee-Object -FilePath $logFile -Append
  $code = 1
}
"=== finished: $(Get-Date -Format 'u') exit=$code ===" | Tee-Object -FilePath $logFile -Append
exit $code
