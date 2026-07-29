<#
.SYNOPSIS
  Registers (or removes) the Windows scheduled task that runs the daily optimization loop.

.DESCRIPTION
  The in-session Claude cron dies with the session and expires after 7 days; a Windows scheduled
  task survives reboots and needs no terminal open, which is what "every day at 12:00 MSK"
  actually requires.

  TIME ZONE, read this: Task Scheduler fires in the machine's LOCAL time. This box is on
  Ekaterinburg time (UTC+5), so 12:00 Moscow (UTC+3) is 14:00 local. -MoscowTime handles the
  conversion from whatever the machine's offset is, so the task lands at the right Moscow hour
  even if the box moves time zones.

.PARAMETER MoscowTime
  Target time in Moscow (UTC+3), "HH:mm". Default "12:00".

.PARAMETER Remove
  Unregister the task instead of creating it.

.EXAMPLE
  pwsh -File scripts/schedule_daily_loop.ps1
  pwsh -File scripts/schedule_daily_loop.ps1 -MoscowTime "12:00"
  pwsh -File scripts/schedule_daily_loop.ps1 -Remove
#>
[CmdletBinding()]
param(
  [string]$MoscowTime = "12:00",
  [switch]$Remove
)

$ErrorActionPreference = "Stop"
$TaskName = "RAMCrusher-DailyOptimizationLoop"

if ($Remove) {
  Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
  Write-Host "Removed scheduled task '$TaskName'."
  return
}

$repoRoot = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$runner   = Join-Path $repoRoot "scripts/daily_optimization_loop.ps1"
if (-not (Test-Path $runner)) { throw "runner not found: $runner" }

# Moscow (UTC+3) -> this machine's local wall clock.
$parsed      = [datetime]::ParseExact($MoscowTime, "HH:mm", $null)
$localOffset = (Get-TimeZone).BaseUtcOffset.TotalHours
$localHour   = $parsed.Hour + ($localOffset - 3)
$localTime   = (Get-Date -Hour 0 -Minute $parsed.Minute -Second 0).AddHours($localHour)

# Prefer PowerShell 7 when present, else Windows PowerShell 5.1. Written without the null-
# conditional operator on purpose: `?.` is PS7-only syntax and would be a PARSE error under 5.1,
# i.e. this script would fail to run on exactly the hosts that need the fallback.
$pwshCmd = Get-Command pwsh -ErrorAction SilentlyContinue
$pwsh = if ($pwshCmd) { $pwshCmd.Source } else { (Get-Command powershell).Source }

$action  = New-ScheduledTaskAction -Execute $pwsh `
             -Argument "-NoProfile -ExecutionPolicy Bypass -File `"$runner`"" `
             -WorkingDirectory $repoRoot
$trigger = New-ScheduledTaskTrigger -Daily -At $localTime
# StartWhenAvailable: a laptop that was asleep at the scheduled minute still runs the loop when
# it wakes, instead of silently skipping the day. DontStopIfGoingOnBatteries for the same reason.
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable `
              -DontStopIfGoingOnBatteries -AllowStartIfOnBatteries `
              -ExecutionTimeLimit (New-TimeSpan -Hours 3)

Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger `
  -Settings $settings -Description "RAM Crusher: daily scout -> measure -> adopt loop" -Force | Out-Null

Write-Host "Registered '$TaskName'"
Write-Host ("  fires daily at {0} local (= {1} Moscow; this box is UTC{2:+#;-#;+0})" -f `
            $localTime.ToString("HH:mm"), $MoscowTime, $localOffset)
Write-Host "  runner : $runner"
Write-Host "  logs   : $repoRoot\logs\daily-loop\<date>.log"
Write-Host ""
Write-Host "Verify : Get-ScheduledTask -TaskName '$TaskName' | Get-ScheduledTaskInfo"
Write-Host "Run now: Start-ScheduledTask -TaskName '$TaskName'"
Write-Host "Remove : pwsh -File scripts/schedule_daily_loop.ps1 -Remove"
