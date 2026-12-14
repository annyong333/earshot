# Sets up the "Earshot Worker" scheduled task: start the worker once, hidden,
# when you sign in, and leave it running (it checks for songs once a minute).
# Run again any time to repair the task; it replaces the old one and starts it.
#
#   powershell -ExecutionPolicy Bypass -File scripts\install-worker-task.ps1
#
# Why "conhost.exe --headless" and python.exe rather than pythonw.exe: a venv
# rebuilt by uv can end up with a pythonw.exe that is really the console
# python.exe, and then Windows Terminal pops up over whatever you're doing.
# Starting python.exe inside a headless console can never show a window.

$ErrorActionPreference = 'Stop'
$Repo   = Split-Path $PSScriptRoot -Parent
$Python = Join-Path $Repo '.venv\Scripts\python.exe'
$Name   = 'Earshot Worker'

if (-not (Test-Path $Python)) { throw "No Python environment at $Python" }

$action = New-ScheduledTaskAction -Execute 'conhost.exe' `
    -Argument "--headless `"$Python`" -m earshot.worker --forever" `
    -WorkingDirectory $Repo
$trigger = New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME
$settings = New-ScheduledTaskSettingsSet `
    -ExecutionTimeLimit ([TimeSpan]::Zero) `
    -RestartCount 999 -RestartInterval (New-TimeSpan -Minutes 1) `
    -MultipleInstances IgnoreNew -StartWhenAvailable `
    -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
$principal = New-ScheduledTaskPrincipal -UserId $env:USERNAME -LogonType Interactive -RunLevel Limited

Stop-ScheduledTask -TaskName $Name -ErrorAction SilentlyContinue
Register-ScheduledTask -TaskName $Name -Action $action -Trigger $trigger -Settings $settings `
    -Principal $principal -Force `
    -Description 'Makes Earshot lessons requested from the iPhone app (earshot/worker.py). Starts hidden at sign-in and stays running.' | Out-Null
Start-ScheduledTask -TaskName $Name
Write-Host "'$Name' installed and started."
