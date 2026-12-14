param(
    [string]$TaskName = 'CAT-Collector-Autostart',
    [string]$Account = 'collect',
    [int]$Port = 8768,
    [int]$DelaySeconds = 20,
    [switch]$Remove
)
$ErrorActionPreference = 'Stop'

$projectRoot = Split-Path -Parent $PSScriptRoot
$startScript = Join-Path $PSScriptRoot 'start_collector.ps1'
$powershellExe = Join-Path $env:SystemRoot 'System32\WindowsPowerShell\v1.0\powershell.exe'

function Test-Elevated {
    $identity = [Security.Principal.WindowsIdentity]::GetCurrent()
    $principal = New-Object Security.Principal.WindowsPrincipal($identity)
    return $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
}

if (-not (Test-Elevated)) {
    throw '注册计划任务需要管理员权限，请以管理员身份运行本脚本。'
}

$userInfo = Get-CimInstance -ClassName Win32_UserAccount -Filter "LocalAccount='True' AND Name='$Account'"
if (-not $userInfo) {
    throw "本机不存在本地账户 $Account。"
}
if ($userInfo.Disabled) {
    throw "本地账户 $Account 已被禁用。"
}
if (-not (Test-Path -LiteralPath $startScript)) {
    throw "缺少启动脚本：$startScript"
}
if (-not (Test-Path -LiteralPath (Join-Path $projectRoot '.venv\Scripts\python.exe'))) {
    throw "缺少虚拟环境解释器：$projectRoot\.venv\Scripts\python.exe"
}

$fullAccount = "$($userInfo.Domain)\$Account"

if ($Remove) {
    $existing = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
    if ($existing) {
        Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
        "已删除计划任务：$TaskName"
    } else {
        "计划任务不存在：$TaskName"
    }
    exit 0
}

$action = New-ScheduledTaskAction -Execute $powershellExe -WorkingDirectory $projectRoot -Argument (
    '-NoProfile -NonInteractive -ExecutionPolicy Bypass -WindowStyle Hidden -File "{0}" -Port {1}' -f $startScript, $Port
)

$trigger = New-ScheduledTaskTrigger -AtLogOn -User $fullAccount
$trigger.Delay = "PT${DelaySeconds}S"

$principal = New-ScheduledTaskPrincipal -UserId $fullAccount -LogonType Interactive -RunLevel Limited

$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -MultipleInstances IgnoreNew -ExecutionTimeLimit ([TimeSpan]::Zero) -Hidden -StartWhenAvailable

$description = "在 $Account 登录时启动本机采集端（端口 $Port）。仅当该用户交互登录后运行，不保存密码，不以管理员身份运行。"

Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger -Principal $principal `
    -Settings $settings -Description $description -Force | Out-Null

$task = Get-ScheduledTask -TaskName $TaskName
"已注册计划任务：$($task.TaskName)（状态 $($task.State)）"
"触发：登录 $fullAccount 后延迟 $DelaySeconds 秒"
"运行账号：$($task.Principal.UserId) / 登录类型 $($task.Principal.LogonType) / 运行级别 $($task.Principal.RunLevel)"
"动作：$($task.Actions[0].Execute) $($task.Actions[0].Arguments)"
"工作目录：$($task.Actions[0].WorkingDirectory)"
