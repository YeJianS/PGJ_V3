#Requires -Version 5.1
#Requires -RunAsAdministrator
param([switch]$Undo)
$ErrorActionPreference = 'Stop'
$path = 'HKLM:\SOFTWARE\Microsoft\Windows NT\CurrentVersion\Winlogon'
$policy = 'HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\Policies\System'
$backup = Join-Path $env:ProgramFiles 'PGJ-Collector-Logon.json'
$fields = @('AutoAdminLogon','DefaultUserName','DefaultDomainName','DefaultPassword')
function Restore-CollectorLogon {
    $saved = Get-Content -LiteralPath $backup -Raw -Encoding UTF8 | ConvertFrom-Json
    if ($saved.HostName -ne $env:COMPUTERNAME) { throw 'Backup belongs to another computer.' }
    foreach ($item in $saved.Fields) {
        if ($item.Name -notin $fields) { throw 'Unknown backup field.' }
        if ($item.Present) {
            New-ItemProperty -Path $path -Name $item.Name -Value $item.Value -PropertyType $item.Kind -Force | Out-Null
        } elseif ((Get-Item $path).GetValueNames() -contains $item.Name) {
            Remove-ItemProperty -LiteralPath $path -Name $item.Name
        }
    }
}
if ($Undo) {
    Restore-CollectorLogon
    Write-Output 'Previous logon configuration restored.'
    return
}
$account = Get-LocalUser -Name collect
$admins = Get-LocalGroupMember -SID S-1-5-32-544
if (!$account.Enabled -or ($admins.SID.Value -contains $account.SID.Value)) { throw 'Expected a standard collect account.' }
if ($account.PasswordLastSet -or $account.PasswordRequired) { throw 'Password configured. Use Microsoft Sysinternals Autologon instead.' }
if ((Get-CimInstance Win32_ComputerSystem).PartOfDomain) { throw 'Domain policy requires administrator review.' }
$settings = Get-ItemProperty $policy
if ($settings.DisableCAD -eq 0 -or ([string]$settings.legalnoticecaption).Trim([char]0).Trim() -or ([string]$settings.legalnoticetext).Trim([char]0).Trim()) {
    throw 'A local logon policy needs administrator review.'
}
$key = Get-Item $path
if ($key.GetValue('AutoAdminLogon') -eq '1' -or $key.GetValueNames() -contains 'DefaultPassword' -or
    $key.GetValueNames() -contains 'AutoLogonCount' -or (Test-Path -LiteralPath $backup)) {
    throw 'Existing logon settings or backup found. No changes made.'
}
$task = Get-ScheduledTask -TaskName CAT-Collector-Autostart
if ($task.State -eq 'Disabled' -or ($task.Principal.UserId -notin @('collect', $account.SID.Value, "$env:COMPUTERNAME\collect"))) {
    throw 'Check collector startup task.'
}
$previous = foreach ($name in $fields) {
    $present = $key.GetValueNames() -contains $name
    $kind = if ($present) { $key.GetValueKind($name).ToString() }
    [pscustomobject]@{Name=$name;Present=$present;Kind=$kind;Value=$key.GetValue($name)}
}
@{HostName=$env:COMPUTERNAME;Fields=$previous} | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $backup -Encoding UTF8
try {
    $values = [ordered]@{DefaultUserName='collect';DefaultDomainName=$env:COMPUTERNAME;DefaultPassword='';AutoAdminLogon='1'}
    foreach ($name in $values.Keys) {
        $kind = 'String'
        New-ItemProperty -Path $path -Name $name -Value $values[$name] -PropertyType $kind -Force | Out-Null
        if ((Get-Item $path).GetValue($name) -cne $values[$name]) { throw "Verification failed for $name" }
    }
} catch {
    Restore-CollectorLogon
    throw
}
Write-Output "Configured collect. Verify at the next startup. Hold Shift at startup to sign in manually. Backup $backup"
