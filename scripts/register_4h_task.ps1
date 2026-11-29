param([switch]$Apply)

$ErrorActionPreference = 'Stop'
$TaskName = 'QuantCore Forward Paper 4H'
$Repo = Split-Path -Parent $PSScriptRoot
$Command = [System.Security.SecurityElement]::Escape(
    (Join-Path $PSScriptRoot 'run_paper_update.cmd')
)
$Directory = [System.Security.SecurityElement]::Escape($Repo)
$UserId = [System.Security.SecurityElement]::Escape(
    [System.Security.Principal.WindowsIdentity]::GetCurrent().Name
)
$UtcNow = [DateTime]::UtcNow
$Next = $UtcNow.Date.AddHours(4 * [Math]::Floor($UtcNow.Hour / 4)).AddMinutes(5)
if ($Next -le $UtcNow) { $Next = $Next.AddHours(4) }
$Boundary = $Next.ToString("yyyy-MM-dd'T'HH:mm:ss'Z'")
$Xml = @"
<?xml version="1.0" encoding="UTF-8"?>
<Task version="1.2" xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">
  <Triggers>
    <TimeTrigger>
      <Repetition><Interval>PT4H</Interval></Repetition>
      <StartBoundary>$Boundary</StartBoundary>
      <Enabled>true</Enabled>
    </TimeTrigger>
    <LogonTrigger>
      <Enabled>true</Enabled>
      <UserId>$UserId</UserId>
    </LogonTrigger>
  </Triggers>
  <Principals>
    <Principal id="Owner">
      <UserId>$UserId</UserId>
      <LogonType>InteractiveToken</LogonType>
      <RunLevel>LeastPrivilege</RunLevel>
    </Principal>
  </Principals>
  <Settings>
    <MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy>
    <DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>
    <StopIfGoingOnBatteries>false</StopIfGoingOnBatteries>
    <StartWhenAvailable>true</StartWhenAvailable>
    <ExecutionTimeLimit>PT1H</ExecutionTimeLimit>
    <Enabled>true</Enabled>
  </Settings>
  <Actions Context="Owner">
    <Exec>
      <Command>cmd.exe</Command>
      <Arguments>/d /c ""$Command""</Arguments>
      <WorkingDirectory>$Directory</WorkingDirectory>
    </Exec>
  </Actions>
</Task>
"@

if (-not $Apply) {
    Write-Output "Dry run. schtasks.exe /Create /TN ""$TaskName"" /XML <task-xml>"
    Write-Output $Xml
    return
}

$Temporary = [IO.Path]::GetTempFileName()
try {
    [IO.File]::WriteAllText($Temporary, $Xml, [Text.UTF8Encoding]::new($false))
    & schtasks.exe /Create /TN $TaskName /XML $Temporary
    if ($LASTEXITCODE -ne 0) { throw "schtasks.exe exited $LASTEXITCODE" }
} finally {
    Remove-Item -LiteralPath $Temporary
}
