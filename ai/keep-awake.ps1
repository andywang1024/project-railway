# Keeps Windows from idle-sleeping while the training (warm-up self-play and loop.py) runs (same request a video player
# makes; no power settings are changed). Exits on its own when loop.py is no longer running.
Add-Type -Namespace Win32 -Name Power -MemberDefinition @'
[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);
'@
$ES_CONTINUOUS = [uint32]"0x80000000"
$ES_SYSTEM_REQUIRED = [uint32]"0x00000001"
[Win32.Power]::SetThreadExecutionState($ES_CONTINUOUS -bor $ES_SYSTEM_REQUIRED) | Out-Null
Start-Sleep -Seconds 120
while (Get-CimInstance Win32_Process -Filter "Name='python.exe' or Name='node.exe' or Name='bash.exe' or Name='sh.exe'" | Where-Object { $_.CommandLine -match 'loop\.py|selfplay\.ts|start-training' }) {
	Start-Sleep -Seconds 60
}
[Win32.Power]::SetThreadExecutionState($ES_CONTINUOUS) | Out-Null
"training finished, keep-awake released"
