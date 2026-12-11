# Starts (or resumes) a v6 run in its own hidden process, plus the keep-awake helper. Launch this
# script itself through WMI (Invoke-CimMethod Win32_Process Create), so nothing hangs under the
# Claude session's process tree; stop with ai\runs\stop-v6.ps1 [-Run <name>].
# Defaults are v5's training settings from it133 (obs-ext net, value-only fast samples, c=0.5,
# window 10, 1.5 epochs, 200/50 sims x 1000 games) without routine evals (--eval-every 0).
#   main league run : -Run v6     -Pool <runs>\v6-config\pool-main.json  -Extra '--league-prob','0.5'
#   exploiter       : -Run v6-e1  -Pool <runs>\v6-config\pool-exploit-it133.json -Extra '--league-prob','1','--league-seats','3'
#   style opponent  : -Run v6-sb  -Pool ...exploit... -Extra '--league-prob','1','--league-seats','3','--agent-extra',',bonus=brewery,bonusW=1'
#   control (v5)    : -Run v6-ctrl (no -Pool: the champions + baseline league of v5)
# -Prior: earlier data sets that fill the window at the start (e.g. v5 it124-it133).
# -Extra: further loop.py options; they come after the defaults, so they override them.
param([Parameter(Mandatory)][string]$Run, [string]$Runs = (Join-Path $PSScriptRoot 'runs'),
	[string]$Init = '', [string]$Pool = '', [string[]]$Prior = @(), [string[]]$Extra = @(), [int]$Iters = 300)
$ai = $PSScriptRoot
$py = "$Runs\..\.venv\Scripts\python.exe"
if (-not $Init) { $Init = "$Runs\v5\weights\it133.json" }
New-Item -ItemType Directory -Force "$Runs\$Run" | Out-Null
$loopArgs = @('loop.py', '--run', "`"$Runs\$Run`"", '--iters', $Iters, '--init-weights', "`"$Init`"", '--hidden', '512', '--blocks', '4',
	'--c', '0.5', '--window', '10', '--epochs', '1.5', '--max-regress', '0.01', '--gpu', '--threads', '15',
	'--fast-record', '1', '--value-only', '--eval-every', '0')
if ($Pool) { $loopArgs += @('--pool', "`"$Pool`"") }
$loopArgs += $Extra
if ($Prior.Count) { $loopArgs += @('--prior-data') + ($Prior | ForEach-Object { "`"$_`"" }) }
Start-Process -FilePath $py -WorkingDirectory $ai -WindowStyle Hidden -ArgumentList $loopArgs `
	-RedirectStandardOutput "$Runs\$Run\stdout-detached.txt" -RedirectStandardError "$Runs\$Run\stderr-detached.txt"
$awake = Get-CimInstance Win32_Process -Filter "Name='powershell.exe'" | Where-Object { $_.CommandLine -like '*keep-awake.ps1*' }
if (-not $awake) {
	Start-Process powershell -WindowStyle Hidden -ArgumentList "-ExecutionPolicy Bypass -File `"$ai\keep-awake.ps1`""
}
"training started: $Run; log: $Runs\$Run\log.txt"
