# Starts (or resumes) the 4-player training loop in its own hidden process, detached from
# the terminal or chat session that launches it, plus the keep-awake helper.
# (A loop started from a session's shell dies when that session ends: its child processes
# then fail to start with 0xC0000142.)
# History (2026-11-01):
#   runs/v3: from runs/v2 iteration 50 with PUCT c=0.5 (c=1.25 lost 0.345 ± 0.066 to it in a
#     1-vs-3 arena), no promotion gate, a window of 10 data sets, progress measured against
#     v2 it050 (c=1.25) and heuristic-mcts; from iteration 5 on, networks evaluated in batches
#     on the GPU (infer_server.py, about 2x the self-play games per hour on this machine).
#   runs/v4: v3 iteration 10 grown to 512x4 by widen.py (same outputs, more capacity: distilled
#     on the same data, 512x4 took 0.205 vs 0.150 for 256x3 against v3 it006), window seeded
#     with v3's 10 data sets.
# -Runs: the runs folder (default: next to this script), e.g. the main checkout's from a worktree.
# Usage: powershell -ExecutionPolicy Bypass -File ai\start-training.ps1 [-Runs D:\...\ai\runs]
param([string]$Runs = "$PSScriptRoot\runs")
$ai = $PSScriptRoot
# a worktree has no virtual environment of its own: use the one next to the runs folder
$py = if (Test-Path "$ai\.venv") { "$ai\.venv\Scripts\python.exe" } else { "$Runs\..\.venv\Scripts\python.exe" }
$init = "$Runs\v4\it000-init.json"
New-Item -ItemType Directory -Force "$Runs\v4" | Out-Null
if (-not (Test-Path $init)) {
	& $py "$ai\widen.py" "$Runs\v3\weights\it010.json" $init --hidden 512 --blocks 4
	if (-not $?) { throw "widen.py failed" }
}
$prior = 1..10 | ForEach-Object { "$Runs\v3\data\it{0:d3}" -f $_ } | ForEach-Object { "`"$_`"" }
$anchor = "`"az:w=$Runs\v2\weights\it050.json,sims=200`""
$loopArgs = @('loop.py', '--run', "`"$Runs\v4`"", '--iters', '300', '--init-weights', "`"$init`"", '--hidden', '512', '--blocks', '4',
	'--c', '0.5', '--window', '10', '--epochs', '1.5', '--max-regress', '0.01', '--eval-games', '300', '--gpu', '--threads', '15',
	'--anchors', $anchor, '--prior-data') + $prior
Start-Process -FilePath $py -WorkingDirectory $ai -WindowStyle Hidden -ArgumentList $loopArgs `
	-RedirectStandardOutput "$Runs\v4\stdout-detached.txt" -RedirectStandardError "$Runs\v4\stderr-detached.txt"
$awake = Get-CimInstance Win32_Process -Filter "Name='powershell.exe'" | Where-Object { $_.CommandLine -match 'keep-awake\.ps1' }
if (-not $awake) {
	Start-Process powershell -WindowStyle Hidden -ArgumentList "-ExecutionPolicy Bypass -File `"$ai\keep-awake.ps1`""
}
"training started; log: $Runs\v4\log.txt"
