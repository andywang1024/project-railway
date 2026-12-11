# Starts (or resumes) runs/v5 in its own hidden process (see start-training.ps1 for why it
# is detached), plus the keep-awake helper.
# runs/v5 (2026-11-02): v4 iteration 19 with the changes that passed the short comparison
# runs (ai/docs/训练改进计划.md, section 8): the extended observation (--obs-ext, endgame
# scoring features; 0.295 ± 0.037 against the control) and value-only fast-search samples
# (--fast-record 1 --value-only; held-out value loss down, play unchanged after 3 short
# iterations). Window seeded with v4's data it010-it019. Anchors: v2 it050 as before, and
# v4 it019 itself, so the curve shows the gain over v4 directly.
# heuristic-mcts 200 only every 20 iterations (from it15 on: saturated at 0.75, and it took half
# of each 26-minute eval); the anchors keep their seeds 9001/9002.
# -Extra: further loop.py options (e.g. the self-play search budget).
# Usage: powershell -ExecutionPolicy Bypass -File ai\start-v5.ps1 [-Runs D:\...\ai\runs] [-Extra "--full-sims","400"]
param([string]$Runs = "$PSScriptRoot\runs", [string[]]$Extra = @())
$ai = $PSScriptRoot
$py = if (Test-Path "$ai\.venv") { "$ai\.venv\Scripts\python.exe" } else { "$Runs\..\.venv\Scripts\python.exe" }
New-Item -ItemType Directory -Force "$Runs\v5" | Out-Null
$prior = 10..19 | ForEach-Object { "$Runs\v4\data\it{0:d3}" -f $_ } | ForEach-Object { "`"$_`"" }
$anchors = @("`"az:w=$Runs\v2\weights\it050.json,sims=200`"", "`"az:w=$Runs\v4\weights\it019.json,sims=200,c=0.5`"")
$loopArgs = @('loop.py', '--run', "`"$Runs\v5`"", '--iters', '300', '--init-weights', "`"$Runs\v4\weights\it019.json`"", '--hidden', '512', '--blocks', '4',
	'--c', '0.5', '--window', '10', '--epochs', '1.5', '--max-regress', '0.01', '--eval-games', '300', '--gpu', '--threads', '15',
	'--obs-ext', '--fast-record', '1', '--value-only', '--baseline-every', '20') + $Extra + @('--anchors') + $anchors + @('--prior-data') + $prior
Start-Process -FilePath $py -WorkingDirectory $ai -WindowStyle Hidden -ArgumentList $loopArgs `
	-RedirectStandardOutput "$Runs\v5\stdout-detached.txt" -RedirectStandardError "$Runs\v5\stderr-detached.txt"
$awake = Get-CimInstance Win32_Process -Filter "Name='powershell.exe'" | Where-Object { $_.CommandLine -match 'keep-awake\.ps1' }
if (-not $awake) {
	Start-Process powershell -WindowStyle Hidden -ArgumentList "-ExecutionPolicy Bypass -File `"$ai\keep-awake.ps1`""
}
"training started; log: $Runs\v5\log.txt"
