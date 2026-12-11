# Short comparison run: a few iterations of the v4 loop from v4 it019, with the v4 window
# (data it010-it019) and settings, plus the options of the change under test (-Extra).
# All arms use the same self-play seeds, so they differ only by the change.
# Afterwards, compare.ps1 plays the arms' last networks against each other.
# -Init/-Prior start from another network and window (default v4 it019 with v4 data it010-it019).
# Usage: powershell -ExecutionPolicy Bypass -File ai\shortrun.ps1 -Name ctrl [-Iters 4] [-Extra "--x","1"] [-Init w.json -Prior d1,d2]
param([Parameter(Mandatory)][string]$Name, [int]$Iters = 4, [string[]]$Extra = @(),
	[string]$Runs = (Join-Path $PSScriptRoot 'runs'), [string]$Init = "", [string[]]$Prior = @())
$ai = $PSScriptRoot
$py = "$Runs\..\.venv\Scripts\python.exe"
if (-not $Init) { $Init = "$Runs\v4\weights\it019.json" }
$run = "$Runs\short\$Name"
New-Item -ItemType Directory -Force $run | Out-Null
$prior = if ($Prior) { $Prior } else { 10..19 | ForEach-Object { "$Runs\v4\data\it{0:d3}" -f $_ } }
Set-Location $ai
& $py loop.py --run $run --iters $Iters --init-weights $Init --hidden 512 --blocks 4 --c 0.5 --window 10 --epochs 1.5 `
	--max-regress 0.01 --eval-every 0 --gpu --threads 15 @Extra --prior-data @prior *>&1 | Out-File -Encoding utf8 "$run\stdout.txt"
"exit $LASTEXITCODE" | Out-File -Encoding utf8 "$run\finished.txt"
