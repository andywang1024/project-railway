# Search-budget curve: the frozen v4 net at several search budgets (1 seat) against
# 3 seats of the same net at 200 sims, same 300 deals each (seed 777).
param([string]$Net = "it019", [int]$Port = 47815, [string[]]$Budgets = @("800", "50", "policy", "200"))
$wt = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$Runs = "$wt\ai\runs"
$w = "$Runs\v4\budget\$Net.json"
New-Item -ItemType Directory -Force "$Runs\v4\budget" | Out-Null
Copy-Item "$Runs\v4\weights\$Net.json" $w -Force
$srv = Start-Process -FilePath "$Runs\..\.venv\Scripts\python.exe" -ArgumentList "`"$wt\ai\infer_server.py`"", '--port', $Port -PassThru -WindowStyle Hidden
Start-Sleep -Seconds 15
Set-Location "$wt\engine"
foreach ($bud in $Budgets) {
	$cand = if ($bud -eq "policy") { "az-policy:w=$w" } else { "az:w=$w,sims=$bud,c=0.5" }
	$t0 = Get-Date
	Write-Output "=== $bud start $($t0.ToString('HH:mm:ss'))"
	node tools/arena.ts --candidate $cand --opponents "az:w=$w,sims=200,c=0.5" --games 300 --threads 15 --parallel 20 --seed 777 --tag "budget-$Net-$bud" --gpu $Port | Select-String '"share"|ci95|candidateVp|opponentVp|msPerDecision'
	Write-Output "=== $bud done in $([int]((Get-Date) - $t0).TotalMinutes) min"
}
Stop-Process -Id $srv.Id -Force
