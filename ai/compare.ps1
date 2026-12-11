# Head-to-head arena on the GPU: 1 seat of -Cand against 3 seats of -Opp (weights files),
# both at 200 sims, c=0.5; share > 0.25 means -Cand is stronger. Same deals for every
# comparison with the same -Seed. Summary in engine/out/arena/<Tag>/summary.json.
# Usage: powershell -ExecutionPolicy Bypass -File ai\compare.ps1 -Cand a.json -Opp b.json -Tag name [-Games 600]
param([Parameter(Mandatory)][string]$Cand, [Parameter(Mandatory)][string]$Opp, [Parameter(Mandatory)][string]$Tag,
	[int]$Games = 600, [int]$Seed = 4242, [int]$Port = 47816, [string]$CandExtra = "", [string]$OppExtra = "",
	[string]$Runs = (Join-Path $PSScriptRoot 'runs'))
$ai = $PSScriptRoot
$py = "$Runs\..\.venv\Scripts\python.exe"
$srv = Start-Process -FilePath $py -ArgumentList "`"$ai\infer_server.py`"", '--port', $Port -PassThru -WindowStyle Hidden
Start-Sleep -Seconds 15
try {
	Set-Location "$ai\..\engine"
	node tools/arena.ts --candidate "az:w=$Cand,sims=200,c=0.5$CandExtra" --opponents "az:w=$Opp,sims=200,c=0.5$OppExtra" `
		--games $Games --threads 15 --chunk 10 --parallel 40 --seed $Seed --tag $Tag --gpu $Port
} finally {
	Stop-Process -Id $srv.Id -Force
}
