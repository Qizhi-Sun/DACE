$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root '.venv-dace\Scripts\python.exe'
$folder = Join-Path $root 'outputs_dual_ablation'
New-Item -ItemType Directory -Force -Path $folder | Out-Null
$info = Join-Path $folder 'launcher.json'
if (Test-Path -LiteralPath $info) {
    $last = Get-Content -LiteralPath $info -Raw | ConvertFrom-Json
    $proc = Get-Process -Id $last.pid -ErrorAction SilentlyContinue
    if ($proc -and $proc.StartTime.ToFileTimeUtc().ToString() -eq $last.started) {
        throw "Experiment already running, PID $($last.pid)"
    }
}
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$log = Join-Path $folder "train-$stamp.log"
$err = Join-Path $folder "train-$stamp.err"
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:PYTHONUTF8 = '1'
$job = Start-Process -FilePath $python -ArgumentList '-u','-m','scripts.train_dual_ablation' `
    -WorkingDirectory $root -WindowStyle Hidden -RedirectStandardOutput $log `
    -RedirectStandardError $err -PassThru
$state = [ordered]@{pid=$job.Id; started=$job.StartTime.ToFileTimeUtc().ToString(); log=$log; err=$err}
$state | ConvertTo-Json | Set-Content -LiteralPath $info -Encoding UTF8
$state
