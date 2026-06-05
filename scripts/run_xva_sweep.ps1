$ErrorActionPreference = "Stop"

$Exe = ".\build\bench_xva_comparisons.exe"
$OutDir = ".\build\xva_sweep"
$CombinedOut = "$OutDir\xva_sweep_combined.csv"

$Seeds = @(1, 2, 3)
$PathCounts = @(
    1000000
)
$Methods = "fresh_tape,savine_aad,savine_aad_optimized,compiled"

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

if (Test-Path $CombinedOut) {
    Remove-Item $CombinedOut
}

$first = $true

foreach ($Seed in $Seeds) {
    foreach ($Paths in $PathCounts) {
        $OutFile = Join-Path $OutDir ("xva_seed_{0}_paths_{1}.csv" -f $Seed, $Paths)

        Write-Host "Running seed=$Seed paths=$Paths"

        & $Exe `
            --preset full `
            --repetitions 1 `
            --methods $Methods `
            --paths $Paths `
            --seed $Seed `
            --output $OutFile

        if ($LASTEXITCODE -ne 0) {
            throw "Benchmark failed for seed=$Seed paths=$Paths"
        }

        $lines = Get-Content $OutFile
        if ($first) {
            $lines | Add-Content $CombinedOut
            $first = $false
        } else {
            $lines | Select-Object -Skip 1 | Add-Content $CombinedOut
        }
    }
}

Write-Host "Done. Combined output: $CombinedOut"