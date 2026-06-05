param(
    [string]$Exe = ".\build\bench_xva_comparisons.exe",
    [string]$OutDir = ".\artifacts\baselines",
    [int]$Threads = 16
)

$ErrorActionPreference = "Stop"

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

& $Exe `
    --preset ing_based `
    --methods compiled `
    --paths 3000 `
    --threads $Threads `
    --output-csv (Join-Path $OutDir "baseline_ing_based.csv") `
    --output-json (Join-Path $OutDir "baseline_ing_based.json")

if ($LASTEXITCODE -ne 0) {
    throw "ing_based baseline benchmark failed"
}
