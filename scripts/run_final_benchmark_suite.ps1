param(
  [string]$Executable = "build\bench_xva_comparisons.exe",
  [string]$OutputRoot = "artifacts",
  [string]$RunId = "",
  [int]$Threads = 16,
  [int]$SmallPaths = 4096,
  [int]$IngPaths = 3000,
  [int]$WarmPaths = 1024,
  [int]$CsaPaths = 512,
  [int]$AblationPaths = 1024,
  [int]$WarmupRuns = 2,
  [int]$TimedRuns = 5,
  [int]$CsaWarmupRuns = 2,
  [int]$CsaTimedRuns = 5,
  [int]$AblationWarmupRuns = 2,
  [int]$AblationTimedRuns = 5,
  [switch]$SkipSavine,
  [switch]$NoTopLevelMirror
)

$ErrorActionPreference = "Stop"

if ([string]::IsNullOrWhiteSpace($RunId)) {
  $RunId = Get-Date -Format "yyyyMMdd_HHmmss"
}

$root = Join-Path $OutputRoot $RunId
$validation = Join-Path $root "validation"
$headline = Join-Path $root "headline"
$ablations = Join-Path $root "ablations"
$reports = Join-Path $root "reports"
$figures = Join-Path $root "figures"
$smoke = Join-Path $OutputRoot "smoke"
foreach ($dir in @($validation, $headline, $ablations, $reports, $figures, $smoke)) {
  New-Item -ItemType Directory -Force $dir | Out-Null
}

$methodSet = if ($SkipSavine) {
  "compiled_scalar,compiled"
} else {
  "compiled_scalar,compiled,savine_aad"
}
$productionMethodSet = "compiled_scalar,compiled"
$ingMethodSet = $productionMethodSet
$mediumMethodSet = $productionMethodSet
$smallMethodSet = "$methodSet,bump_and_revalue"

$metadata = [ordered]@{
  run_id = $RunId
  generated_at = (Get-Date).ToString("o")
  executable = $Executable
  hostname = $env:COMPUTERNAME
  processor = (Get-CimInstance Win32_Processor | Select-Object -First 1 -ExpandProperty Name)
  logical_processors = (Get-CimInstance Win32_ComputerSystem | Select-Object -First 1 -ExpandProperty NumberOfLogicalProcessors)
  os = (Get-CimInstance Win32_OperatingSystem | Select-Object -First 1 -ExpandProperty Caption)
  threads = $Threads
  small_paths = $SmallPaths
  ing_paths = $IngPaths
  medium_paths = $WarmPaths
  csa_paths = $CsaPaths
  ablation_paths = $AblationPaths
  headline_includes_normal_generation = $true
  production_method_scope = "compiled_scalar and compiled event-time AVX2 only; Savine mcParallelSimulAAD is kept to feasible validation/reference workloads and is intentionally not run on heavy production-shaped books"
  small_validation_scope = if ($SkipSavine) { "compiled_scalar, compiled event-time AVX2, bump_and_revalue" } else { "compiled_scalar, compiled event-time AVX2, Savine mcParallelSimulAAD companion-code reference, bump_and_revalue" }
  csa_method_scope = "compiled event-time AVX2 only; CSA rows exercise collateralized exposure transformations, not Savine companion-code reference runs"
}
$metadata | ConvertTo-Json -Depth 4 | Set-Content -Path (Join-Path $reports "run_metadata.json") -Encoding UTF8

function Invoke-XvaBench {
  param(
    [Parameter(Mandatory=$true)][string[]]$BenchArgs
  )
  & $Executable @BenchArgs
  if ($LASTEXITCODE -ne 0) {
    throw "benchmark failed: $($BenchArgs -join ' ')"
  }
}

Invoke-XvaBench @(
  "--book", "mixed_netting_small",
  "--paths", "$SmallPaths",
  "--risk-factors", "16",
  "--exposure-dates", "10",
  "--methods", $smallMethodSet,
  "--threads", "$Threads",
  "--validation-mode", "scalar_reference",
  "--include-normal-generation", "true",
  "--cashflow-compression", "conservative",
  "--scheduling", "static",
  "--exposure-workspace", "auto",
  "--output-csv", (Join-Path $validation "small_method_comparison.csv"),
  "--output-json", (Join-Path $validation "small_method_comparison.json")
)

Invoke-XvaBench @(
  "--preset", "ing_based",
  "--paths", "$IngPaths",
  "--methods", $ingMethodSet,
  "--threads", "$Threads",
  "--validation-mode", "none",
  "--include-normal-generation", "true",
  "--cashflow-compression", "conservative",
  "--scheduling", "static",
  "--exposure-workspace", "auto",
  "--output-csv", (Join-Path $headline "ing_based_large.csv"),
  "--output-json", (Join-Path $headline "ing_based_large.json")
)

Invoke-XvaBench @(
  "--book", "mixed_production_medium",
  "--paths", "$WarmPaths",
  "--risk-factors", "64",
  "--exposure-dates", "60",
  "--methods", $mediumMethodSet,
  "--threads", "$Threads",
  "--repetitions", "$TimedRuns",
  "--validation-mode", "none",
  "--include-normal-generation", "true",
  "--cashflow-compression", "conservative",
  "--scheduling", "static",
  "--exposure-workspace", "auto",
  "--output-csv", (Join-Path $headline "mixed_production_medium_same_basis.csv"),
  "--output-json", (Join-Path $headline "mixed_production_medium_same_basis.json")
)

Invoke-XvaBench @(
  "--book", "mixed_production_csa_50k",
  "--paths", "$CsaPaths",
  "--risk-factors", "64",
  "--exposure-dates", "60",
  "--methods", "compiled",
  "--threads", "$Threads",
  "--prepared", "true",
  "--warmup-runs", "$CsaWarmupRuns",
  "--timed-runs", "$CsaTimedRuns",
  "--validation-mode", "none",
  "--include-normal-generation", "true",
  "--cashflow-compression", "conservative",
  "--scheduling", "cost-weighted",
  "--exposure-workspace", "auto",
  "--output-csv", (Join-Path $headline "mixed_production_csa_50k.csv"),
  "--output-json", (Join-Path $headline "mixed_production_csa_50k.json")
)

$ablationSpecs = @(
  @{ Name = "compression_off"; Compression = "off"; Scheduling = "static"; IncludeNormals = "true"; Methods = "compiled" },
  @{ Name = "compression_conservative"; Compression = "conservative"; Scheduling = "static"; IncludeNormals = "true"; Methods = "compiled" },
  @{ Name = "scheduling_cost_weighted"; Compression = "conservative"; Scheduling = "cost-weighted"; IncludeNormals = "true"; Methods = "compiled" },
  @{ Name = "normal_generation_excluded"; Compression = "conservative"; Scheduling = "static"; IncludeNormals = "false"; Methods = "compiled" },
  @{ Name = "scalar_vs_avx2"; Compression = "conservative"; Scheduling = "static"; IncludeNormals = "true"; Methods = "compiled_scalar,compiled" }
)

foreach ($spec in $ablationSpecs) {
  Invoke-XvaBench @(
    "--book", "mixed_production_medium",
    "--paths", "$AblationPaths",
    "--risk-factors", "64",
    "--exposure-dates", "60",
    "--methods", $spec.Methods,
    "--threads", "$Threads",
    "--prepared", "true",
    "--warmup-runs", "$AblationWarmupRuns",
    "--timed-runs", "$AblationTimedRuns",
    "--validation-mode", "none",
    "--include-normal-generation", $spec.IncludeNormals,
    "--cashflow-compression", $spec.Compression,
    "--scheduling", $spec.Scheduling,
    "--exposure-workspace", "auto",
    "--output-csv", (Join-Path $ablations "$($spec.Name).csv"),
    "--output-json", (Join-Path $ablations "$($spec.Name).json")
  )
}

python scripts\generate_benchmark_readme_section.py `
  --input (Join-Path $headline "*.csv") `
  --input (Join-Path $validation "*.csv") `
  --input (Join-Path $ablations "*.csv") `
  --output (Join-Path $reports "benchmark_summary.md") `
  --figures-dir $figures `
  --metadata (Join-Path $reports "run_metadata.json")

if (-not $NoTopLevelMirror) {
  foreach ($group in @("validation", "headline", "ablations", "reports", "figures")) {
    $source = Join-Path $root $group
    $destination = Join-Path $OutputRoot $group
    New-Item -ItemType Directory -Force $destination | Out-Null
    Copy-Item -Path (Join-Path $source "*") -Destination $destination -Recurse -Force
  }

  python scripts\generate_benchmark_readme_section.py `
    --input (Join-Path $OutputRoot "headline\*.csv") `
    --input (Join-Path $OutputRoot "validation\*.csv") `
    --input (Join-Path $OutputRoot "ablations\*.csv") `
    --output (Join-Path $OutputRoot "reports\benchmark_summary.md") `
    --figures-dir (Join-Path $OutputRoot "figures") `
    --metadata (Join-Path $OutputRoot "reports\run_metadata.json")
}

Write-Host "Final benchmark artifacts written to $root"
