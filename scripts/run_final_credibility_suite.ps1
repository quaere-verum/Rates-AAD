param(
  [string]$Executable = "build\bench_xva_comparisons.exe",
  [int]$Paths = 16,
  [int]$Threads = 2,
  [int]$RiskFactors = 8,
  [int]$ExposureDates = 5,
  [int]$WarmupRuns = 1,
  [int]$TimedRuns = 3
)

$ErrorActionPreference = "Stop"

New-Item -ItemType Directory -Force artifacts\baselines | Out-Null
New-Item -ItemType Directory -Force artifacts\performance | Out-Null
New-Item -ItemType Directory -Force artifacts\validation | Out-Null
New-Item -ItemType Directory -Force artifacts\reports | Out-Null

$books = @(
  "mixed_production_50k",
  "mixed_production_csa_50k",
  "sparse_netting_50k",
  "dense_netting_50k",
  "skewed_netting_50k",
  "swaption_heavy_10k",
  "bermudan_heavy_2k"
)

$variants = @(
  @{ Name = "compiled_avx2"; Compression = "off"; Scheduling = "static" },
  @{ Name = "compiled_avx2_compressed"; Compression = "conservative"; Scheduling = "static" },
  @{ Name = "compiled_avx2_compressed_cost_weighted"; Compression = "conservative"; Scheduling = "cost-weighted" }
)

foreach ($book in $books) {
  foreach ($variant in $variants) {
    $stem = "${book}_$($variant.Name)"
    & $Executable `
      --book $book `
      --methods compiled `
      --paths $Paths `
      --threads $Threads `
      --risk-factors $RiskFactors `
      --exposure-dates $ExposureDates `
      --repetitions 1 `
      --prepared true `
      --warmup-runs $WarmupRuns `
      --timed-runs $TimedRuns `
      --validation-mode none `
      --cashflow-compression $variant.Compression `
      --scheduling $variant.Scheduling `
      --exposure-workspace auto `
      --output-csv "artifacts\performance\$stem.csv" `
      --output-json "artifacts\performance\$stem.json"
    if ($LASTEXITCODE -ne 0) {
      throw "benchmark failed for $stem"
    }
  }
}

foreach ($workspace in @("dense", "sparse-active")) {
  & $Executable `
    --book sparse_netting_50k `
    --methods compiled `
    --paths $Paths `
    --threads $Threads `
    --risk-factors $RiskFactors `
    --exposure-dates $ExposureDates `
    --repetitions 1 `
    --prepared true `
    --warmup-runs $WarmupRuns `
    --timed-runs $TimedRuns `
    --validation-mode none `
    --cashflow-compression conservative `
    --scheduling static `
    --exposure-workspace $workspace `
    --output-csv "artifacts\performance\sparse_netting_50k_workspace_$workspace.csv" `
    --output-json "artifacts\performance\sparse_netting_50k_workspace_$workspace.json"
  if ($LASTEXITCODE -ne 0) {
    throw "workspace benchmark failed for sparse_netting_50k $workspace"
  }
}

foreach ($scheduling in @("static", "cost-weighted")) {
  & $Executable `
    --book skewed_netting_50k `
    --methods compiled_avx2_batch4_partitioned `
    --paths $Paths `
    --threads $Threads `
    --risk-factors $RiskFactors `
    --exposure-dates $ExposureDates `
    --repetitions 1 `
    --prepared true `
    --warmup-runs $WarmupRuns `
    --timed-runs $TimedRuns `
    --validation-mode none `
    --cashflow-compression conservative `
    --scheduling $scheduling `
    --exposure-workspace sparse-active `
    --output-csv "artifacts\performance\skewed_netting_50k_partitioned_$scheduling.csv" `
    --output-json "artifacts\performance\skewed_netting_50k_partitioned_$scheduling.json"
  if ($LASTEXITCODE -ne 0) {
    throw "partitioned scheduling benchmark failed for skewed_netting_50k $scheduling"
  }
}

Copy-Item artifacts\performance\mixed_production_50k_compiled_avx2.csv artifacts\baselines\mixed_production_50k_compiled_avx2.csv -Force
Copy-Item artifacts\performance\mixed_production_50k_compiled_avx2.json artifacts\baselines\mixed_production_50k_compiled_avx2.json -Force

$validationBooks = @(
  "mixed_netting_small",
  "mixed_production_small",
  "sparse_netting_1k",
  "dense_netting_1k",
  "bermudan_heavy_100"
)

foreach ($book in $validationBooks) {
  & $Executable `
    --book $book `
    --methods compiled `
    --paths 16 `
    --threads 1 `
    --risk-factors 8 `
    --exposure-dates 5 `
    --repetitions 1 `
    --validation-mode scalar_reference `
    --cashflow-compression conservative `
    --exposure-workspace auto `
    --output-csv "artifacts\validation\${book}_scalar_reference.csv" `
    --output-json "artifacts\validation\${book}_scalar_reference.json"
  if ($LASTEXITCODE -ne 0) {
    throw "scalar validation failed for $book"
  }
}

foreach ($book in @("mixed_netting_small", "mixed_production_small")) {
  & $Executable `
    --book $book `
    --methods compiled `
    --paths 16 `
    --threads 1 `
    --risk-factors 8 `
    --exposure-dates 5 `
    --repetitions 1 `
    --validation-mode common_random_bump `
    --cashflow-compression conservative `
    --exposure-workspace auto `
    --output-csv "artifacts\validation\${book}_common_random_bump.csv" `
    --output-json "artifacts\validation\${book}_common_random_bump.json"
  if ($LASTEXITCODE -ne 0) {
    throw "bump validation failed for $book"
  }
}

& $Executable `
  --book mixed_netting_small `
  --methods compiled `
  --paths 16 `
  --threads 1 `
  --risk-factors 8 `
  --exposure-dates 5 `
  --repetitions 1 `
  --validation-mode common_random_bump `
  --credit-curve piecewise `
  --cashflow-compression conservative `
  --exposure-workspace auto `
  --output-csv "artifacts\validation\mixed_netting_small_piecewise_credit_bump.csv" `
  --output-json "artifacts\validation\mixed_netting_small_piecewise_credit_bump.json"
if ($LASTEXITCODE -ne 0) {
  throw "piecewise credit bump validation failed"
}

python scripts\generate_xva_market_risk_report.py `
  --input "artifacts\performance\*.csv" `
  --input "artifacts\validation\*.csv" `
  --output artifacts\reports\xva_market_risk_report.md
