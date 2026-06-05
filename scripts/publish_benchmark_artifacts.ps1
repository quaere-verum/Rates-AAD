param(
  [string]$SourceRoot = "artifacts",
  [string]$DestinationRoot = "docs\benchmark_artifacts",
  [string]$Python = "python",
  [switch]$Clean,
  [switch]$AllowLegacyFallback
)

$ErrorActionPreference = "Stop"

function Resolve-RepoPath {
  param([Parameter(Mandatory=$true)][string]$Path)
  return [System.IO.Path]::GetFullPath((Join-Path (Get-Location) $Path))
}

function Assert-UnderRepo {
  param([Parameter(Mandatory=$true)][string]$Path)
  $repo = [System.IO.Path]::GetFullPath((Get-Location).Path)
  $full = [System.IO.Path]::GetFullPath($Path)
  if (-not $full.StartsWith($repo, [System.StringComparison]::OrdinalIgnoreCase)) {
    throw "Refusing to write outside repository: $full"
  }
}

function Copy-RequiredFile {
  param(
    [Parameter(Mandatory=$true)][string]$Source,
    [Parameter(Mandatory=$true)][string]$Destination
  )
  if (-not (Test-Path $Source)) {
    throw "Required artifact not found: $Source"
  }
  New-Item -ItemType Directory -Force (Split-Path $Destination -Parent) | Out-Null
  Copy-Item -Path $Source -Destination $Destination -Force
}

function Copy-DirectoryFiles {
  param(
    [Parameter(Mandatory=$true)][string]$SourceDir,
    [Parameter(Mandatory=$true)][string]$DestinationDir
  )
  if (-not (Test-Path $SourceDir)) {
    throw "Required artifact directory not found: $SourceDir"
  }
  New-Item -ItemType Directory -Force $DestinationDir | Out-Null
  Copy-Item -Path (Join-Path $SourceDir "*") -Destination $DestinationDir -Recurse -Force
}

$destinationFull = Resolve-RepoPath $DestinationRoot
Assert-UnderRepo $destinationFull

if ($Clean -and (Test-Path $DestinationRoot)) {
  $resolved = Resolve-RepoPath $DestinationRoot
  Assert-UnderRepo $resolved
  Remove-Item -LiteralPath $resolved -Recurse -Force
}

foreach ($dir in @("headline", "validation", "ablations", "credibility", "reports", "figures")) {
  New-Item -ItemType Directory -Force (Join-Path $DestinationRoot $dir) | Out-Null
}

$headlineSource = Join-Path $SourceRoot "headline"
$validationSource = Join-Path $SourceRoot "validation"
$ablationsSource = Join-Path $SourceRoot "ablations"
$reportsSource = Join-Path $SourceRoot "reports"
$figuresSource = Join-Path $SourceRoot "figures"

Copy-DirectoryFiles $headlineSource (Join-Path $DestinationRoot "headline")
Copy-DirectoryFiles $validationSource (Join-Path $DestinationRoot "validation")
Copy-DirectoryFiles $ablationsSource (Join-Path $DestinationRoot "ablations")
Copy-RequiredFile (Join-Path $reportsSource "run_metadata.json") (Join-Path $DestinationRoot "reports\run_metadata.json")
Copy-DirectoryFiles $figuresSource (Join-Path $DestinationRoot "figures")

$credibilitySource = Join-Path $SourceRoot "performance"
if (-not (Test-Path $credibilitySource)) {
  $fallback = Join-Path $SourceRoot "smoke\previous_20260524_132210\performance"
  if ($AllowLegacyFallback -and (Test-Path $fallback)) {
    $credibilitySource = $fallback
  } else {
    throw "Required artifact directory not found: $credibilitySource. Pass -AllowLegacyFallback to use the legacy previous_20260524 fallback explicitly."
  }
}

$credibilityStems = @(
  "sparse_netting_50k_compiled_avx2_compressed",
  "dense_netting_50k_compiled_avx2_compressed",
  "skewed_netting_50k_compiled_avx2_compressed_cost_weighted",
  "swaption_heavy_10k_compiled_avx2_compressed",
  "bermudan_heavy_2k_compiled_avx2_compressed"
)

foreach ($stem in $credibilityStems) {
  foreach ($extension in @(".csv", ".json")) {
    Copy-RequiredFile `
      (Join-Path $credibilitySource "$stem$extension") `
      (Join-Path $DestinationRoot "credibility\$stem$extension")
  }
}

& $Python scripts\generate_benchmark_readme_section.py `
  --input (Join-Path $DestinationRoot "headline\*.csv") `
  --input (Join-Path $DestinationRoot "validation\*.csv") `
  --input (Join-Path $DestinationRoot "ablations\*.csv") `
  --input (Join-Path $DestinationRoot "credibility\*.csv") `
  --output (Join-Path $DestinationRoot "reports\benchmark_summary.md") `
  --figures-dir (Join-Path $DestinationRoot "figures") `
  --metadata (Join-Path $DestinationRoot "reports\run_metadata.json")
if ($LASTEXITCODE -ne 0) {
  throw "benchmark summary generation failed"
}

& $Python scripts\generate_xva_market_risk_report.py `
  --input (Join-Path $DestinationRoot "headline\*.csv") `
  --input (Join-Path $DestinationRoot "validation\*.csv") `
  --input (Join-Path $DestinationRoot "credibility\*.csv") `
  --output (Join-Path $DestinationRoot "reports\xva_market_risk_report.md")
if ($LASTEXITCODE -ne 0) {
  throw "market-risk report generation failed"
}

Write-Host "Published curated benchmark artifacts to $DestinationRoot"
