param(
  [string]$Python = "python",
  [string]$PdfLatex = "pdflatex"
)

$ErrorActionPreference = "Stop"

function Require-File {
  param([Parameter(Mandatory=$true)][string]$Path)
  if (-not (Test-Path $Path)) {
    throw "Required file not found: $Path"
  }
}

function Require-Directory {
  param([Parameter(Mandatory=$true)][string]$Path)
  if (-not (Test-Path $Path)) {
    throw "Required directory not found: $Path"
  }
}

$root = (Get-Location).Path
$artifactRoot = "docs\benchmark_artifacts"

Require-Directory $artifactRoot
foreach ($file in @(
  "$artifactRoot\headline\ing_based_large.csv",
  "$artifactRoot\headline\mixed_production_medium_same_basis.csv",
  "$artifactRoot\headline\mixed_production_csa_50k.csv",
  "$artifactRoot\validation\small_method_comparison.csv",
  "$artifactRoot\validation\medium_savine_reference.csv",
  "$artifactRoot\credibility\sparse_netting_50k_compiled_avx2_compressed.csv",
  "$artifactRoot\credibility\dense_netting_50k_compiled_avx2_compressed.csv",
  "$artifactRoot\credibility\skewed_netting_50k_compiled_avx2_compressed_cost_weighted.csv",
  "$artifactRoot\credibility\swaption_heavy_10k_compiled_avx2_compressed.csv",
  "$artifactRoot\credibility\bermudan_heavy_2k_compiled_avx2_compressed.csv",
  "$artifactRoot\reports\run_metadata.json",
  "docs\linkedin_aad_xva_report.tex"
)) {
  Require-File $file
}

& $Python scripts\generate_benchmark_readme_section.py `
  --input "$artifactRoot\headline\*.csv" `
  --input "$artifactRoot\validation\*.csv" `
  --input "$artifactRoot\ablations\*.csv" `
  --input "$artifactRoot\credibility\*.csv" `
  --output "$artifactRoot\reports\benchmark_summary.md" `
  --figures-dir "$artifactRoot\figures" `
  --metadata "$artifactRoot\reports\run_metadata.json"
if ($LASTEXITCODE -ne 0) {
  throw "benchmark summary generation failed"
}

& $Python scripts\generate_xva_market_risk_report.py `
  --input "$artifactRoot\headline\*.csv" `
  --input "$artifactRoot\validation\*.csv" `
  --input "$artifactRoot\credibility\*.csv" `
  --output "$artifactRoot\reports\xva_market_risk_report.md"
if ($LASTEXITCODE -ne 0) {
  throw "market-risk report generation failed"
}

& $Python scripts\generate_linkedin_report_tables.py
if ($LASTEXITCODE -ne 0) {
  throw "LinkedIn report table generation failed"
}

& $Python scripts\generate_linkedin_report_figures.py
if ($LASTEXITCODE -ne 0) {
  throw "LinkedIn figure generation failed"
}

Push-Location docs
try {
  for ($pass = 1; $pass -le 2; $pass++) {
    & $PdfLatex -interaction=nonstopmode -halt-on-error linkedin_aad_xva_report.tex
    if ($LASTEXITCODE -ne 0) {
      throw "PDF generation failed on pass $pass"
    }
  }
} finally {
  Pop-Location
}

Require-File "docs\linkedin_aad_xva_report.pdf"
Write-Host "Regenerated LinkedIn report from checked-in benchmark artifacts."
