# Rates-AAD

Rates-AAD is a C++ research benchmark for structure-aware AAD in rates xVA.
It asks a narrow technical question: for synthetic production-shaped exposure
workloads, what changes when the product, event, netting, and AAD topology are
prepared before the Monte Carlo path loop, then replayed through scalar and
AVX2 kernels?

Project repository: [github.com/quaere-verum/Rates-AAD](https://github.com/quaere-verum/Rates-AAD)

This is not a production pricing system, regulatory xVA engine, legal-agreement
platform, distributed risk stack, or complete Bermudan pricing framework. The
claim is about computational shape: pre-flattened rates books, fixed-topology
AAD replay, reusable workspaces, SIMD execution, and reproducible local
benchmark evidence.

## Technical Highlights

- Mixed rates books are flattened into an event-time execution plan before the
  path loop: cashflow arrays, exposure dates, netting maps, risk-factor layout,
  and AAD input layout.
- The AAD graph shape is fixed once for the compiled book/workload. Node order,
  parent slots, reverse-sweep order, and active inputs are reused across Monte
  Carlo paths; only path-dependent primal values, local derivative weights,
  exposure accumulators, and adjoints are updated per path.
- The hot path has both scalar and AVX2 batch-4 implementations over the same
  workload definitions.
- The benchmark includes netting-set aggregation, CSA exposure transformations,
  CVA/DVA/BVA, EPE/ENE profiles, and quote-level gradients for active rates,
  swaption-vol, and credit-spread inputs.
- "Compiled" means a pre-flattened execution plan. It does not mean JIT code
  generation.

## Workload Anatomy

The main report uses synthetic books designed to exercise production-relevant
dimensions without claiming to reproduce a bank portfolio.

| Workload | Product mix | Dates / RF | Paths | Role |
| --- | --- | ---: | ---: | --- |
| Large synthetic 50k | 45k swaps, 4k European swaptions, 1k Bermudan diagnostics; 10,001 netting sets | 100 / 64 | 3,000 | Large synthetic xVA shape inspired by publicly discussed workload dimensions |
| Mixed 10k | 7k swaps, 2k European swaptions, 1k Bermudan diagnostics; 1,000 netting sets | 60 / 64 | 1,024 | Main mixed rates comparison |
| CSA 50k | 35k swaps, 10k European swaptions, 5k Bermudan diagnostics; one netting set per trade | 60 / 64 | 512 | Collateralized exposure transformation support run |
| Small validation | 4 swaps, 2 European swaptions, 1 Bermudan diagnostic; 2 netting sets | 10 / 16 | 4,096 | Scalar/SIMD/Savine/bump validation book |

Additional reduced-path stress books cover sparse netting, dense netting,
skewed netting tails, European optionality-heavy books, and Bermudan diagnostic
coverage.

## Performance Evidence

Run id: `final_same_basis_headline`

Local machine: 11th Gen Intel Core i7-11800H, 16 logical processors, Microsoft
Windows 11 Home, 16 benchmark threads. Timings include Sobol normal generation.
Throughput is measured as path-trade-date evaluations per second.

The main scalar/AVX2 ratios are computed from matched timing bases within each
workload. The Large 50k rows are cold one-shot runs; the Mixed 10k rows are
five-run cold medians.

| Workload | Method | Timing basis | Runtime | Throughput | Scalar/AVX2 | Interpretation |
| --- | --- | --- | ---: | ---: | ---: | --- |
| Large synthetic 50k | AVX2 batch-4 | cold one-shot | 10,738 ms | 1.40e9/s | 1.00x | optimized structure-aware path |
| Large synthetic 50k | scalar | cold one-shot | 24,478 ms | 0.61e9/s | 2.28x | same-basis scalar/AVX2 |
| Mixed 10k | AVX2 batch-4 | five-run cold median | 276.6 ms | 2.22e9/s | 1.00x | optimized structure-aware path |
| Mixed 10k | scalar | five-run cold median | 616.0 ms | 1.00e9/s | 2.23x | same-basis scalar/AVX2 |

The CSA support run is AVX2-only: `mixed_production_csa_50k` runs 512 paths,
50k trades, 50k netting sets, 60 exposure dates, and 64 active risk factors in
7.21e3 ms as a five-run warm median, for 2.13e8 path-trade-date evaluations
per second. It exercises collateralized exposure transformation, not
production FVA/MVA/KVA methodology.

## Where The Speed Comes From

The benchmark sensitivity rows are meant to explain performance shape, not to
provide a full operation-level decomposition.

| Sensitivity | Baseline | Variant | Effect | Interpretation |
| --- | ---: | ---: | ---: | --- |
| Cashflow compression | 289.1 ms | 440.1 ms | 1.52x | uncompressed cashflows are materially slower on the mixed book |
| Normal generation | 289.1 ms | 298.5 ms | +3.2% | observed sensitivity; not an operation-level attribution |
| Scheduling policy | 289.1 ms | 1,699 ms | 5.88x | cost-weighting is not free on this balanced mixed workload |
| Scalar vs AVX2 | 285.9 ms | 651.6 ms | 2.28x | same artifact pair; basis labels remain visible in the main timing table |

The common theme is that the implementation tries to make the path loop boring:
contiguous event-time arrays, reusable thread-local workspaces, fixed graph
shape, and a reverse sweep whose layout is known before simulation starts.

## Product And Numerical Sanity

The benchmark reports CVA/DVA/BVA, EPE/ENE profiles, par-swap quote risk,
swaption-vol risk, and credit-spread sensitivities where those blocks are
active. In the simplified single-curve setup, inactive OIS and projection curve
fields are labelled as inactive rather than silently presented as production
multi-curve risk.

| Check | Result | Tolerance | Notes |
| --- | ---: | ---: | --- |
| compiled value agreement | 0 | 1e-10 | same seed/book scalar-reference check |
| compiled gradient agreement | 0 | 1e-9 | max absolute input-gradient difference |
| credit pillar bump check | 0 | 0.05 | common-random finite-difference pillar check |
| compression value equivalence | < 1e-10 | 1e-10 | compressed vs raw cashflow representation |
| compression gradient equivalence | < 1e-9 | 1e-9 | compressed vs raw cashflow representation |

## Validation And General AAD Reference

The validation ladder compares the structure-aware scalar and AVX2 paths,
finite-difference diagnostics, and feasible Savine book companion-code rows.
Savine's `mcParallelSimulAAD` framework is treated as a high-performance
general-purpose financial AAD reference, not as a heavy production-shaped
timing baseline for this specialized rates xVA workload.

Small validation workload: 4 swaps, 2 European swaptions, 1 Bermudan diagnostic,
2 netting sets, 10 exposure dates, 16 active risk factors, and 4,096 paths.

| Method | Runtime | Multiple vs AVX2 | Max value diff | Max gradient diff | Role |
| --- | ---: | ---: | ---: | ---: | --- |
| Structure-aware AVX2 batch-4 | 0.659 ms | 1.00x | 6.1e-18 | 1.4e-17 | SIMD path |
| Structure-aware scalar | 1.09 ms | 1.66x | reference | reference | scalar consistency path |
| Savine book `mcParallelSimulAAD` | 10.7 ms | 16.2x | 1.47e-13 | 6.13e-13 | general AAD framework reference |
| Central bump-and-revalue | 54.0 ms | 82.0x | 6.9e-18 | 1.29e-1 | finite-difference diagnostic |

Medium reference workload: 100 trades, 5 netting sets, 20 exposure dates, 16
active inputs, and 65,536 paths.

| Method | Runtime | Multiple vs AVX2 | Max value diff | Max gradient diff | Role |
| --- | ---: | ---: | ---: | ---: | --- |
| Structure-aware AVX2 batch-4 | 52.6 ms | 1.00x | 2.84e-13 | 7.05e-12 | optimized SIMD path |
| Structure-aware scalar | 168 ms | 3.19x | reference | reference | scalar consistency path |
| Savine book `mcParallelSimulAAD` | 1,669 ms | 31.8x | 1.65e-7 | 4.67e-6 | general AAD framework reference |

The Savine rows use a Sobol-backed adapter aligned with the structure-aware
Sobol stream, so the comparison is not driven by independent random-number
noise. Rerunning those rows requires external companion-code headers and a
separate license review before redistribution.

## Netting Tails Matter

Reduced-path stress tests showed that total trade count and average trades per
netting set are not enough to predict xVA runtime. A skewed 50k-trade book with
10,000 netting sets can be harder than a dense book with only 10 netting sets
when half the trades sit in one dominant bucket.

| Workload | Netting sets | Average trades/set | P95 trades/set | Max trades/set |
| --- | ---: | ---: | ---: | ---: |
| `sparse_netting_50k` | 10,000 | 5 | 5 | 5 |
| `dense_netting_50k` | 10 | 5,000 | 5,000 | 5,000 |
| `skewed_netting_50k` | 10,000 | 5 | 3 | 25,000 |

That tail bucket changes the aggregation and reverse-scatter shape. The useful
lesson is architectural rather than promotional: netting topology matters, and
average trades per netting set can hide the part of the book that dominates
runtime.

## Threats To Validity And Scope

- Results are local CPU measurements, not cluster or production infrastructure
  evidence.
- Portfolios are synthetic production-shaped books, not real bank portfolios.
- The market setup uses simplified benchmark calibration/proxy mappings, not a
  production model-validation stack.
- CSA is represented as exposure transformation support, not full FVA/MVA/KVA
  methodology.
- Bermudan rows are callable-exposure diagnostics, not a full production
  Bermudan pricing claim.
- Savine book-reference reruns require external companion code and license
  review; those rows are feasible validation references, not heavy
  production-shaped timings.

## Reproduce Locally

Generated reports, figures, PDFs, benchmark outputs, third-party companion code,
and local build products are intentionally ignored by git. To reproduce the
outputs, build and run the code locally.

Build and test:

```powershell
cmake --preset vcpkg
cmake --build --preset vcpkg-release --target rates_aad_tests bench_xva_comparisons
ctest --preset vcpkg-release
```

Run the final benchmark suite without heavy production Savine rows:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\run_final_benchmark_suite.ps1 -RunId final_same_basis_headline
```

Run the reduced stress-test suite:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\run_final_credibility_suite.ps1
```

If the Savine companion-code headers are not available under
`third_party/savine_aad/`, rerun with the available non-Savine paths and keep
the Savine rows out of published local artifacts. The companion code should not
be redistributed without a license review.

After local benchmarks exist, regenerate the report assets:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\publish_benchmark_artifacts.ps1 -Clean
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\reproduce_linkedin_report.ps1
```

The regenerated outputs are local artifacts. The repository keeps source code
and reproduction scripts as the durable record; benchmark products should be
created by running the code.
