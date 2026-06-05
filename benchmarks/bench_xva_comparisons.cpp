#include "benchmarks/support/xva_comparisons_driver.hpp"

#include "benchmarks/support/xva_book_factory.inl"
#include "benchmarks/support/xva_method_config.inl"
#include "benchmarks/support/xva_exposure_workspaces.inl"
#include "benchmarks/support/xva_exposure_reductions.inl"
#include "benchmarks/support/xva_exposure_bermudan.inl"
#include "benchmarks/support/xva_exposure_scalar.inl"
#include "benchmarks/support/xva_exposure_batch4.inl"
#include "benchmarks/support/xva_exposure_batch8.inl"
#include "benchmarks/support/xva_mixed_mc_methods.inl"
#include "benchmarks/support/xva_bump_revalue.inl"
#include "benchmarks/support/xva_exposure_engine.inl"
#include "benchmarks/support/xva_savine_adapter.inl"
#include "benchmarks/support/xva_market_risk_output.inl"
#include "benchmarks/support/xva_benchmark_artifacts.inl"
#include "benchmarks/support/xva_comparisons_driver.inl"

int main(int argc, char** argv) {
  return run_bench_xva_comparisons(argc, argv);
}
