#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "execution/kernel_timing.hpp"
#include "rates/curves/curve.hpp"
#include "rates/engines/compiled/bermudan.hpp"
#include "rates/engines/compiled/compiled_exp_mode.hpp"
#include "rates/engines/compiled/compiled_xva_options.hpp"
#include "rates/engines/compiled/compiled_workload.hpp"
#include "rates/engines/compiled/sparse_path.hpp"
#include "rates/models/short_rate_model.hpp"
#include "rates/xva/xva_result.hpp"

namespace rates {

struct CompiledXvaExposureRunConfig {
  std::size_t paths = 10000;
  std::size_t active_inputs = 20;
  std::uint64_t seed = 20260514;
  bool materialize_path_gradient = false;
  CompiledExpMode exp_mode = CompiledExpMode::Fast;
  CashflowCompressionPolicy cashflow_compression_policy =
      CashflowCompressionPolicy::Off;
  ThreadSchedulingPolicy scheduling_policy =
      ThreadSchedulingPolicy::StaticEqualPathRanges;
  ExposureWorkspacePolicy exposure_workspace_policy =
      ExposureWorkspacePolicy::Dense;
};

struct CompiledXvaExposureBook {
  CurveDefinition curve;
  ShortRateModel model;
  std::vector<double> exposure_times;
  std::vector<CompiledRatesWorkload> swaps;
  std::vector<CompiledRatesWorkload> swaptions;
  std::vector<CompiledRatesWorkload> bermudans;
  std::vector<FrozenExercisePolicy> bermudan_policies;
  SparsePathData sparse_path;
  std::size_t max_steps = 0;
};

struct CompiledXvaExposureRunResult {
  XvaResult xva;
  double standard_error = 0.0;
  double average_tape_nodes = 0.0;
  execution::KernelTimingStats timing;
};

}  // namespace rates
