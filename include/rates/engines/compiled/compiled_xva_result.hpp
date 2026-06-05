#pragma once

#include <vector>

#include "execution/kernel_timing.hpp"
#include "rates/xva/xva_result.hpp"

namespace rates {

struct XvaTimingBreakdown {
  double compile_ms = 0.0;
  double normal_generation_ms = 0.0;
  double path_kernel_ms = 0.0;
  double reverse_ms = 0.0;
  double reduction_ms = 0.0;
  double chain_rule_ms = 0.0;
  double total_ms = 0.0;
  execution::KernelTimingStats kernel;
};

using CompiledXvaTimingBreakdown = XvaTimingBreakdown;

struct CompiledXvaRunResult {
  XvaResult xva;
  std::vector<double> calibrated_input_gradient;
  XvaTimingBreakdown timings;
  double standard_error = 0.0;
  double average_tape_nodes = 0.0;
};

}  // namespace rates
