#pragma once

#include <cstddef>
#include <cstdint>

#include "rates/engines/compiled/compiled_exp_mode.hpp"
#include "rates/xva/xva_config.hpp"

namespace rates {

enum class CashflowCompressionPolicy {
  Off,
  Conservative,
  AggressiveSafe,
};

enum class ThreadSchedulingPolicy {
  StaticEqualPathRanges,
  CostWeightedNettingSets,
  CostWeightedProducts,
  CostWeightedHybrid,
};

enum class ExposureWorkspacePolicy {
  Dense,
  SparseActive,
};

struct CompiledXvaOptions {
  std::size_t paths = 0;
  std::size_t thread_count = 0;
  std::size_t active_inputs = 0;
  std::uint64_t seed = 20260514;
  bool use_simd = true;
  bool collect_timing = false;
  bool materialize_path_gradient = false;
  CompiledExpMode exp_mode = CompiledExpMode::Fast;
  CashflowCompressionPolicy cashflow_compression_policy =
      CashflowCompressionPolicy::Off;
  ThreadSchedulingPolicy scheduling_policy =
      ThreadSchedulingPolicy::StaticEqualPathRanges;
  ExposureWorkspacePolicy exposure_workspace_policy =
      ExposureWorkspacePolicy::Dense;
};

struct CompiledXvaRunInputs {
  XvaConfig config;
  std::size_t paths = 0;
  std::size_t thread_count = 0;
  std::uint64_t seed = 0;
  bool use_simd = true;
  bool calculate_gradients = true;
  ThreadSchedulingPolicy scheduling_policy =
      ThreadSchedulingPolicy::StaticEqualPathRanges;
  ExposureWorkspacePolicy exposure_workspace_policy =
      ExposureWorkspacePolicy::Dense;
};

}  // namespace rates
