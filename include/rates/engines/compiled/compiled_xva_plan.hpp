#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "rates/engines/compiled/compiled_xva_options.hpp"
#include "rates/engines/compiled/compiled_xva_result.hpp"
#include "rates/engines/compiled/compiled_workload.hpp"
#include "rates/xva/xva_config.hpp"
#include "rates/xva/xva_result.hpp"

namespace rates {

struct CompiledXvaExposureBook;

struct XvaBookDefinition {
  std::vector<CompiledRatesWorkload> workloads;

  static XvaBookDefinition from_workload(CompiledRatesWorkload workload);
};

struct XvaCompileOptions {
  bool require_shared_path_dynamics = true;
  bool require_swap_portfolio_workloads = true;
  bool enable_cashflow_compression = false;
  CashflowCompressionPolicy compression_policy =
      CashflowCompressionPolicy::Off;
  ThreadSchedulingPolicy scheduling_policy =
      ThreadSchedulingPolicy::StaticEqualPathRanges;
};

struct XvaRunOptions {
  XvaConfig config;
  std::size_t paths = 0;
  std::uint64_t seed = 0;
  std::size_t threads = 0;
  bool calculate_gradients = true;
  ThreadSchedulingPolicy scheduling_policy =
      ThreadSchedulingPolicy::StaticEqualPathRanges;
};

struct XvaPlanStats {
  std::size_t workloads = 0;
  std::size_t products = 0;
  std::size_t netting_sets = 0;
  std::size_t exposure_dates = 0;
  std::size_t max_steps = 0;
  std::size_t active_inputs = 0;
  std::size_t curve_nodes = 0;
  std::size_t event_count = 0;
  std::size_t exposure_count = 0;
  std::size_t netting_set_count = 0;
  std::size_t product_count = 0;
  std::size_t cashflow_count = 0;
  std::size_t active_input_count = 0;
  std::size_t workspace_bytes = 0;
  std::size_t simd_width = 0;
};

class CompiledXvaPlan {
 public:
  CompiledXvaPlan();
  CompiledXvaPlan(const CompiledXvaPlan&) noexcept = default;
  CompiledXvaPlan(CompiledXvaPlan&&) noexcept = default;
  CompiledXvaPlan& operator=(const CompiledXvaPlan&) noexcept = default;
  CompiledXvaPlan& operator=(CompiledXvaPlan&&) noexcept = default;
  ~CompiledXvaPlan();

  static CompiledXvaPlan compile(XvaBookDefinition book,
                                 XvaCompileOptions options = {});
  static CompiledXvaPlan compile(CompiledXvaExposureBook book,
                                 CompiledXvaOptions options = {});

  XvaResult run(const XvaRunOptions& options) const;
  CompiledXvaRunResult run(const CompiledXvaRunInputs& inputs) const;

  const XvaPlanStats& stats() const noexcept;

  const std::vector<CompiledRatesWorkload>& workloads() const noexcept;

 private:
  struct Impl;

  explicit CompiledXvaPlan(std::shared_ptr<const Impl> impl) noexcept;

  std::shared_ptr<const Impl> impl_;
};

}  // namespace rates
