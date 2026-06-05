#pragma once

#include <cstddef>
#include <optional>
#include <stdexcept>
#include <utility>

#include "rates/engines/dynamic_aad/path_runner.hpp"
#include "rates/engines/compiled/fixed_topology.hpp"

namespace execution {

template <class Rng = rng::SobolNormalGenerator>
class SelectedMcRunner {
 public:
  SelectedMcRunner(std::size_t thread_count,
                   const rates::PreparedSwapMcWorkload& workload,
                   Rng rng = Rng{})
      : use_fixed_topology_(rates::supports_fixed_topology(workload)),
        kernel_shape_(workload) {
    if (use_fixed_topology_) {
      fixed_runner_.emplace(thread_count, workload, kernel_shape_, rng);
    } else {
      dynamic_runner_.emplace(thread_count, workload.shape(), rng);
    }
  }

  SelectedMcRunner(const SelectedMcRunner&) = delete;
  SelectedMcRunner& operator=(const SelectedMcRunner&) = delete;

  bool uses_fixed_topology() const noexcept { return use_fixed_topology_; }

  std::size_t thread_count() const noexcept {
    return use_fixed_topology_ ? fixed_runner_->thread_count()
                               : dynamic_runner_->thread_count();
  }

  std::size_t workspace_capacity_bytes() const noexcept {
    return use_fixed_topology_ ? fixed_runner_->workspace_capacity_bytes()
                               : dynamic_runner_->workspace_capacity_bytes();
  }

  const KernelTimingStats& last_timing() const noexcept {
    return use_fixed_topology_ ? fixed_runner_->last_timing()
                               : dynamic_runner_->last_timing();
  }

  McResult price_only(const rates::PreparedSwapMcWorkload& workload,
                      const McRunConfig& config) {
    if (rates::supports_fixed_topology(workload) != use_fixed_topology_) {
      throw std::invalid_argument("SelectedMcRunner workload support mismatch");
    }
    if (use_fixed_topology_) {
      return fixed_runner_->price_only(workload, kernel_shape_, config);
    }
    return dynamic_runner_->price_only(workload, config);
  }

  McResult price_aad(const rates::PreparedSwapMcWorkload& workload,
                     const McRunConfig& config) {
    if (rates::supports_fixed_topology(workload) != use_fixed_topology_) {
      throw std::invalid_argument("SelectedMcRunner workload support mismatch");
    }
    if (use_fixed_topology_) {
      return fixed_runner_->price_aad(workload, kernel_shape_, config);
    }
    return dynamic_runner_->price_aad(workload, config);
  }

  McResult bump_and_revalue(const rates::PreparedSwapMcWorkload& workload,
                            const McRunConfig& config,
    double bump_size = 1.0e-5) {
    if (!use_fixed_topology_) {
      return dynamic_runner_->bump_and_revalue(workload, config, bump_size);
    }

    McResult result = fixed_runner_->price_only(workload, kernel_shape_, config);
    result.gradients.assign(workload.active_inputs(), 0.0);
    result.average_tape_nodes = 0.0;

    for (std::size_t i = 0; i < workload.active_inputs(); ++i) {
      rates::CurveDefinition up = workload.curve();
      rates::CurveDefinition down = workload.curve();
      up.zero_rates[i] += bump_size;
      down.zero_rates[i] -= bump_size;

      const rates::PreparedSwapMcWorkload up_workload(
          std::move(up), workload.swap(), workload.model(), workload.active_inputs());
      const rates::PreparedSwapMcWorkload down_workload(
          std::move(down), workload.swap(), workload.model(), workload.active_inputs());

      const double up_price =
          fixed_runner_->price_only(up_workload, kernel_shape_, config).price;
      const double down_price =
          fixed_runner_->price_only(down_workload, kernel_shape_, config).price;
      result.gradients[i] = (up_price - down_price) / (2.0 * bump_size);
    }
    return result;
  }

 private:
  bool use_fixed_topology_ = false;
  rates::PreparedSwapKernelShape kernel_shape_;
  std::optional<rates::FixedTopologyMcRunner<Rng>> fixed_runner_;
  std::optional<DynamicTapeMcRunner<Rng>> dynamic_runner_;
};

template <class Rng>
McResult price_only_mc_selected_parallel_one_shot(
    const rates::PreparedSwapMcWorkload& workload,
    const McRunConfig& config,
    std::size_t thread_count,
    const Rng& rng) {
  SelectedMcRunner<Rng> runner(thread_count, workload, rng);
  return runner.price_only(workload, config);
}

inline McResult price_only_mc_selected_parallel(
    const rates::PreparedSwapMcWorkload& workload,
    const McRunConfig& config,
    std::size_t thread_count = 0) {
  return price_only_mc_selected_parallel_one_shot(
      workload, config, thread_count, rng::SobolNormalGenerator{});
}

template <class Rng>
McResult price_aad_mc_selected_parallel_one_shot(
    const rates::PreparedSwapMcWorkload& workload,
    const McRunConfig& config,
    std::size_t thread_count,
    const Rng& rng) {
  SelectedMcRunner<Rng> runner(thread_count, workload, rng);
  return runner.price_aad(workload, config);
}

inline McResult price_aad_mc_selected_parallel(
    const rates::PreparedSwapMcWorkload& workload,
    const McRunConfig& config,
    std::size_t thread_count = 0) {
  return price_aad_mc_selected_parallel_one_shot(
      workload, config, thread_count, rng::SobolNormalGenerator{});
}

}  // namespace execution

namespace mc {

template <class Rng = rng::SobolNormalGenerator>
using SelectedMcRunner = execution::SelectedMcRunner<Rng>;
using execution::price_aad_mc_selected_parallel;
using execution::price_aad_mc_selected_parallel_one_shot;
using execution::price_only_mc_selected_parallel;
using execution::price_only_mc_selected_parallel_one_shot;

}  // namespace mc
