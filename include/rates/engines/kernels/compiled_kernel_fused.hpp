#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "execution/aggregator.hpp"
#include "execution/kernel_timing.hpp"
#include "rates/engines/dynamic_aad/path_runner.hpp"
#include "rng/sobol_normal.hpp"
#include "rates/engines/kernels/compiled_kernel_scalar.hpp"
#include "rates/engines/compiled/compiled_workload.hpp"

namespace rates {

template <class Rng>
inline double compiled_swap_path_value_fused_rng(
    const CompiledRatesWorkload& workload,
    Rng& rng,
    CompiledPathWorkspace& workspace) {
  if (!supports_compiled_swap_scalar(workload)) {
    throw std::invalid_argument("compiled swap workload has invalid fused shape");
  }

  const std::size_t steps = workload.grid.steps;
  const double dt = workload.grid.dt;
  const double phi = std::exp(-workload.model.mean_reversion * dt);
  const double shock_scale = workload.model.sigma * std::sqrt(dt);

  double factor = 0.0;
  double log_df = 0.0;
  const double* const step_zero_rates = workload.curve_steps.zero_rate.data();
  const std::uint32_t* const event_run_start =
      workload.grid.first_event_at_step.data();
  const std::uint32_t* const event_run_count =
      workload.grid.event_count_at_step.data();
  double* const cashflow_dfs = workspace.cashflow_dfs.data();

  for (std::size_t step = 0; step < steps; ++step) {
    double normal = 0.0;
    {
      execution::CurrentKernelTimingScope timing(execution::KernelTimingBucket::RngFill);
      normal = rng.current_path_normal(step);
    }
    {
      execution::CurrentKernelTimingScope timing(execution::KernelTimingBucket::Forward);
      factor = phi * factor + shock_scale * normal;
      log_df -= dt * (step_zero_rates[step] + factor);
      const std::size_t begin = event_run_start[step];
      const std::size_t end = begin + event_run_count[step];
      for (std::size_t cashflow = begin; cashflow < end; ++cashflow) {
        cashflow_dfs[cashflow] = std::exp(log_df);
      }
    }
  }

  double pv = 0.0;
  for (double offset : workload.product_value_offsets) {
    pv += offset;
  }
  for (std::size_t cashflow = 0; cashflow < workload.cashflows.size();
       ++cashflow) {
    pv += workload.cashflows[cashflow].amount *
          workspace.cashflow_dfs[cashflow];
  }
  rng.advance_path();
  return pv;
}

template <class Rng>
inline double compiled_swap_path_value_and_gradient_fused_rng(
    const CompiledRatesWorkload& workload,
    Rng& rng,
    CompiledPathWorkspace& workspace) {
  std::fill(workspace.gradient.begin(), workspace.gradient.end(), 0.0);
  const double pv =
      compiled_swap_path_value_fused_rng(workload, rng, workspace);

  {
    execution::CurrentKernelTimingScope timing(execution::KernelTimingBucket::Reverse);
    double log_adjoint_carry = 0.0;
    const std::uint32_t* const event_run_start =
        workload.grid.first_event_at_step.data();
    const std::uint32_t* const event_run_count =
        workload.grid.event_count_at_step.data();
    const std::uint8_t* const scatter_count =
        workload.curve_steps.scatter_count.data();
    const std::uint32_t* const first_idx =
        workload.curve_steps.scatter_first_idx.data();
    const std::uint32_t* const second_idx =
        workload.curve_steps.scatter_second_idx.data();
    const double* const first_weight =
        workload.curve_steps.scatter_first_weight.data();
    const double* const second_weight =
        workload.curve_steps.scatter_second_weight.data();
    const double* const cashflow_dfs = workspace.cashflow_dfs.data();
    double* const gradient = workspace.gradient.data();

    for (std::size_t step = workload.grid.steps; step > 0; --step) {
      const std::size_t step_index = step - 1;
      const std::size_t begin = event_run_start[step_index];
      const std::size_t end = begin + event_run_count[step_index];
      for (std::size_t cashflow = end; cashflow > begin; --cashflow) {
        const std::size_t index = cashflow - 1;
        log_adjoint_carry +=
            workload.cashflows[index].amount * cashflow_dfs[index];
      }

      const double zero_adjoint = -workload.grid.dt * log_adjoint_carry;
      if (scatter_count[step_index] >= 1) {
        gradient[first_idx[step_index]] +=
            first_weight[step_index] * zero_adjoint;
        if (scatter_count[step_index] == 2) {
          gradient[second_idx[step_index]] +=
              second_weight[step_index] * zero_adjoint;
        }
      }
    }
  }
  return pv;
}

inline execution::MonteCarloResult compiled_swap_price_only_fused_range(
    const CompiledRatesWorkload& workload,
    const execution::MonteCarloRunConfig& config,
    std::size_t first_path,
    std::size_t path_count) {
  execution::MonteCarloAccumulator accumulator(0);
  rng::SobolNormalGenerator rng;
  rng.reserve_dimension(workload.grid.steps);
  rng.begin_path_range(config.seed, first_path, path_count, workload.grid.steps);
  CompiledPathWorkspace workspace(workload);
  execution::add_current_paths(path_count);
  for (std::size_t local = 0; local < path_count; ++local) {
    const double pv =
        compiled_swap_path_value_fused_rng(workload, rng, workspace);
    {
      execution::CurrentKernelTimingScope timing(execution::KernelTimingBucket::Accumulate);
      accumulator.add_value(pv);
    }
  }
  return accumulator.result();
}

inline execution::MonteCarloResult compiled_swap_aad_fused_range(
    const CompiledRatesWorkload& workload,
    const execution::MonteCarloRunConfig& config,
    std::size_t first_path,
    std::size_t path_count) {
  execution::MonteCarloAccumulator accumulator(workload.active_inputs);
  rng::SobolNormalGenerator rng;
  rng.reserve_dimension(workload.grid.steps);
  rng.begin_path_range(config.seed, first_path, path_count, workload.grid.steps);
  CompiledPathWorkspace workspace(workload);
  execution::add_current_paths(path_count);
  for (std::size_t local = 0; local < path_count; ++local) {
    const double pv =
        compiled_swap_path_value_and_gradient_fused_rng(
            workload, rng, workspace);
    {
      execution::CurrentKernelTimingScope timing(execution::KernelTimingBucket::Accumulate);
      accumulator.add(pv, workspace.gradient);
    }
  }
  return accumulator.result();
}

}  // namespace rates
