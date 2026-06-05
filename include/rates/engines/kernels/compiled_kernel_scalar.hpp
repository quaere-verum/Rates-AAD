#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "execution/kernel_timing.hpp"
#include "rates/engines/compiled/compiled_workload.hpp"

namespace rates {

class CompiledPathWorkspace {
 public:
  explicit CompiledPathWorkspace(const CompiledRatesWorkload& workload)
      : cashflow_dfs(workload.cashflows.size(), 0.0),
        gradient(workload.active_inputs, 0.0) {}

  std::vector<double> cashflow_dfs;
  std::vector<double> gradient;
};

inline bool supports_compiled_swap_scalar(
    const CompiledRatesWorkload& workload) noexcept {
  return workload.grid.steps != 0 &&
         workload.cashflows.size() == workload.grid.times.size() &&
         workload.exercises.empty() &&
         !workload.cashflows.empty();
}

inline bool supports_compiled_european_swaption_scalar(
    const CompiledRatesWorkload& workload) noexcept {
  return workload.grid.steps != 0 &&
         workload.cashflows.size() == workload.grid.times.size() &&
         workload.exercises.size() == 1 &&
         !workload.cashflows.empty();
}

inline double compiled_swap_path_value(const CompiledRatesWorkload& workload,
                                       const double* normals,
                                       CompiledPathWorkspace& workspace) {
  if (!supports_compiled_swap_scalar(workload)) {
    throw std::invalid_argument("compiled swap workload has invalid scalar shape");
  }

  execution::CurrentKernelTimingScope timing(execution::KernelTimingBucket::Forward);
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
    factor = phi * factor + shock_scale * normals[step];
    log_df -= dt * (step_zero_rates[step] + factor);
    const std::size_t begin = event_run_start[step];
    const std::size_t end = begin + event_run_count[step];
    for (std::size_t cashflow = begin; cashflow < end; ++cashflow) {
      cashflow_dfs[cashflow] = std::exp(log_df);
    }
  }

  double pv = 0.0;
  for (double offset : workload.product_value_offsets) {
    pv += offset;
  }
  for (std::size_t cashflow = 0; cashflow < workload.cashflows.size();
       ++cashflow) {
    pv += workload.cashflows[cashflow].amount * cashflow_dfs[cashflow];
  }
  return pv;
}

inline double compiled_european_swaption_path_value(
    const CompiledRatesWorkload& workload,
    const double* normals,
    CompiledPathWorkspace& workspace) {
  if (!supports_compiled_european_swaption_scalar(workload)) {
    throw std::invalid_argument("compiled European swaption workload has invalid scalar shape");
  }

  execution::CurrentKernelTimingScope timing(execution::KernelTimingBucket::Forward);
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
    factor = phi * factor + shock_scale * normals[step];
    log_df -= dt * (step_zero_rates[step] + factor);
    const std::size_t begin = event_run_start[step];
    const std::size_t end = begin + event_run_count[step];
    for (std::size_t cashflow = begin; cashflow < end; ++cashflow) {
      cashflow_dfs[cashflow] = std::exp(log_df);
    }
  }

  const ExerciseEvent& exercise = workload.exercises.front();
  const std::size_t begin = exercise.first_underlying_cashflow;
  const std::size_t end = begin + exercise.underlying_cashflow_count;
  double intrinsic = 0.0;
  for (std::size_t cashflow = begin; cashflow < end; ++cashflow) {
    intrinsic += workload.cashflows[cashflow].amount * cashflow_dfs[cashflow];
  }
  return intrinsic > 0.0 ? intrinsic : 0.0;
}

inline double compiled_european_swaption_path_value_and_gradient(
    const CompiledRatesWorkload& workload,
    const double* normals,
    CompiledPathWorkspace& workspace) {
  std::fill(workspace.gradient.begin(), workspace.gradient.end(), 0.0);
  const double pv =
      compiled_european_swaption_path_value(workload, normals, workspace);
  const double exercise_indicator = pv > 0.0 ? 1.0 : 0.0;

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
        log_adjoint_carry += exercise_indicator *
                             workload.cashflows[index].amount *
                             cashflow_dfs[index];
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

inline double compiled_swap_path_value_and_gradient(
    const CompiledRatesWorkload& workload,
    const double* normals,
    CompiledPathWorkspace& workspace) {
  std::fill(workspace.gradient.begin(), workspace.gradient.end(), 0.0);
  const double pv = compiled_swap_path_value(workload, normals, workspace);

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

}  // namespace rates
