#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

#include "execution/kernel_timing.hpp"
#include "rates/engines/compiled/fixed_topology_shape.hpp"
#include "rates/engines/workspaces/fixed_topology_workspace.hpp"
#include "rates/engines/workspaces/prepared_workload.hpp"

namespace rates {
inline bool supports_fixed_topology(const PreparedSwapMcWorkload& workload) noexcept {
  return workload.payments() != 0 && workload.steps() != 0;
}

inline double fixed_topology_path_value(
    const PreparedSwapMcWorkload& workload,
    const PreparedSwapKernelShape& kernel_shape,
    const std::vector<double>& normals,
    FixedSwapAadWorkspace& workspace) {
  execution::CurrentKernelTimingScope timing(execution::KernelTimingBucket::Forward);
  const std::size_t steps = workload.steps();
  const std::size_t payments = workload.payments();
  const double dt = workload.dt();
  const double phi = workload.phi();
  const double shock_scale = workload.shock_scale();
  const double notional = workload.swap().notional;
  const bool receive_float = workload.swap().receive_float;
  double factor = 0.0;
  double log_df = 0.0;
  const double* const step_zero_rates = workload.step_zero_rates().data();
  const std::size_t* const payment_run_start = workload.payment_run_start().data();
  const std::size_t* const payment_run_count = workload.payment_run_count().data();
  const double* const coupon_amounts = workload.coupon_amounts().data();
  double* const payment_dfs = workspace.payment_dfs.data();
  for (std::size_t step = 0; step < steps; ++step) {
    factor = phi * factor + shock_scale * normals[step];
    log_df -= dt * (step_zero_rates[step] + factor);
    const std::size_t payment_begin = payment_run_start[step];
    const std::size_t payment_end =
        payment_begin + payment_run_count[step];
    for (std::size_t payment = payment_begin; payment < payment_end; ++payment) {
      payment_dfs[payment] = std::exp(log_df);
    }
  }

  double fixed_leg = 0.0;
  for (std::size_t i = 0; i < payments; ++i) {
    fixed_leg += coupon_amounts[i] * payment_dfs[i];
  }

  const double last_df = payment_dfs[payments - 1];
  const double floating = notional * (1.0 - last_df);
  (void)kernel_shape;
  return receive_float ? floating - fixed_leg : fixed_leg - floating;
}

inline double fixed_topology_path_value_and_gradient(
    const PreparedSwapMcWorkload& workload,
    const PreparedSwapKernelShape& kernel_shape,
    const std::vector<double>& normals,
    FixedSwapAadWorkspace& workspace) {
  std::fill(workspace.gradient.begin(), workspace.gradient.end(), 0.0);

  double pv = 0.0;
  const std::size_t steps = workload.steps();
  const std::size_t payments = workload.payments();
  const double dt = workload.dt();
  const double phi = workload.phi();
  const double shock_scale = workload.shock_scale();
  const double notional = workload.swap().notional;
  const bool receive_float = workload.swap().receive_float;
  const std::size_t* const payment_run_start = workload.payment_run_start().data();
  const std::size_t* const payment_run_count = workload.payment_run_count().data();
  const double* const coupon_amounts = workload.coupon_amounts().data();
  const double* const payment_df_adjoints = workload.payment_df_adjoints().data();
  double* const payment_dfs = workspace.payment_dfs.data();
  {
    execution::CurrentKernelTimingScope timing(execution::KernelTimingBucket::Forward);
    double factor = 0.0;
    double log_df = 0.0;
    const double* const step_zero_rates = workload.step_zero_rates().data();
    for (std::size_t step = 0; step < steps; ++step) {
      factor = phi * factor + shock_scale * normals[step];
      log_df -= dt * (step_zero_rates[step] + factor);
      const std::size_t payment_begin = payment_run_start[step];
      const std::size_t payment_end =
          payment_begin + payment_run_count[step];
      for (std::size_t payment = payment_begin; payment < payment_end; ++payment) {
        payment_dfs[payment] = std::exp(log_df);
      }
    }

    double fixed_leg = 0.0;
    for (std::size_t i = 0; i < payments; ++i) {
      fixed_leg += coupon_amounts[i] * payment_dfs[i];
    }

    const double last_df = payment_dfs[payments - 1];
    const double floating = notional * (1.0 - last_df);
    pv = receive_float ? floating - fixed_leg : fixed_leg - floating;
  }

  {
    execution::CurrentKernelTimingScope timing(execution::KernelTimingBucket::Reverse);
    double log_adjoint_carry = 0.0;
    const std::size_t* const scatter_count = workload.scatter_count().data();
    const std::size_t* const scatter_first_idx =
        workload.scatter_first_idx().data();
    const std::size_t* const scatter_second_idx =
        workload.scatter_second_idx().data();
    const double* const scatter_first_weight =
        workload.scatter_first_weight().data();
    const double* const scatter_second_weight =
        workload.scatter_second_weight().data();
    double* const gradient = workspace.gradient.data();
    for (std::size_t step = steps; step > 0; --step) {
      const std::size_t step_index = step - 1;
      const std::size_t payment_begin = payment_run_start[step_index];
      const std::size_t payment_end =
          payment_begin + payment_run_count[step_index];
      for (std::size_t payment = payment_end; payment > payment_begin; --payment) {
        const std::size_t payment_index = payment - 1;
        log_adjoint_carry += payment_df_adjoints[payment_index] *
                             payment_dfs[payment_index];
      }

      const double zero_adjoint = -dt * log_adjoint_carry;
      if (scatter_count[step_index] >= 1) {
        gradient[scatter_first_idx[step_index]] +=
            scatter_first_weight[step_index] * zero_adjoint;
        if (scatter_count[step_index] == 2) {
          gradient[scatter_second_idx[step_index]] +=
              scatter_second_weight[step_index] * zero_adjoint;
        }
      }
    }
  }

  (void)kernel_shape;
  return pv;
}

}  // namespace rates
