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

class CompiledPortfolioPathWorkspace {
 public:
  explicit CompiledPortfolioPathWorkspace(const CompiledRatesWorkload& workload)
      : event_dfs(workload.grid.times.size(), 0.0),
        event_df_adjoints(workload.grid.times.size(), 0.0),
        gradient(workload.active_inputs, 0.0),
        netting_values(netting_value_size(workload), 0.0) {}

  static std::size_t netting_value_size(const CompiledRatesWorkload& workload) {
    std::uint32_t max_id = 0;
    for (const NettingSetDefinition& netting_set : workload.netting_sets) {
      max_id = std::max(max_id, netting_set.netting_set_id);
    }
    return static_cast<std::size_t>(max_id) + 1;
  }

  std::vector<double> event_dfs;
  std::vector<double> event_df_adjoints;
  std::vector<double> gradient;
  std::vector<double> netting_values;
};

inline bool supports_compiled_swap_portfolio_scalar(
    const CompiledRatesWorkload& workload) noexcept {
  return workload.grid.steps != 0 &&
         !workload.grid.times.empty() &&
         !workload.products.empty() &&
         !workload.cashflows.empty() &&
         workload.exercises.empty();
}

inline void compiled_portfolio_forward_dfs(
    const CompiledRatesWorkload& workload,
    const double* normals,
    CompiledPortfolioPathWorkspace& workspace) {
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
  double* const event_dfs = workspace.event_dfs.data();

  for (std::size_t step = 0; step < steps; ++step) {
    factor = phi * factor + shock_scale * normals[step];
    log_df -= dt * (step_zero_rates[step] + factor);
    const std::size_t begin = event_run_start[step];
    const std::size_t end = begin + event_run_count[step];
    for (std::size_t event = begin; event < end; ++event) {
      event_dfs[event] = std::exp(log_df);
    }
  }
}

inline void compiled_portfolio_reverse_from_event_adjoints(
    const CompiledRatesWorkload& workload,
    CompiledPortfolioPathWorkspace& workspace) {
  execution::CurrentKernelTimingScope timing(execution::KernelTimingBucket::Reverse);
  std::fill(workspace.gradient.begin(), workspace.gradient.end(), 0.0);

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
  const double* const event_dfs = workspace.event_dfs.data();
  const double* const event_df_adjoints = workspace.event_df_adjoints.data();
  double* const gradient = workspace.gradient.data();

  for (std::size_t step = workload.grid.steps; step > 0; --step) {
    const std::size_t step_index = step - 1;
    const std::size_t begin = event_run_start[step_index];
    const std::size_t end = begin + event_run_count[step_index];
    for (std::size_t event = end; event > begin; --event) {
      const std::size_t index = event - 1;
      log_adjoint_carry += event_df_adjoints[index] * event_dfs[index];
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

inline double compiled_swap_portfolio_path_value(
    const CompiledRatesWorkload& workload,
    const double* normals,
    CompiledPortfolioPathWorkspace& workspace) {
  if (!supports_compiled_swap_portfolio_scalar(workload)) {
    throw std::invalid_argument("compiled swap portfolio workload has invalid shape");
  }

  execution::CurrentKernelTimingScope timing(execution::KernelTimingBucket::Forward);
  compiled_portfolio_forward_dfs(workload, normals, workspace);

  double pv = 0.0;
  for (const ProductDefinition& product : workload.products) {
    pv += product.value_offset;
  }
  for (const CashflowEvent& cashflow : workload.cashflows) {
    pv += cashflow.amount * workspace.event_dfs[cashflow.event_index];
  }
  return pv;
}

inline double compiled_swap_portfolio_path_value_and_gradient(
    const CompiledRatesWorkload& workload,
    const double* normals,
    CompiledPortfolioPathWorkspace& workspace) {
  std::fill(workspace.event_df_adjoints.begin(),
            workspace.event_df_adjoints.end(), 0.0);
  const double pv =
      compiled_swap_portfolio_path_value(workload, normals, workspace);
  for (const CashflowEvent& cashflow : workload.cashflows) {
    workspace.event_df_adjoints[cashflow.event_index] += cashflow.amount;
  }
  compiled_portfolio_reverse_from_event_adjoints(workload, workspace);
  return pv;
}

inline double compiled_netted_exposure_path_value_and_gradient(
    const CompiledRatesWorkload& workload,
    const double* normals,
    CompiledPortfolioPathWorkspace& workspace) {
  if (!supports_compiled_swap_portfolio_scalar(workload) ||
      workload.exposure_events.empty()) {
    throw std::invalid_argument("compiled netted exposure workload has invalid shape");
  }

  std::fill(workspace.event_df_adjoints.begin(),
            workspace.event_df_adjoints.end(), 0.0);
  std::fill(workspace.gradient.begin(), workspace.gradient.end(), 0.0);

  {
    execution::CurrentKernelTimingScope timing(execution::KernelTimingBucket::Forward);
    compiled_portfolio_forward_dfs(workload, normals, workspace);
  }

  double objective = 0.0;
  for (const ExposureEvent& exposure : workload.exposure_events) {
    std::fill(workspace.netting_values.begin(),
              workspace.netting_values.end(), 0.0);

    for (const ProductDefinition& product : workload.products) {
      if (product.netting_set_id == exposure.netting_set_id &&
          exposure.event_step < product.maturity_step) {
        workspace.netting_values[product.netting_set_id] +=
            product.value_offset * workspace.event_dfs[exposure.event_index];
      }
    }
    for (const CashflowEvent& cashflow : workload.cashflows) {
      if (cashflow.netting_set_id == exposure.netting_set_id &&
          cashflow.event_step > exposure.event_step) {
        workspace.netting_values[cashflow.netting_set_id] +=
            cashflow.amount * workspace.event_dfs[cashflow.event_index];
      }
    }

    const double net_value = workspace.netting_values[exposure.netting_set_id];
    if (net_value > 0.0) {
      objective += net_value;
      for (const ProductDefinition& product : workload.products) {
        if (product.netting_set_id == exposure.netting_set_id &&
            exposure.event_step < product.maturity_step) {
          workspace.event_df_adjoints[exposure.event_index] +=
              product.value_offset;
        }
      }
      for (const CashflowEvent& cashflow : workload.cashflows) {
        if (cashflow.netting_set_id == exposure.netting_set_id &&
            cashflow.event_step > exposure.event_step) {
          workspace.event_df_adjoints[cashflow.event_index] += cashflow.amount;
        }
      }
    }
  }

  compiled_portfolio_reverse_from_event_adjoints(workload, workspace);
  return objective;
}

}  // namespace rates
