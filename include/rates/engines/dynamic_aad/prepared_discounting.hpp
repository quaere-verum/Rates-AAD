#pragma once

#include <cstddef>
#include <vector>

#include "aad/active.hpp"
#include "rates/engines/workspaces/prepared_workload.hpp"

namespace rates {

template <class Scalar>
void path_discount_factors_prepared_into(const PreparedSwapMcWorkload& workload,
                                         const std::vector<Scalar>& zero_rates,
                                         const std::vector<double>& normals,
                                         std::vector<Scalar>& dfs) {
  using aad::exp;

  Scalar log_df(0.0);
  double factor = 0.0;
  std::size_t observation = 0;

  for (std::size_t step = 0; step < workload.steps(); ++step) {
    factor = workload.phi() * factor + workload.shock_scale() * normals[step];
    const Scalar short_rate =
        interpolated_zero_rate(workload, zero_rates, step) + factor;
    log_df = log_df - short_rate * workload.dt();

    while (observation < workload.payments() &&
           workload.payment_step_indices()[observation] == step) {
      dfs[observation] = exp(log_df);
      ++observation;
    }
  }
}

inline void path_discount_factors_prepared_into_fast(
    const PreparedSwapMcWorkload& workload,
    const std::vector<aad::FastActive>& zero_rates,
    const std::vector<double>& normals,
    std::vector<aad::FastActive>& dfs,
    const aad::TapeMath& math) {
  aad::FastActive log_df = math.constant(0.0);
  double factor = 0.0;
  std::size_t observation = 0;

  for (std::size_t step = 0; step < workload.steps(); ++step) {
    factor = workload.phi() * factor + workload.shock_scale() * normals[step];
    const aad::FastActive zero_rate =
        interpolated_zero_rate_fast(workload, zero_rates, step, math);
    log_df = math.linear_combination_2(
        1.0, log_df, -workload.dt(), zero_rate, -workload.dt() * factor);

    while (observation < workload.payments() &&
           workload.payment_step_indices()[observation] == step) {
      dfs[observation] = math.exp(log_df);
      ++observation;
    }
  }
}

}  // namespace rates
