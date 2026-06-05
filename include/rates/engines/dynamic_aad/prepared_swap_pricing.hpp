#pragma once

#include <cstddef>
#include <vector>

#include "aad/active.hpp"
#include "rates/engines/dynamic_aad/prepared_discounting.hpp"
#include "rates/engines/workspaces/prepared_workload.hpp"

namespace rates {

template <class Scalar>
Scalar pathwise_swap_pv_prepared(const PreparedSwapMcWorkload& workload,
                                 const std::vector<Scalar>& zero_rates,
                                 const std::vector<double>& normals,
                                 std::vector<Scalar>& discount_scratch) {
  path_discount_factors_prepared_into(workload, zero_rates, normals, discount_scratch);

  Scalar fixed_leg(0.0);
  for (std::size_t i = 0; i < workload.payments(); ++i) {
    fixed_leg = fixed_leg +
                discount_scratch[i] *
                    (workload.swap().notional * workload.swap().fixed_rate *
                     workload.schedule().accruals[i]);
  }

  const Scalar floating_leg = workload.swap().notional * (1.0 - discount_scratch.back());
  return workload.swap().receive_float ? floating_leg - fixed_leg : fixed_leg - floating_leg;
}

inline aad::FastActive pathwise_swap_pv_prepared_fast(
    const PreparedSwapMcWorkload& workload,
    const std::vector<aad::FastActive>& zero_rates,
    const std::vector<double>& normals,
    std::vector<aad::FastActive>& discount_scratch,
    const aad::TapeMath& math) {
  path_discount_factors_prepared_into_fast(
      workload, zero_rates, normals, discount_scratch, math);

  aad::FastActive fixed_leg = math.constant(0.0);
  for (std::size_t i = 0; i < workload.payments(); ++i) {
    const double coupon =
        workload.swap().notional * workload.swap().fixed_rate *
        workload.schedule().accruals[i];
    fixed_leg = math.add_scaled(fixed_leg, coupon, discount_scratch[i]);
  }

  const aad::FastActive floating_leg = math.fma(
      -workload.swap().notional, discount_scratch.back(), workload.swap().notional);
  return workload.swap().receive_float ? math.sub(floating_leg, fixed_leg)
                                       : math.sub(fixed_leg, floating_leg);
}

}  // namespace rates
