#pragma once

#include <cstddef>
#include <stdexcept>
#include <vector>

#include "rates/instruments/exercise_policy.hpp"
#include "rates/instruments/swap.hpp"

namespace rates {

struct BermudanSwaption {
  FixedFloatSwap underlying;
  std::vector<double> exercise_times;
  FrozenExercisePolicy policy;
};

inline void validate_bermudan_swaption(const BermudanSwaption& swaption) {
  const FixedFloatSwap& swap = swaption.underlying;
  if (swap.notional <= 0.0 || swap.fixed_rate < 0.0 ||
      swap.maturity <= 0.0 || swap.pay_interval <= 0.0) {
    throw std::invalid_argument("invalid Bermudan underlying swap");
  }
  if (swaption.exercise_times.empty()) {
    throw std::invalid_argument("Bermudan swaption requires exercise dates");
  }
  for (std::size_t i = 0; i < swaption.exercise_times.size(); ++i) {
    const double exercise = swaption.exercise_times[i];
    if (!(exercise > 0.0) || !(exercise < swap.maturity)) {
      throw std::invalid_argument("invalid Bermudan exercise date");
    }
    if (i != 0 && !(exercise > swaption.exercise_times[i - 1])) {
      throw std::invalid_argument("Bermudan exercise dates must be increasing");
    }
  }
  const std::size_t stride = swaption.policy.coefficients_per_exercise;
  if (stride < lsm_basis_size(swaption.policy.basis) ||
      swaption.policy.coefficients.size() <
          stride * swaption.exercise_times.size()) {
    throw std::invalid_argument(
        "Bermudan frozen policy has insufficient coefficients");
  }
}

}  // namespace rates
