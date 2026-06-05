#pragma once

#include <cstddef>
#include <cmath>

namespace rates {

struct ShortRateModel {
  double sigma = 0.01;
  double mean_reversion = 0.03;
  std::size_t steps_per_year = 12;

  std::size_t step_count(double maturity) const {
    const auto steps = static_cast<std::size_t>(std::ceil(maturity * static_cast<double>(steps_per_year)));
    return steps == 0 ? 1 : steps;
  }
};

}  // namespace rates

