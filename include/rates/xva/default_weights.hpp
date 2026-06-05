#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

#include "rates/xva/xva_config.hpp"

namespace rates {

struct XvaDefaultWeights {
  std::vector<double> cva_default_weights;
  std::vector<double> dva_default_weights;
};

namespace detail {

inline void append_internal_knots(const PiecewiseFlatHazardCreditCurve& curve,
                                  double begin,
                                  double end,
                                  std::vector<double>& grid) {
  for (double knot : curve.times) {
    if (knot > begin + 1.0e-14 && knot < end - 1.0e-14) {
      grid.push_back(knot);
    }
  }
}

}  // namespace detail

inline XvaDefaultWeights make_xva_default_weights(const XvaConfig& config) {
  if (config.exposure_times.empty()) {
    throw std::invalid_argument("xVA exposure grid must not be empty");
  }
  double previous_exposure = 0.0;
  for (double t : config.exposure_times) {
    if (!(t > previous_exposure)) {
      throw std::invalid_argument("xVA exposure times must increase");
    }
    previous_exposure = t;
  }
  validate_recovery(config.counterparty.recovery);
  validate_recovery(config.own.recovery);

  XvaDefaultWeights weights;
  weights.cva_default_weights.assign(config.exposure_times.size(), 0.0);
  weights.dva_default_weights.assign(config.exposure_times.size(), 0.0);

  double left_exposure = 0.0;
  for (std::size_t exposure = 0; exposure < config.exposure_times.size();
       ++exposure) {
    const double right_exposure = config.exposure_times[exposure];
    std::vector<double> grid;
    grid.reserve(8);
    grid.push_back(left_exposure);
    detail::append_internal_knots(config.counterparty, left_exposure,
                                  right_exposure, grid);
    detail::append_internal_knots(config.own, left_exposure, right_exposure,
                                  grid);
    grid.push_back(right_exposure);
    std::sort(grid.begin(), grid.end());
    grid.erase(std::unique(grid.begin(), grid.end(),
                           [](double lhs, double rhs) {
                             return std::fabs(lhs - rhs) <= 1.0e-14;
                           }),
               grid.end());

    for (std::size_t i = 1; i < grid.size(); ++i) {
      const double a = grid[i - 1];
      const double b = grid[i];
      if (!(b > a)) {
        continue;
      }
      const double lambda_c =
          hazard_rate_on_interval(config.counterparty, a + 0.5 * (b - a));
      const double lambda_o =
          hazard_rate_on_interval(config.own, a + 0.5 * (b - a));
      if (config.mode == XvaMode::UnilateralCva ||
          config.mode == XvaMode::UnilateralDva) {
        if (config.mode == XvaMode::UnilateralCva && lambda_c > 0.0) {
          weights.cva_default_weights[exposure] +=
              survival(config.counterparty, a) *
              (1.0 - std::exp(-lambda_c * (b - a)));
        }
        if (config.mode == XvaMode::UnilateralDva && lambda_o > 0.0) {
          weights.dva_default_weights[exposure] +=
              survival(config.own, a) *
              (1.0 - std::exp(-lambda_o * (b - a)));
        }
        continue;
      }

      const double lambda_sum = lambda_c + lambda_o;
      if (lambda_sum <= 0.0) {
        continue;
      }
      const double joint_survival =
          std::exp(-integrated_hazard(config.counterparty, a) -
                   integrated_hazard(config.own, a));
      const double interval_default =
          joint_survival * (1.0 - std::exp(-lambda_sum * (b - a)));
      weights.cva_default_weights[exposure] +=
          interval_default * lambda_c / lambda_sum;
      weights.dva_default_weights[exposure] +=
          interval_default * lambda_o / lambda_sum;
    }
    left_exposure = right_exposure;
  }

  return weights;
}

}  // namespace rates
