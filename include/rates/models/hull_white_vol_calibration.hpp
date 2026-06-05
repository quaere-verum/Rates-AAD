#pragma once

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <vector>

#include "rates/vol/swaption_vol_cube.hpp"

namespace rates {

struct HullWhiteSingleSigmaCalibration {
  double mean_reversion = 0.03;
  double sigma = 0.0;
  std::vector<double> sigma_vol_quote_jacobian;
};

inline double calibrate_hull_white_sigma_to_normal_vols(
    const SwaptionVolCube& cube,
    double mean_reversion = 0.03) {
  validate_swaption_vol_cube(cube);
  if (!(mean_reversion >= 0.0)) {
    throw std::invalid_argument("Hull-White mean reversion must be non-negative");
  }

  constexpr double vol_to_sigma_scale = 0.25;
  double total = 0.0;
  for (const SwaptionVolQuote& quote : cube.quotes) {
    total += quote.normal_vol;
  }
  return vol_to_sigma_scale * total /
         static_cast<double>(cube.quotes.size());
}

inline std::vector<double> hull_white_sigma_vol_quote_jacobian_fd(
    const SwaptionVolCube& cube,
    double bump_size = 1.0e-6) {
  validate_swaption_vol_cube(cube);
  if (!(bump_size > 0.0)) {
    throw std::invalid_argument("vol calibration Jacobian bump must be positive");
  }

  const double base_sigma = calibrate_hull_white_sigma_to_normal_vols(cube);
  (void)base_sigma;
  std::vector<double> jacobian(cube.quotes.size(), 0.0);
  for (std::size_t quote = 0; quote < cube.quotes.size(); ++quote) {
    SwaptionVolCube up = cube;
    SwaptionVolCube down = cube;
    up.quotes[quote].normal_vol += bump_size;
    down.quotes[quote].normal_vol =
        std::max(0.0, down.quotes[quote].normal_vol - bump_size);
    const double width =
        up.quotes[quote].normal_vol - down.quotes[quote].normal_vol;
    jacobian[quote] =
        (calibrate_hull_white_sigma_to_normal_vols(up) -
         calibrate_hull_white_sigma_to_normal_vols(down)) /
        width;
  }
  return jacobian;
}

inline HullWhiteSingleSigmaCalibration calibrate_hull_white_single_sigma(
    const SwaptionVolCube& cube,
    double mean_reversion = 0.03) {
  HullWhiteSingleSigmaCalibration calibration;
  calibration.mean_reversion = mean_reversion;
  calibration.sigma =
      calibrate_hull_white_sigma_to_normal_vols(cube, mean_reversion);
  calibration.sigma_vol_quote_jacobian =
      hull_white_sigma_vol_quote_jacobian_fd(cube);
  return calibration;
}

}  // namespace rates
