#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "rates/curves/quote_curve.hpp"
#include "rates/models/hull_white_vol_calibration.hpp"
#include "rates/models/short_rate_model.hpp"

namespace rates {

using ParSwapMarketQuotes = ParSwapQuoteCurveDefinition;

struct ShiftedBlackSwaptionCube {
  std::vector<double> expiries;
  std::vector<double> tenors;
  std::vector<double> strikes;
  std::vector<double> vols;
  double shift = 0.0;
};

struct CreditSpreadInputs {
  double counterparty_spread = 0.0100;
  double own_spread = 0.0075;
  double counterparty_recovery = 0.40;
  double own_recovery = 0.40;
};

struct MarketScenario {
  ParSwapMarketQuotes curve_quotes;
  ShiftedBlackSwaptionCube swaption_cube;
  CreditSpreadInputs credit;
};

struct HullWhiteOneFactorTermVolModel {
  double mean_reversion = 0.03;
  std::vector<double> sigma_expiries;
  std::vector<double> sigma_buckets;
  double deterministic_shift = 0.0;
};

struct MarketCalibrationResult {
  CurveDefinition curve;
  std::vector<double> zero_rate_quote_jacobian;
  HullWhiteOneFactorTermVolModel hull_white;
  ShortRateModel path_model;
  std::vector<double> path_sigma_vol_quote_jacobian;
};

inline void validate_swaption_cube(const ShiftedBlackSwaptionCube& cube) {
  if (cube.expiries.empty() || cube.tenors.empty()) {
    throw std::invalid_argument("swaption cube requires expiries and tenors");
  }
  const std::size_t quotes = cube.expiries.size() * cube.tenors.size();
  if (cube.strikes.size() != quotes || cube.vols.size() != quotes) {
    throw std::invalid_argument("swaption cube size mismatch");
  }
  for (std::size_t i = 1; i < cube.expiries.size(); ++i) {
    if (!(cube.expiries[i] > cube.expiries[i - 1])) {
      throw std::invalid_argument("swaption expiries must increase");
    }
  }
  for (std::size_t i = 1; i < cube.tenors.size(); ++i) {
    if (!(cube.tenors[i] > cube.tenors[i - 1])) {
      throw std::invalid_argument("swaption tenors must increase");
    }
  }
  for (double vol : cube.vols) {
    if (!(vol >= 0.0) || !std::isfinite(vol)) {
      throw std::invalid_argument("swaption vols must be non-negative");
    }
  }
}

inline std::size_t cube_index(const ShiftedBlackSwaptionCube& cube,
                              std::size_t expiry,
                              std::size_t tenor) {
  return expiry * cube.tenors.size() + tenor;
}

inline SwaptionVolCube swaption_vol_cube_from_market_cube(
    const ShiftedBlackSwaptionCube& cube) {
  validate_swaption_cube(cube);
  SwaptionVolCube vol_cube;
  vol_cube.quotes.reserve(cube.vols.size());
  for (std::size_t expiry = 0; expiry < cube.expiries.size(); ++expiry) {
    for (std::size_t tenor = 0; tenor < cube.tenors.size(); ++tenor) {
      const std::size_t index = cube_index(cube, expiry, tenor);
      vol_cube.quotes.push_back(
          SwaptionVolQuote{cube.expiries[expiry], cube.tenors[tenor],
                           cube.vols[index]});
    }
  }
  return vol_cube;
}

inline double normal_cdf(double x) {
  return 0.5 * std::erfc(-x / std::sqrt(2.0));
}

inline double shifted_black_call_price(double forward,
                                       double strike,
                                       double expiry,
                                       double annuity,
                                       double vol,
                                       double shift) {
  if (expiry <= 0.0 || annuity <= 0.0) {
    return std::max(forward - strike, 0.0) * annuity;
  }
  const double f = forward + shift;
  const double k = strike + shift;
  if (f <= 0.0 || k <= 0.0) {
    throw std::invalid_argument("shifted Black requires positive shifted rates");
  }
  if (vol <= 0.0) {
    return annuity * std::max(f - k, 0.0);
  }
  const double std_dev = vol * std::sqrt(expiry);
  const double d1 = std::log(f / k) / std_dev + 0.5 * std_dev;
  const double d2 = d1 - std_dev;
  return annuity * (f * normal_cdf(d1) - k * normal_cdf(d2));
}

inline double swap_annuity(const CurveDefinition& curve,
                           double start,
                           double tenor,
                           double pay_interval = 1.0) {
  double annuity = 0.0;
  double previous = start;
  const ZeroCurve<double> zero_curve = make_zero_curve(curve);
  for (double t = start + pay_interval;
       t < start + tenor + 1.0e-12; t += pay_interval) {
    const double payment = t > start + tenor ? start + tenor : t;
    const double accrual = payment - previous;
    const double zero = zero_curve.zero_rate(payment);
    annuity += accrual * std::exp(-zero * payment);
    previous = payment;
  }
  return annuity;
}

inline double forward_swap_rate(const CurveDefinition& curve,
                                double start,
                                double tenor,
                                double pay_interval = 1.0) {
  const ZeroCurve<double> zero_curve = make_zero_curve(curve);
  const double annuity = swap_annuity(curve, start, tenor, pay_interval);
  if (annuity <= 0.0) {
    throw std::invalid_argument("invalid swap annuity");
  }
  const double start_df = zero_curve.discount(start);
  const double maturity_df = zero_curve.discount(start + tenor);
  return (start_df - maturity_df) / annuity;
}

inline HullWhiteOneFactorTermVolModel calibrate_hull_white_term_vol(
    const CurveDefinition& curve,
    const ShiftedBlackSwaptionCube& cube,
    double mean_reversion = 0.03) {
  validate_curve_definition(curve);
  validate_swaption_cube(cube);

  HullWhiteOneFactorTermVolModel model;
  model.mean_reversion = mean_reversion;
  model.sigma_expiries = cube.expiries;
  model.sigma_buckets.resize(cube.expiries.size(), 0.0);
  model.deterministic_shift = curve.zero_rates.front();

  constexpr double vol_to_sigma_scale = 0.25;
  for (std::size_t expiry = 0; expiry < cube.expiries.size(); ++expiry) {
    double total = 0.0;
    for (std::size_t tenor = 0; tenor < cube.tenors.size(); ++tenor) {
      const std::size_t index = cube_index(cube, expiry, tenor);
      const double forward =
          forward_swap_rate(curve, cube.expiries[expiry], cube.tenors[tenor]);
      (void)shifted_black_call_price(forward, cube.strikes[index],
                                     cube.expiries[expiry],
                                     swap_annuity(curve, cube.expiries[expiry],
                                                  cube.tenors[tenor]),
                                     cube.vols[index], cube.shift);
      total += cube.vols[index];
    }
    model.sigma_buckets[expiry] =
        vol_to_sigma_scale * total / static_cast<double>(cube.tenors.size());
  }
  return model;
}

inline ShortRateModel path_model_from_term_vol(
    const HullWhiteOneFactorTermVolModel& model,
    std::size_t steps_per_year = 12) {
  const double sum = std::accumulate(model.sigma_buckets.begin(),
                                     model.sigma_buckets.end(), 0.0);
  const double sigma = model.sigma_buckets.empty()
                           ? 0.0
                           : sum / static_cast<double>(model.sigma_buckets.size());
  return ShortRateModel{sigma, model.mean_reversion, steps_per_year};
}

inline std::vector<double> path_sigma_vol_quote_jacobian(
    const ShiftedBlackSwaptionCube& cube) {
  return hull_white_sigma_vol_quote_jacobian_fd(
      swaption_vol_cube_from_market_cube(cube));
}

inline MarketCalibrationResult calibrate_market_scenario(
    const MarketScenario& scenario,
    std::size_t steps_per_year = 12) {
  MarketCalibrationResult result;
  result.curve = bootstrap_zero_curve_from_par_swap_quotes(
      scenario.curve_quotes);
  result.zero_rate_quote_jacobian =
      zero_rate_quote_jacobian_fd(scenario.curve_quotes);
  result.hull_white =
      calibrate_hull_white_term_vol(result.curve, scenario.swaption_cube);
  result.path_model =
      path_model_from_term_vol(result.hull_white, steps_per_year);
  result.path_sigma_vol_quote_jacobian =
      path_sigma_vol_quote_jacobian(scenario.swaption_cube);
  return result;
}

}  // namespace rates
