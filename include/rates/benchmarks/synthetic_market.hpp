#pragma once

#include <cstddef>

#include "rates/curves/curve.hpp"
#include "rates/curves/quote_curve.hpp"
#include "rates/models/hull_white_calibration.hpp"

namespace rates {

inline MarketScenario make_synthetic_market_scenario(std::size_t curve_nodes,
                                                     double maturity = 30.0) {
  MarketScenario scenario;
  const CurveDefinition zero_curve =
      make_upward_curve(maturity, curve_nodes, 0.023, 0.049);
  scenario.curve_quotes = par_swap_quotes_from_zero_curve(zero_curve);
  scenario.swaption_cube.expiries = {1.0, 2.0, 5.0, 10.0};
  scenario.swaption_cube.tenors = {5.0, 10.0, 20.0};
  scenario.swaption_cube.shift = 0.0;
  const std::size_t quotes = scenario.swaption_cube.expiries.size() *
                             scenario.swaption_cube.tenors.size();
  scenario.swaption_cube.strikes.resize(quotes);
  scenario.swaption_cube.vols.resize(quotes);
  const CurveDefinition curve =
      bootstrap_zero_curve_from_par_swap_quotes(scenario.curve_quotes);
  for (std::size_t expiry = 0; expiry < scenario.swaption_cube.expiries.size();
       ++expiry) {
    for (std::size_t tenor = 0; tenor < scenario.swaption_cube.tenors.size();
         ++tenor) {
      const std::size_t index =
          cube_index(scenario.swaption_cube, expiry, tenor);
      scenario.swaption_cube.strikes[index] =
          forward_swap_rate(curve, scenario.swaption_cube.expiries[expiry],
                            scenario.swaption_cube.tenors[tenor]);
      scenario.swaption_cube.vols[index] =
          0.18 + 0.015 * static_cast<double>(expiry) +
          0.005 * static_cast<double>(tenor);
    }
  }
  scenario.credit = CreditSpreadInputs{};
  return scenario;
}

}  // namespace rates
