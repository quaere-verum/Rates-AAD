#include <cmath>
#include <cstddef>
#include <vector>

#include "rates/benchmarks/synthetic_market.hpp"
#include "rates/models/hull_white_calibration.hpp"
#include "rates/models/hull_white_vol_calibration.hpp"
#include "tests/test_util.hpp"

void test_shifted_black_price_monotone_in_vol() {
  announce_test("shifted Black price is monotone in vol");

  const double low = rates::shifted_black_call_price(
      0.032, 0.030, 5.0, 4.2, 0.10, 0.0);
  const double high = rates::shifted_black_call_price(
      0.032, 0.030, 5.0, 4.2, 0.30, 0.0);
  REQUIRE_TRUE(high > low);

  const double shifted = rates::shifted_black_call_price(
      -0.002, 0.000, 2.0, 3.0, 0.20, 0.01);
  REQUIRE_TRUE(std::isfinite(shifted));
  REQUIRE_TRUE(shifted >= 0.0);
}

void test_market_calibration_recovers_synthetic_sigma_buckets() {
  announce_test("market calibration recovers synthetic sigma buckets");

  rates::MarketScenario scenario =
      rates::make_synthetic_market_scenario(12, 30.0);
  for (std::size_t expiry = 0; expiry < scenario.swaption_cube.expiries.size();
       ++expiry) {
    for (std::size_t tenor = 0; tenor < scenario.swaption_cube.tenors.size();
         ++tenor) {
      scenario.swaption_cube.vols[rates::cube_index(
          scenario.swaption_cube, expiry, tenor)] =
          0.16 + 0.02 * static_cast<double>(expiry);
    }
  }

  const rates::MarketCalibrationResult calibration =
      rates::calibrate_market_scenario(scenario);
  for (std::size_t expiry = 0; expiry < scenario.swaption_cube.expiries.size();
       ++expiry) {
    const double expected =
        0.25 * (0.16 + 0.02 * static_cast<double>(expiry));
    REQUIRE_NEAR(calibration.hull_white.sigma_buckets[expiry], expected,
                 1.0e-15);
  }
}

void test_market_sigma_vol_quote_jacobian_predicts_bucket_average() {
  announce_test("market sigma-vol quote Jacobian predicts bucket average");

  const rates::MarketScenario scenario =
      rates::make_synthetic_market_scenario(10, 30.0);
  const rates::MarketCalibrationResult base =
      rates::calibrate_market_scenario(scenario);

  rates::MarketScenario bumped = scenario;
  const double bump = 1.0e-4;
  bumped.swaption_cube.vols[0] += bump;
  const rates::MarketCalibrationResult up =
      rates::calibrate_market_scenario(bumped);

  const double predicted =
      base.path_sigma_vol_quote_jacobian[0] * bump;
  REQUIRE_NEAR(up.path_model.sigma - base.path_model.sigma, predicted,
               1.0e-15);
}

void test_hull_white_single_sigma_vol_cube_jacobian_matches_bump() {
  announce_test("Hull-White single sigma vol cube Jacobian matches bump");

  const rates::SwaptionVolCube cube{{{1.0, 5.0, 0.18},
                                     {2.0, 5.0, 0.19},
                                     {5.0, 10.0, 0.21}}};
  const rates::HullWhiteSingleSigmaCalibration calibration =
      rates::calibrate_hull_white_single_sigma(cube);
  REQUIRE_TRUE(calibration.sigma > 0.0);
  REQUIRE_TRUE(calibration.sigma_vol_quote_jacobian.size() ==
               cube.quotes.size());

  const double bump = 1.0e-5;
  rates::SwaptionVolCube bumped = cube;
  bumped.quotes[1].normal_vol += bump;
  const double bumped_sigma =
      rates::calibrate_hull_white_sigma_to_normal_vols(bumped);
  REQUIRE_NEAR(bumped_sigma - calibration.sigma,
               calibration.sigma_vol_quote_jacobian[1] * bump, 1.0e-14);
}

void test_zero_vol_market_path_model_has_zero_path_sigma() {
  announce_test("zero-vol Hull-White path model has zero sigma");

  rates::MarketScenario scenario =
      rates::make_synthetic_market_scenario(8, 30.0);
  for (double& vol : scenario.swaption_cube.vols) {
    vol = 0.0;
  }
  const rates::MarketCalibrationResult calibration =
      rates::calibrate_market_scenario(scenario);
  REQUIRE_NEAR(calibration.path_model.sigma, 0.0, 0.0);
}
