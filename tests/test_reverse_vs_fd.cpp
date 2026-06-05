#include <algorithm>
#include <cmath>

#include "rates/engines/dynamic_aad/path_runner.hpp"
#include "rates/curves/curve.hpp"
#include "rates/models/short_rate_model.hpp"
#include "rates/instruments/swap.hpp"
#include "tests/test_util.hpp"

void test_aad_vs_finite_difference() {
  announce_test("AAD vs finite-difference Greeks");

  const rates::CurveDefinition curve = rates::make_upward_curve(5.0, 6, 0.024, 0.041);
  const rates::FixedFloatSwap swap{1.0, 0.035, 5.0, 1.0, true};
  const rates::ShortRateModel model{0.011, 0.03, 12};
  const mc::McRunConfig config{768, 1234567, 6, 512};

  const mc::McResult aad = mc::price_aad_mc(curve, swap, model, config);
  const mc::McResult fd = mc::bump_and_revalue_mc(curve, swap, model, config, 1.0e-5);

  REQUIRE_NEAR(aad.price, fd.price, 1.0e-14);
  REQUIRE_TRUE(aad.gradients.size() == fd.gradients.size());
  for (std::size_t i = 0; i < aad.gradients.size(); ++i) {
    REQUIRE_NEAR(aad.gradients[i], fd.gradients[i], 2.0e-5);
  }
}

