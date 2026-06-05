#include <vector>

#include "aad/context.hpp"
#include "rates/curves/curve.hpp"
#include "rates/pricing/pathwise_swap.hpp"
#include "rates/models/short_rate_model.hpp"
#include "rates/instruments/swap.hpp"
#include "tests/test_util.hpp"

void test_active_passive_consistency() {
  announce_test("active/passive primal consistency");

  const rates::CurveDefinition definition = rates::make_upward_curve(5.0, 5, 0.025, 0.04);
  const rates::FixedFloatSwap swap{1.0, 0.035, 5.0, 1.0, true};
  const rates::ShortRateModel model{0.01, 0.05, 12};
  std::vector<double> normals(model.step_count(swap.maturity), 0.2);

  const rates::ZeroCurve<double> passive_curve = rates::make_zero_curve(definition);
  const double passive = rates::pathwise_swap_pv(passive_curve, swap, model, normals);

  aad::Context context;
  std::vector<aad::Active> active_rates;
  active_rates.reserve(definition.zero_rates.size());
  for (double rate : definition.zero_rates) {
    active_rates.push_back(context.variable(rate));
  }
  const rates::ZeroCurve<aad::Active> active_curve(definition.times, active_rates);
  const aad::Active active = rates::pathwise_swap_pv(active_curve, swap, model, normals);

  REQUIRE_NEAR(active.value(), passive, 1.0e-14);
}

