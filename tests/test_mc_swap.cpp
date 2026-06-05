#include <cmath>
#include <cstddef>
#include <vector>

#include "rates/engines/dynamic_aad/path_runner.hpp"
#include "rates/curves/curve.hpp"
#include "rates/pricing/pathwise_swap.hpp"
#include "rates/models/short_rate_model.hpp"
#include "rates/instruments/swap.hpp"
#include "tests/test_util.hpp"

namespace {

double deterministic_swap_pv(const rates::ZeroCurve<double>& curve,
                             const rates::FixedFloatSwap& swap) {
  const rates::SwapSchedule schedule = rates::make_swap_schedule(swap);
  double fixed_leg = 0.0;
  for (std::size_t i = 0; i < schedule.payment_times.size(); ++i) {
    fixed_leg += swap.notional * swap.fixed_rate * schedule.accruals[i] *
                 curve.discount(schedule.payment_times[i]);
  }
  const double floating_leg =
      swap.notional * (1.0 - curve.discount(swap.maturity));
  return swap.receive_float ? floating_leg - fixed_leg : fixed_leg - floating_leg;
}

}  // namespace

void test_deterministic_swap_pv() {
  announce_test("deterministic swap PV sanity");

  const rates::CurveDefinition definition = rates::make_flat_curve(5.0, 5, 0.05);
  const rates::ZeroCurve<double> curve = rates::make_zero_curve(definition);
  const rates::FixedFloatSwap swap{1.0, 0.04, 5.0, 1.0, true};
  const rates::ShortRateModel model{0.0, 0.0, 12};
  std::vector<double> normals(model.step_count(swap.maturity), 0.0);

  const double pathwise = rates::pathwise_swap_pv(curve, swap, model, normals);
  const double direct = deterministic_swap_pv(curve, swap);
  REQUIRE_NEAR(pathwise, direct, 1.0e-13);
}

void test_mc_reproducibility() {
  announce_test("Monte Carlo reproducibility");

  const rates::CurveDefinition curve = rates::make_upward_curve(5.0, 8, 0.025, 0.042);
  const rates::FixedFloatSwap swap{1.0, 0.036, 5.0, 1.0, true};
  const rates::ShortRateModel model{0.012, 0.04, 12};
  const mc::McRunConfig config{512, 1729, 5, 512};

  const mc::McResult first = mc::price_aad_mc(curve, swap, model, config);
  const mc::McResult second = mc::price_aad_mc(curve, swap, model, config);
  REQUIRE_NEAR(first.price, second.price, 0.0);
  REQUIRE_TRUE(first.gradients.size() == second.gradients.size());
  for (std::size_t i = 0; i < first.gradients.size(); ++i) {
    REQUIRE_NEAR(first.gradients[i], second.gradients[i], 0.0);
  }
}

void test_pathwise_aggregation_consistency() {
  announce_test("pathwise aggregation consistency");

  const rates::CurveDefinition curve = rates::make_upward_curve(5.0, 8, 0.025, 0.042);
  const rates::FixedFloatSwap swap{1.0, 0.036, 5.0, 1.0, true};
  const rates::ShortRateModel model{0.012, 0.04, 12};
  const mc::McRunConfig config{384, 99, 0, 512};

  const mc::McResult passive = mc::price_only_mc(curve, swap, model, config);
  const mc::McResult aad_primal_only = mc::price_aad_mc(curve, swap, model, config);
  REQUIRE_NEAR(aad_primal_only.price, passive.price, 1.0e-14);
  REQUIRE_TRUE(aad_primal_only.gradients.empty());
}

