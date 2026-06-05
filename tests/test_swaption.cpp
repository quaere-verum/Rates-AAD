#include "rates/curves/curve.hpp"
#include "rates/models/short_rate_model.hpp"
#include "rates/instruments/swap.hpp"
#include "rates/engines/dynamic_aad/swaption.hpp"
#include "tests/test_util.hpp"

void test_european_swaption_fixed_topology_matches_fastactive() {
  announce_test("European swaption fixed topology matches FastActive");

  const rates::CurveDefinition curve =
      rates::make_upward_curve(10.0, 10, 0.025, 0.0475);
  const rates::FixedFloatSwap underlying{1.0, 0.038, 10.0, 1.0, true};
  const rates::EuropeanSwaption swaption{underlying, 5.0};
  const rates::ShortRateModel model{0.012, 0.04, 12};
  const mc::McRunConfig config{1024, 20260510, 10, 768};
  const rates::PreparedEuropeanSwaptionMcWorkload workload(
      curve, swaption, model, config.active_inputs, config.tape_reserve_nodes);

  const mc::McResult fixed =
      rates::fixed_swaption_aad_parallel(workload, config, 3);
  const mc::McResult fastactive =
      rates::fastactive_swaption_aad_parallel(workload, config, 3);

  REQUIRE_TRUE(fixed.price > 0.0);
  REQUIRE_NEAR(fixed.price, fastactive.price, 1.0e-13);
  REQUIRE_TRUE(fixed.gradients.size() == fastactive.gradients.size());
  for (std::size_t i = 0; i < fixed.gradients.size(); ++i) {
    REQUIRE_NEAR(fixed.gradients[i], fastactive.gradients[i], 1.0e-12);
  }
  REQUIRE_NEAR(fixed.average_tape_nodes, 0.0, 0.0);
}
