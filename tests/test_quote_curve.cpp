#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "aad/context.hpp"
#include "rates/curves/ibor_bootstrap.hpp"
#include "rates/curves/multi_curve.hpp"
#include "rates/curves/ois_bootstrap.hpp"
#include "rates/curves/quote_curve.hpp"
#include "rates/engines/dynamic_aad/path_runner.hpp"
#include "rates/instruments/swap.hpp"
#include "rates/models/short_rate_model.hpp"
#include "rates/pricing/pathwise_swap.hpp"
#include "tests/test_util.hpp"

void test_par_swap_quote_bootstrap_round_trip() {
  announce_test("par swap quote bootstrap round trip");

  const rates::CurveDefinition input =
      rates::make_upward_curve(10.0, 10, 0.025, 0.045);
  const rates::ParSwapQuoteCurveDefinition quotes =
      rates::par_swap_quotes_from_zero_curve(input);
  const rates::CurveDefinition bootstrapped =
      rates::bootstrap_zero_curve_from_par_swap_quotes(quotes);

  REQUIRE_TRUE(input.zero_rates.size() == bootstrapped.zero_rates.size());
  for (std::size_t i = 0; i < input.zero_rates.size(); ++i) {
    REQUIRE_NEAR(input.zero_rates[i], bootstrapped.zero_rates[i], 1.0e-13);
  }
}

void test_quote_gradient_mapping_matches_bump_and_recalibrate() {
  announce_test("quote gradient mapping matches bump-and-recalibrate");

  const rates::CurveDefinition base_zero_curve =
      rates::make_upward_curve(5.0, 5, 0.025, 0.041);
  const rates::ParSwapQuoteCurveDefinition quotes =
      rates::par_swap_quotes_from_zero_curve(base_zero_curve);
  const rates::CurveDefinition calibrated_curve =
      rates::bootstrap_zero_curve_from_par_swap_quotes(quotes);

  const rates::FixedFloatSwap swap{1.0, 0.036, 5.0, 1.0, true};
  const rates::ShortRateModel model{0.012, 0.04, 12};
  const mc::McRunConfig config{512, 20260510, quotes.par_rates.size(), 512};
  const rates::PreparedSwapMcWorkload workload =
      mc::prepare_swap_mc_workload(calibrated_curve, swap, model, config);

  mc::SobolNormalRng aad_rng;
  mc::AadThreadWorkspace aad_workspace(workload);
  const mc::McResult zero_risk =
      mc::price_aad_mc_range(workload, config, 0, config.paths,
                             aad_workspace, aad_rng);

  const std::vector<double> quote_jacobian =
      rates::zero_rate_quote_jacobian_fd(quotes);
  const std::vector<double> mapped_quote_risk =
      rates::map_zero_rate_gradients_to_quote_gradients(
          zero_risk.gradients, quote_jacobian, quotes.par_rates.size());

  std::vector<double> bumped_quote_risk(quotes.par_rates.size(), 0.0);
  constexpr double bump = 1.0e-5;
  for (std::size_t quote = 0; quote < quotes.par_rates.size(); ++quote) {
    rates::ParSwapQuoteCurveDefinition up = quotes;
    rates::ParSwapQuoteCurveDefinition down = quotes;
    up.par_rates[quote] += bump;
    down.par_rates[quote] -= bump;

    const rates::PreparedSwapMcWorkload up_workload =
        mc::prepare_swap_mc_workload(
            rates::bootstrap_zero_curve_from_par_swap_quotes(up),
            swap, model, config);
    const rates::PreparedSwapMcWorkload down_workload =
        mc::prepare_swap_mc_workload(
            rates::bootstrap_zero_curve_from_par_swap_quotes(down),
            swap, model, config);

    mc::SobolNormalRng up_rng;
    mc::SobolNormalRng down_rng;
    mc::PassiveThreadWorkspace up_workspace(up_workload);
    mc::PassiveThreadWorkspace down_workspace(down_workload);
    const double up_price =
        mc::price_only_mc_range(up_workload, config, 0, config.paths,
                                up_workspace, up_rng)
            .price;
    const double down_price =
        mc::price_only_mc_range(down_workload, config, 0, config.paths,
                                down_workspace, down_rng)
            .price;
    bumped_quote_risk[quote] = (up_price - down_price) / (2.0 * bump);
  }

  REQUIRE_TRUE(mapped_quote_risk.size() == bumped_quote_risk.size());
  for (std::size_t i = 0; i < mapped_quote_risk.size(); ++i) {
    REQUIRE_NEAR(mapped_quote_risk[i], bumped_quote_risk[i], 5.0e-5);
  }
}

void test_simplified_multi_curve_bootstrap_and_pathwise_projection() {
  announce_test("simplified multi-curve bootstrap and projection pricing");

  const rates::OisQuoteInputs ois_quotes{
      {1.0, 2.0, 3.0, 4.0, 5.0},
      {0.0200, 0.0210, 0.0220, 0.0230, 0.0240}};
  const rates::IborSwapQuoteInputs projection_3m_quotes{
      {1.0, 2.0, 3.0, 4.0, 5.0},
      {0.0310, 0.0320, 0.0330, 0.0340, 0.0350},
      0.25};
  const rates::IborSwapQuoteInputs projection_6m_quotes{
      {1.0, 2.0, 3.0, 4.0, 5.0},
      {0.0340, 0.0350, 0.0360, 0.0370, 0.0380},
      0.50};
  const rates::MultiCurveDefinition bootstrapped{
      rates::bootstrap_ois_curve(ois_quotes),
      rates::bootstrap_ibor_projection_curve(projection_3m_quotes),
      rates::bootstrap_ibor_projection_curve(projection_6m_quotes)};
  rates::validate_multi_curve_definition(bootstrapped);
  REQUIRE_TRUE(bootstrapped.discount_curve.times.size() ==
               ois_quotes.maturities.size());
  REQUIRE_TRUE(bootstrapped.projection_curve_3m.zero_rates ==
               projection_3m_quotes.fixed_rates);
  REQUIRE_TRUE(std::string(rates::simplified_multi_curve_bootstrap_label()) ==
               "simplified multi-curve quote bootstrap");

  const rates::CurveDefinition discount_definition =
      rates::make_flat_curve(5.0, 5, 0.0200);
  const rates::CurveDefinition projection_definition =
      rates::make_flat_curve(5.0, 5, 0.0350);
  const rates::ZeroCurve<double> discount_curve =
      rates::make_zero_curve(discount_definition);
  const rates::ZeroCurve<double> projection_curve =
      rates::make_zero_curve(projection_definition);
  const rates::FixedFloatSwap swap{
      1.0, 0.0300, 5.0, 1.0, true,
      static_cast<std::uint32_t>(rates::CurveId::Discount),
      static_cast<std::uint32_t>(rates::CurveId::Projection3M),
      0.25};
  const rates::ShortRateModel model{0.01, 0.0, 12};
  const std::vector<double> normals(model.step_count(swap.maturity), 0.0);

  const double single_curve_pv =
      rates::pathwise_swap_pv(discount_curve, swap, model, normals);
  const double same_curve_multi_pv = rates::pathwise_swap_pv_multi_curve(
      discount_curve, discount_curve, swap, model, normals);
  const double multi_curve_pv = rates::pathwise_swap_pv_multi_curve(
      discount_curve, projection_curve, swap, model, normals);
  REQUIRE_NEAR(same_curve_multi_pv, single_curve_pv, 1.0e-13);
  REQUIRE_TRUE(std::fabs(multi_curve_pv - single_curve_pv) > 1.0e-3);

  aad::Context context;
  std::vector<aad::Active> active_projection_rates;
  active_projection_rates.reserve(projection_definition.zero_rates.size());
  for (double rate : projection_definition.zero_rates) {
    active_projection_rates.push_back(context.variable(rate));
  }
  const rates::ZeroCurve<aad::Active> active_projection_curve(
      projection_definition.times, active_projection_rates);
  const aad::Active active_pv = rates::pathwise_swap_pv_multi_curve(
      discount_curve, active_projection_curve, swap, model, normals);
  context.mark_output_and_reverse(active_pv);
  REQUIRE_NEAR(active_pv.value(), multi_curve_pv, 1.0e-13);
  REQUIRE_TRUE(std::fabs(context.derivative(active_projection_rates.front())) >
               1.0e-4);
}
