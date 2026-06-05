#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

#include "aad/context.hpp"
#include "rates/engines/compiled/compiled_portfolio.hpp"
#include "rates/engines/compiled/compiled_xva_exposure.hpp"
#include "rates/engines/compiled/compiled_xva_plan.hpp"
#include "rates/xva/csa_exposure.hpp"
#include "rates/xva/xva_valuation.hpp"
#include "tests/test_util.hpp"

namespace {

rates::PiecewiseFlatHazardCreditCurve flat_curve(double hazard,
                                                 double recovery) {
  return rates::piecewise_from_flat_hazard(
      rates::FlatHazardCreditCurve{hazard, recovery});
}

struct CsaProfile {
  std::vector<double> epe;
  std::vector<double> ene;
};

CsaProfile csa_profile(const std::vector<double>& raw,
                       const rates::CsaTerms& terms,
                       const std::vector<double>& times) {
  rates::XvaDefaultWeights weights;
  weights.cva_default_weights.assign(times.size(), 1.0);
  weights.dva_default_weights.assign(times.size(), 1.0);
  CsaProfile profile;
  profile.epe.assign(times.size(), 0.0);
  profile.ene.assign(times.size(), 0.0);
  std::vector<double> coeffs;
  rates::CsaExposurePathScratch scratch;
  double objective = 0.0;
  rates::apply_csa_exposure_path(terms, times, raw, weights, 1.0, 1.0,
                                 profile.epe, profile.ene, objective,
                                 coeffs, scratch);
  return profile;
}

double vector_linf(const std::vector<double>& values) {
  double result = 0.0;
  for (double value : values) {
    result = std::max(result, std::abs(value));
  }
  return result;
}

}  // namespace

void test_xva_bilateral_flat_weights_match_closed_form() {
  announce_test("xVA bilateral flat weights match closed form");

  const double lambda_c = 0.02;
  const double lambda_o = 0.015;
  const rates::XvaConfig config{
      std::vector<double>{1.0, 2.0},
      flat_curve(lambda_c, 0.40),
      flat_curve(lambda_o, 0.40),
      rates::XvaMode::BilateralFirstToDefault};

  const rates::XvaDefaultWeights weights =
      rates::make_xva_default_weights(config);
  const double lambda_sum = lambda_c + lambda_o;
  const double first_interval =
      lambda_c / lambda_sum * (1.0 - std::exp(-lambda_sum));
  const double second_interval =
      std::exp(-lambda_sum) * lambda_c / lambda_sum *
      (1.0 - std::exp(-lambda_sum));

  REQUIRE_NEAR(weights.cva_default_weights[0], first_interval, 1.0e-15);
  REQUIRE_NEAR(weights.cva_default_weights[1], second_interval, 1.0e-15);
  REQUIRE_NEAR(weights.dva_default_weights[0],
               lambda_o / lambda_sum * (1.0 - std::exp(-lambda_sum)),
               1.0e-15);
}

void test_xva_piecewise_weights_split_interval() {
  announce_test("xVA piecewise weights split interval exactly");

  const rates::PiecewiseFlatHazardCreditCurve counterparty{
      std::vector<double>{0.5, 2.0}, std::vector<double>{0.02, 0.04},
      0.40};
  const rates::PiecewiseFlatHazardCreditCurve own{
      std::vector<double>{2.0}, std::vector<double>{0.01}, 0.40};
  const rates::XvaConfig config{
      std::vector<double>{1.0}, counterparty, own,
      rates::XvaMode::BilateralFirstToDefault};
  const rates::XvaDefaultWeights weights =
      rates::make_xva_default_weights(config);

  const double first_sum = 0.03;
  const double second_sum = 0.05;
  const double first =
      0.02 / first_sum * (1.0 - std::exp(-first_sum * 0.5));
  const double second =
      std::exp(-first_sum * 0.5) * 0.04 / second_sum *
      (1.0 - std::exp(-second_sum * 0.5));
  REQUIRE_NEAR(weights.cva_default_weights[0], first + second, 1.0e-15);
}

void test_xva_zero_hazards_produce_zero_weights() {
  announce_test("xVA zero hazards produce zero weights");

  const rates::XvaConfig config{
      std::vector<double>{1.0, 2.0, 3.0},
      flat_curve(0.0, 0.40),
      flat_curve(0.0, 0.40),
      rates::XvaMode::BilateralFirstToDefault};
  const rates::XvaDefaultWeights weights =
      rates::make_xva_default_weights(config);

  for (std::size_t i = 0; i < config.exposure_times.size(); ++i) {
    REQUIRE_NEAR(weights.cva_default_weights[i], 0.0, 0.0);
    REQUIRE_NEAR(weights.dva_default_weights[i], 0.0, 0.0);
  }
}

void test_xva_unilateral_modes_ignore_other_hazard() {
  announce_test("xVA unilateral modes ignore other hazard");

  const rates::PiecewiseFlatHazardCreditCurve counterparty =
      flat_curve(0.02, 0.40);
  const rates::PiecewiseFlatHazardCreditCurve own_low = flat_curve(0.01, 0.40);
  const rates::PiecewiseFlatHazardCreditCurve own_high = flat_curve(0.20, 0.40);
  const rates::XvaConfig low{
      std::vector<double>{1.0}, counterparty, own_low,
      rates::XvaMode::UnilateralCva};
  const rates::XvaConfig high{
      std::vector<double>{1.0}, counterparty, own_high,
      rates::XvaMode::UnilateralCva};

  const rates::XvaDefaultWeights low_weights =
      rates::make_xva_default_weights(low);
  const rates::XvaDefaultWeights high_weights =
      rates::make_xva_default_weights(high);

  REQUIRE_NEAR(low_weights.cva_default_weights[0],
               high_weights.cva_default_weights[0], 0.0);
  REQUIRE_NEAR(low_weights.dva_default_weights[0], 0.0, 0.0);
  REQUIRE_NEAR(high_weights.dva_default_weights[0], 0.0, 0.0);
}

void test_xva_profile_values_keep_ene_positive() {
  announce_test("xVA profile values keep ENE positive");

  const rates::XvaConfig config{
      std::vector<double>{1.0},
      flat_curve(0.02, 0.40),
      flat_curve(0.03, 0.40),
      rates::XvaMode::BilateralFirstToDefault};
  const rates::XvaResult result =
      rates::value_xva_profile(config, std::vector<double>{2.0},
                               std::vector<double>{3.0});
  REQUIRE_TRUE(result.epe_profile[0] >= 0.0);
  REQUIRE_TRUE(result.ene_profile[0] >= 0.0);
  REQUIRE_TRUE(result.cva > 0.0);
  REQUIRE_TRUE(result.dva > 0.0);
  REQUIRE_NEAR(result.cva_minus_dva, result.cva - result.dva, 0.0);
}

void test_xva_bilateral_reduces_to_unilateral_when_other_hazard_zero() {
  announce_test("xVA bilateral reduces to unilateral with zero other hazard");

  const std::vector<double> times{1.0, 2.0};
  const auto counterparty = flat_curve(0.02, 0.40);
  const auto own_zero = flat_curve(0.0, 0.40);
  const rates::XvaConfig bilateral{
      times, counterparty, own_zero, rates::XvaMode::BilateralFirstToDefault};
  const rates::XvaConfig unilateral{
      times, counterparty, own_zero, rates::XvaMode::UnilateralCva};

  const rates::XvaResult bilateral_value =
      rates::value_xva_profile(bilateral, std::vector<double>{1.0, 2.0},
                               std::vector<double>{5.0, 6.0});
  const rates::XvaResult unilateral_value =
      rates::value_xva_profile(unilateral, std::vector<double>{1.0, 2.0},
                               std::vector<double>{5.0, 6.0});

  REQUIRE_NEAR(bilateral_value.cva, unilateral_value.cva, 1.0e-15);
  REQUIRE_NEAR(bilateral_value.dva, 0.0, 0.0);
}

void test_xva_netted_profiles_reduce_cva() {
  announce_test("xVA netted profiles reduce CVA");

  const rates::XvaConfig config{
      std::vector<double>{1.0},
      flat_curve(0.02, 0.40),
      flat_curve(0.00, 0.40),
      rates::XvaMode::UnilateralCva};
  const rates::XvaResult unnetted =
      rates::value_xva_profile(config, std::vector<double>{2.0},
                               std::vector<double>{0.0});
  const rates::XvaResult netted =
      rates::value_xva_profile(config, std::vector<double>{0.0},
                               std::vector<double>{0.0});

  REQUIRE_TRUE(unnetted.cva > 0.0);
  REQUIRE_NEAR(netted.cva, 0.0, 0.0);
  REQUIRE_TRUE(netted.cva < unnetted.cva);
}

void test_xva_discounted_exposure_rate_greek_matches_bump() {
  announce_test("xVA discounted exposure rate Greek matches bump");

  const double exposure_time = 2.0;
  const double zero_rate = 0.03;
  const rates::XvaConfig config{
      std::vector<double>{exposure_time},
      flat_curve(0.02, 0.40),
      flat_curve(0.00, 0.40),
      rates::XvaMode::UnilateralCva};

  aad::Context context(16);
  const aad::TapeMath math(context.tape());
  const aad::FastActive r = math.variable(zero_rate);
  const aad::FastActive discounted_exposure =
      math.exp(math.mul(-exposure_time, r));
  const rates::XvaDefaultWeights weights =
      rates::make_xva_default_weights(config);
  const double coeff =
      (1.0 - config.counterparty.recovery) * weights.cva_default_weights[0];
  const aad::FastActive objective = math.mul(coeff, discounted_exposure);
  context.mark_output_and_reverse_fresh(objective);
  const double aad_greek = context.derivative(r);

  const double bump = 1.0e-5;
  const auto bumped_value = [&](double r_value) {
    const double exposure = std::exp(-r_value * exposure_time);
    return rates::value_xva_profile(config, std::vector<double>{exposure},
                                    std::vector<double>{0.0})
        .cva_minus_dva;
  };
  const double fd =
      (bumped_value(zero_rate + bump) - bumped_value(zero_rate - bump)) /
      (2.0 * bump);
  REQUIRE_NEAR(aad_greek, fd, 1.0e-11);
}

void test_xva_flat_credit_spread_gradients_match_bumps() {
  announce_test("xVA flat credit spread gradients match bumps");

  const std::vector<double> times{1.0, 2.0, 3.0};
  const std::vector<double> epe{0.8, 1.1, 0.4};
  const std::vector<double> ene{0.2, 0.5, 0.9};
  const double counterparty_spread = 0.0100;
  const double own_spread = 0.0075;
  const double recovery = 0.40;
  const double bump = 1.0e-6;

  const rates::XvaCreditSpreadGradients gradients =
      rates::flat_credit_spread_gradients(
          times, epe, ene, counterparty_spread, own_spread, recovery, recovery,
          rates::XvaMode::BilateralFirstToDefault);

  const auto value = [&](double c_spread, double o_spread) {
    return rates::value_xva_profile_flat_credit(
               times, epe, ene, c_spread, o_spread, recovery, recovery,
               rates::XvaMode::BilateralFirstToDefault)
        .cva_minus_dva;
  };

  const double c_fd =
      (value(counterparty_spread + bump, own_spread) -
       value(counterparty_spread - bump, own_spread)) /
      (2.0 * bump);
  const double o_fd =
      (value(counterparty_spread, own_spread + bump) -
       value(counterparty_spread, own_spread - bump)) /
      (2.0 * bump);

  REQUIRE_NEAR(gradients.cva_minus_dva_counterparty_spread, c_fd, 1.0e-8);
  REQUIRE_NEAR(gradients.cva_minus_dva_own_spread, o_fd, 1.0e-8);
}

void test_xva_zero_flat_credit_spread_gradients_match_bumps() {
  announce_test("xVA zero flat credit spread gradients match bumps");

  const std::vector<double> times{1.0};
  const std::vector<double> epe{2.0};
  const std::vector<double> ene{3.0};
  const double recovery = 0.40;
  const double bump = 1.0e-6;

  const rates::XvaCreditSpreadGradients gradients =
      rates::flat_credit_spread_gradients(
          times, epe, ene, 0.0, 0.0, recovery, recovery,
          rates::XvaMode::BilateralFirstToDefault);

  const auto value = [&](double c_spread, double o_spread) {
    return rates::value_xva_profile_flat_credit(
               times, epe, ene, c_spread, o_spread, recovery, recovery,
               rates::XvaMode::BilateralFirstToDefault)
        .cva_minus_dva;
  };

  const double c_fd = (value(bump, 0.0) - value(0.0, 0.0)) / bump;
  const double o_fd = (value(0.0, bump) - value(0.0, 0.0)) / bump;
  REQUIRE_NEAR(gradients.cva_minus_dva_counterparty_spread, c_fd, 1.0e-5);
  REQUIRE_NEAR(gradients.cva_minus_dva_own_spread, o_fd, 1.0e-5);
}

void test_xva_piecewise_credit_spread_pillar_gradients_match_bumps() {
  announce_test("xVA piecewise credit spread pillar gradients match bumps");

  const std::vector<double> times{1.0, 2.0, 3.0, 5.0};
  const std::vector<double> epe{0.8, 1.1, 0.4, 0.2};
  const std::vector<double> ene{0.2, 0.5, 0.9, 0.7};
  rates::CreditSpreadCurveInputs credit;
  credit.pillar_times = {1.0, 3.0, 5.0};
  credit.counterparty_spreads = {0.0080, 0.0100, 0.0120};
  credit.own_spreads = {0.0060, 0.0075, 0.0090};
  credit.counterparty_recovery = 0.40;
  credit.own_recovery = 0.40;

  const rates::XvaResult result =
      rates::value_xva_profile_credit_spread_curve(
          times, epe, ene, credit, rates::XvaMode::BilateralFirstToDefault);

  REQUIRE_TRUE(result.credit_spread_pillar_gradients.pillar_times.size() ==
               credit.pillar_times.size());
  REQUIRE_TRUE(vector_linf(result.credit_spread_pillar_gradients
                               .cva_minus_dva_counterparty_spreads) > 0.0);
  REQUIRE_TRUE(vector_linf(result.credit_spread_pillar_gradients
                               .cva_minus_dva_own_spreads) > 0.0);

  const double bump = 1.0e-6;
  const auto value = [&](const rates::CreditSpreadCurveInputs& inputs) {
    return rates::value_xva_profile_credit_spread_curve(
               times, epe, ene, inputs,
               rates::XvaMode::BilateralFirstToDefault)
        .cva_minus_dva;
  };

  rates::CreditSpreadCurveInputs up = credit;
  rates::CreditSpreadCurveInputs down = credit;
  up.counterparty_spreads[1] += bump;
  down.counterparty_spreads[1] -= bump;
  const double c_fd = (value(up) - value(down)) / (2.0 * bump);
  REQUIRE_NEAR(result.credit_spread_pillar_gradients
                   .cva_minus_dva_counterparty_spreads[1],
               c_fd, 1.0e-10);

  up = credit;
  down = credit;
  up.own_spreads[1] += bump;
  down.own_spreads[1] -= bump;
  const double o_fd = (value(up) - value(down)) / (2.0 * bump);
  REQUIRE_NEAR(result.credit_spread_pillar_gradients
                   .cva_minus_dva_own_spreads[1],
               o_fd, 1.0e-10);
}

void test_xva_csa_config_size_rules() {
  announce_test("xVA CSA config size rules");

  rates::XvaConfig config{
      std::vector<double>{1.0},
      flat_curve(0.02, 0.40),
      flat_curve(0.01, 0.40),
      rates::XvaMode::BilateralFirstToDefault};

  rates::validate_csa_terms_for_netting_sets(config, 3);
  REQUIRE_TRUE(rates::csa_terms_for_netting_set(config, 2, 3).mode ==
               rates::CollateralizationMode::Uncollateralized);

  rates::CsaTerms shared;
  shared.mode = rates::CollateralizationMode::VariationMargin;
  shared.margin_call_convention = rates::MarginCallConvention::Symmetric;
  shared.counterparty_threshold = 1.0;
  config.csa_by_netting_set = {shared};
  rates::validate_csa_terms_for_netting_sets(config, 3);
  REQUIRE_TRUE(rates::csa_terms_for_netting_set(config, 2, 3)
                   .counterparty_threshold == 1.0);

  rates::CsaTerms own_posts = shared;
  own_posts.margin_call_convention =
      rates::MarginCallConvention::OwnPostsOnly;
  rates::CsaTerms vm_ia = shared;
  vm_ia.mode =
      rates::CollateralizationMode::VariationMarginWithIndependentAmount;
  vm_ia.counterparty_independent_amount = 0.25;
  config.csa_by_netting_set = {shared, own_posts, vm_ia};
  rates::validate_csa_terms_for_netting_sets(config, 3);
  REQUIRE_TRUE(rates::csa_terms_for_netting_set(config, 2, 3).mode ==
               rates::CollateralizationMode::VariationMarginWithIndependentAmount);

  config.csa_by_netting_set = {shared, own_posts};
  bool threw = false;
  try {
    rates::validate_csa_terms_for_netting_sets(config, 3);
  } catch (const std::invalid_argument& error) {
    threw = std::string(error.what()).find("csa_by_netting_set") !=
            std::string::npos;
  }
  REQUIRE_TRUE(threw);
}

void test_xva_csa_scalar_exposure_sign_conventions() {
  announce_test("xVA CSA scalar exposure sign conventions");

  const std::vector<double> times{1.0, 2.0};
  const std::vector<double> positive_raw{10.0, 20.0};
  const std::vector<double> negative_raw{-10.0, -20.0};

  const rates::CsaTerms uncollateralized =
      rates::uncollateralized_csa_terms();
  const CsaProfile uncollateralized_profile =
      csa_profile(positive_raw, uncollateralized, times);
  REQUIRE_NEAR(uncollateralized_profile.epe[0], 10.0, 0.0);
  REQUIRE_NEAR(uncollateralized_profile.epe[1], 20.0, 0.0);
  REQUIRE_NEAR(uncollateralized_profile.ene[0], 0.0, 0.0);

  rates::CsaTerms zero_threshold_vm;
  zero_threshold_vm.mode = rates::CollateralizationMode::VariationMargin;
  zero_threshold_vm.margin_call_convention =
      rates::MarginCallConvention::Symmetric;
  const CsaProfile vm_profile =
      csa_profile(positive_raw, zero_threshold_vm, times);
  REQUIRE_NEAR(vm_profile.epe[0], 0.0, 0.0);
  REQUIRE_NEAR(vm_profile.epe[1], 0.0, 0.0);

  rates::CsaTerms large_threshold_vm = zero_threshold_vm;
  large_threshold_vm.counterparty_threshold = 1.0e9;
  large_threshold_vm.own_threshold = 1.0e9;
  const CsaProfile large_threshold_profile =
      csa_profile(positive_raw, large_threshold_vm, times);
  REQUIRE_NEAR(large_threshold_profile.epe[0],
               uncollateralized_profile.epe[0], 0.0);
  REQUIRE_NEAR(large_threshold_profile.epe[1],
               uncollateralized_profile.epe[1], 0.0);

  rates::CsaTerms cpty_ia = large_threshold_vm;
  cpty_ia.mode =
      rates::CollateralizationMode::VariationMarginWithIndependentAmount;
  cpty_ia.counterparty_independent_amount = 3.0;
  cpty_ia.margin_period_of_risk_years = 10.0;
  const CsaProfile cpty_ia_profile =
      csa_profile(positive_raw, cpty_ia, times);
  REQUIRE_NEAR(cpty_ia_profile.epe[0], 7.0, 0.0);
  REQUIRE_NEAR(cpty_ia_profile.epe[1], 17.0, 0.0);

  rates::CsaTerms own_ia = large_threshold_vm;
  own_ia.mode =
      rates::CollateralizationMode::VariationMarginWithIndependentAmount;
  own_ia.own_independent_amount = 3.0;
  own_ia.margin_period_of_risk_years = 10.0;
  const CsaProfile own_ia_profile =
      csa_profile(negative_raw, own_ia, times);
  REQUIRE_TRUE(own_ia_profile.ene[0] < 10.0);
  REQUIRE_TRUE(own_ia_profile.ene[1] < 20.0);

  rates::CsaTerms lagged_vm = zero_threshold_vm;
  lagged_vm.margin_period_of_risk_years = 0.75;
  const CsaProfile lagged_profile =
      csa_profile(positive_raw, lagged_vm, times);
  REQUIRE_TRUE(lagged_profile.epe[1] > vm_profile.epe[1]);

  rates::CsaTerms counterparty_only = zero_threshold_vm;
  counterparty_only.margin_call_convention =
      rates::MarginCallConvention::CounterpartyPostsOnly;
  const CsaProfile counterparty_only_positive =
      csa_profile(positive_raw, counterparty_only, times);
  const CsaProfile counterparty_only_negative =
      csa_profile(negative_raw, counterparty_only, times);
  REQUIRE_NEAR(counterparty_only_positive.epe[0], 0.0, 0.0);
  REQUIRE_NEAR(counterparty_only_negative.ene[0], 10.0, 0.0);

  rates::CsaTerms own_only = zero_threshold_vm;
  own_only.margin_call_convention = rates::MarginCallConvention::OwnPostsOnly;
  const CsaProfile own_only_positive =
      csa_profile(positive_raw, own_only, times);
  const CsaProfile own_only_negative =
      csa_profile(negative_raw, own_only, times);
  REQUIRE_NEAR(own_only_positive.epe[0], 10.0, 0.0);
  REQUIRE_NEAR(own_only_negative.ene[0], 0.0, 0.0);
}

void test_compiled_xva_plan_runs_swap_portfolio() {
  announce_test("compiled xVA plan runs swap portfolio");

  const std::vector<double> exposure_times{1.0, 2.0, 3.0};
  const rates::CurveDefinition curve =
      rates::make_upward_curve(5.0, 6, 0.025, 0.035);
  const rates::ShortRateModel model{0.01, 0.0, 4};
  const std::vector<rates::FixedFloatSwap> swaps{
      rates::FixedFloatSwap{1.0, 0.030, 5.0, 1.0, false},
      rates::FixedFloatSwap{0.6, 0.027, 4.0, 1.0, true}};
  const std::vector<std::uint32_t> netting_sets{0, 0};

  const rates::CompiledRatesWorkload workload =
      rates::compile_swap_portfolio_workload(
          curve, swaps, netting_sets, model, 4, exposure_times);
  const rates::CompiledXvaPlan plan = rates::CompiledXvaPlan::compile(
      rates::XvaBookDefinition::from_workload(workload));

  REQUIRE_TRUE(plan.stats().workloads == 1);
  REQUIRE_TRUE(plan.stats().products == swaps.size());
  REQUIRE_TRUE(plan.stats().active_inputs == 4);

  const rates::XvaConfig config{
      exposure_times,
      flat_curve(0.02, 0.40),
      flat_curve(0.01, 0.40),
      rates::XvaMode::BilateralFirstToDefault};
  const rates::XvaRunOptions run_options{config, 256, 20260520, 2, true};
  const rates::XvaResult result = plan.run(run_options);

  REQUIRE_TRUE(result.epe_profile.size() == exposure_times.size());
  REQUIRE_TRUE(result.ene_profile.size() == exposure_times.size());
  REQUIRE_TRUE(result.gradients.size() == 4);
  REQUIRE_NEAR(result.cva_minus_dva, result.cva - result.dva, 1.0e-15);

  const auto bumped_value = [&](double bump) {
    rates::CurveDefinition bumped_curve = curve;
    bumped_curve.zero_rates[0] += bump;
    const rates::CompiledRatesWorkload bumped_workload =
        rates::compile_swap_portfolio_workload(
            bumped_curve, swaps, netting_sets, model, 4, exposure_times);
    const rates::CompiledXvaPlan bumped_plan =
        rates::CompiledXvaPlan::compile(
            rates::XvaBookDefinition::from_workload(bumped_workload));
    return bumped_plan.run(run_options).cva_minus_dva;
  };

  const double bump = 1.0e-5;
  const double fd = (bumped_value(bump) - bumped_value(-bump)) / (2.0 * bump);
  REQUIRE_NEAR(result.gradients[0], fd, 1.0e-8);

  rates::XvaRunOptions vm_options = run_options;
  rates::CsaTerms zero_threshold_vm;
  zero_threshold_vm.mode = rates::CollateralizationMode::VariationMargin;
  zero_threshold_vm.margin_call_convention =
      rates::MarginCallConvention::Symmetric;
  vm_options.config.csa_by_netting_set = {zero_threshold_vm};
  const rates::XvaResult vm_result = plan.run(vm_options);
  for (double epe : vm_result.epe_profile) {
    REQUIRE_NEAR(epe, 0.0, 1.0e-14);
  }
  for (double ene : vm_result.ene_profile) {
    REQUIRE_NEAR(ene, 0.0, 1.0e-14);
  }

  rates::XvaRunOptions high_threshold_options = run_options;
  rates::CsaTerms high_threshold_vm = zero_threshold_vm;
  high_threshold_vm.counterparty_threshold = 1.0e9;
  high_threshold_vm.own_threshold = 1.0e9;
  high_threshold_options.config.csa_by_netting_set = {high_threshold_vm};
  const rates::XvaResult high_threshold_result =
      plan.run(high_threshold_options);
  REQUIRE_NEAR(high_threshold_result.cva, result.cva, 0.0);
  REQUIRE_NEAR(high_threshold_result.dva, result.dva, 0.0);
}

void test_compiled_xva_plan_runs_compiled_exposure_book() {
  announce_test("compiled xVA plan runs compiled exposure book");

  const std::vector<double> exposure_times{1.0, 2.0};
  const rates::CurveDefinition curve =
      rates::make_upward_curve(4.0, 5, 0.025, 0.035);
  const rates::ShortRateModel model{0.01, 0.0, 4};
  const std::vector<rates::FixedFloatSwap> swaps{
      rates::FixedFloatSwap{1.0, 0.030, 3.0, 1.0, false}};
  const std::vector<std::uint32_t> netting_sets{0};
  const rates::CompiledRatesWorkload workload =
      rates::compile_swap_portfolio_workload(
          curve, swaps, netting_sets, model, 4, exposure_times);

  rates::CompiledXvaExposureBook book;
  book.curve = curve;
  book.model = model;
  book.exposure_times = exposure_times;
  book.swaps.push_back(workload);
  book.sparse_path =
      rates::make_sparse_path_data(curve, model, 4, workload.grid.times);
  book.max_steps = workload.grid.steps;

  rates::CompiledXvaOptions options;
  options.paths = 128;
  options.thread_count = 2;
  options.active_inputs = 4;
  const rates::CompiledXvaPlan plan =
      rates::CompiledXvaPlan::compile(std::move(book), options);
  REQUIRE_TRUE(plan.stats().product_count == 1);
  REQUIRE_TRUE(plan.stats().exposure_count == exposure_times.size());
  REQUIRE_TRUE(plan.stats().active_input_count == 4);
  REQUIRE_TRUE(plan.stats().workspace_bytes > 0);
  REQUIRE_TRUE(plan.stats().simd_width >= 1);

  const rates::XvaConfig config{
      exposure_times,
      flat_curve(0.02, 0.40),
      flat_curve(0.01, 0.40),
      rates::XvaMode::BilateralFirstToDefault};
  rates::CompiledXvaRunInputs inputs;
  inputs.config = config;
  inputs.seed = 20260520;
  const rates::CompiledXvaRunResult result = plan.run(inputs);

  REQUIRE_TRUE(result.xva.epe_profile.size() == exposure_times.size());
  REQUIRE_TRUE(result.xva.ene_profile.size() == exposure_times.size());
  REQUIRE_TRUE(result.calibrated_input_gradient.size() == 4);
  REQUIRE_NEAR(result.xva.cva_minus_dva,
               result.xva.cva - result.xva.dva, 1.0e-15);

  rates::CsaTerms vm_ia_terms;
  vm_ia_terms.mode =
      rates::CollateralizationMode::VariationMarginWithIndependentAmount;
  vm_ia_terms.margin_call_convention =
      rates::MarginCallConvention::Symmetric;
  vm_ia_terms.margin_period_of_risk_years = 1.0;
  vm_ia_terms.counterparty_threshold = 0.01;
  vm_ia_terms.own_threshold = 0.01;
  vm_ia_terms.counterparty_min_transfer_amount = 0.005;
  vm_ia_terms.own_min_transfer_amount = 0.005;
  vm_ia_terms.counterparty_independent_amount = 0.002;
  vm_ia_terms.own_independent_amount = 0.001;

  rates::CompiledXvaRunInputs scalar_csa_inputs = inputs;
  scalar_csa_inputs.config.csa_by_netting_set = {vm_ia_terms};
  scalar_csa_inputs.use_simd = false;
  const rates::CompiledXvaRunResult scalar_csa =
      plan.run(scalar_csa_inputs);

  rates::CompiledXvaRunInputs simd_csa_inputs = scalar_csa_inputs;
  simd_csa_inputs.use_simd = true;
  const rates::CompiledXvaRunResult simd_csa = plan.run(simd_csa_inputs);

  REQUIRE_NEAR(simd_csa.xva.cva, scalar_csa.xva.cva, 1.0e-13);
  REQUIRE_NEAR(simd_csa.xva.dva, scalar_csa.xva.dva, 1.0e-13);
  REQUIRE_NEAR(simd_csa.xva.cva_minus_dva,
               scalar_csa.xva.cva_minus_dva, 1.0e-13);
  for (std::size_t exposure = 0; exposure < exposure_times.size();
       ++exposure) {
    REQUIRE_NEAR(simd_csa.xva.epe_profile[exposure],
                 scalar_csa.xva.epe_profile[exposure], 1.0e-13);
    REQUIRE_NEAR(simd_csa.xva.ene_profile[exposure],
                 scalar_csa.xva.ene_profile[exposure], 1.0e-13);
  }
  for (std::size_t input = 0; input < scalar_csa.calibrated_input_gradient.size();
       ++input) {
    REQUIRE_NEAR(simd_csa.calibrated_input_gradient[input],
                 scalar_csa.calibrated_input_gradient[input], 1.0e-12);
  }
}
