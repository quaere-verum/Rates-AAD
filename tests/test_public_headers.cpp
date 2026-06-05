#include "aad/active.hpp"
#include "execution/mc_run_config.hpp"
#include "rates/curves/curve.hpp"
#include "rates/curves/ibor_bootstrap.hpp"
#include "rates/curves/multi_curve.hpp"
#include "rates/curves/ois_bootstrap.hpp"
#include "rates/engines/compiled/compiled_exp_mode.hpp"
#include "rates/engines/compiled/compiled_xva_exposure.hpp"
#include "rates/engines/compiled/compiled_xva_options.hpp"
#include "rates/engines/compiled/compiled_xva_plan.hpp"
#include "rates/engines/compiled/compiled_xva_result.hpp"
#include "rates/engines/compiled/sparse_path.hpp"
#include "rates/engines/dynamic_aad/path_runner.hpp"
#include "rates/engines/dynamic_aad/prepared_swap_pricing.hpp"
#include "rates/engines/dynamic_aad/swap_path_workspace.hpp"
#include "rates/engines/dynamic_aad/swaption.hpp"
#include "rates/engines/dynamic_aad/swaption_workload.hpp"
#include "rates/instruments/swap.hpp"
#include "rates/models/hull_white_vol_calibration.hpp"
#include "rates/pricing/pathwise_swap.hpp"
#include "rates/vol/swaption_vol_cube.hpp"
#include "rates/xva/csa.hpp"
#include "rates/xva/csa_exposure.hpp"
#include "rates/xva/xva_valuation.hpp"
#include "rng/normal_icdf.hpp"
#include "rng/sobol_normal.hpp"
#include "tests/test_util.hpp"

void test_public_headers_are_self_contained() {
  announce_test("public headers are self-contained");
  rng::SobolNormalGenerator rng;
  rng.reserve_dimension(1);
  execution::MonteCarloAccumulator accumulator(1);
  accumulator.add_value(0.0);
  const execution::MonteCarloResult result = accumulator.result();
  const execution::PathRange range = execution::range_for_worker(1, 0, 1);
  execution::KernelTimingStats timing;
  execution::MonteCarloRunConfig config;
  const rates::CompiledExpMode exp_mode = rates::CompiledExpMode::Fast;
  rates::CompiledXvaExposureRunConfig exposure_config;
  rates::CompiledXvaOptions compiled_options;
  rates::CompiledXvaRunInputs run_inputs;
  rates::CompiledXvaRunResult run_result;
  rates::CsaTerms csa_terms;
  rates::CsaExposurePathScratch csa_scratch;
  rates::CreditSpreadCurveInputs credit_curve_inputs;
  rates::XvaCreditSpreadPillarGradients credit_pillar_gradients;
  rates::SwaptionVolQuote vol_quote;
  rates::SwaptionVolCube vol_cube;
  rates::HullWhiteSingleSigmaCalibration sigma_calibration;
  rates::MultiCurveDefinition multi_curve_definition;
  rates::OisQuoteInputs ois_quote_inputs;
  rates::IborSwapQuoteInputs ibor_quote_inputs;
  const rates::CurveId curve_id = rates::CurveId::Projection3M;
  REQUIRE_TRUE(result.paths == 1);
  REQUIRE_TRUE(range.count == 1);
  REQUIRE_TRUE(timing.paths == 0);
  REQUIRE_TRUE(config.paths == 10000);
  REQUIRE_TRUE(exp_mode == rates::CompiledExpMode::Fast);
  REQUIRE_TRUE(exposure_config.paths == 10000);
  REQUIRE_TRUE(compiled_options.seed == 20260514);
  REQUIRE_TRUE(run_inputs.paths == 0);
  REQUIRE_TRUE(run_result.calibrated_input_gradient.empty());
  REQUIRE_TRUE(csa_terms.mode == rates::CollateralizationMode::Uncollateralized);
  REQUIRE_TRUE(csa_scratch.collateral.empty());
  REQUIRE_TRUE(credit_curve_inputs.pillar_times.empty());
  REQUIRE_TRUE(credit_pillar_gradients.pillar_times.empty());
  REQUIRE_TRUE(vol_quote.normal_vol == 0.0);
  REQUIRE_TRUE(vol_cube.quotes.empty());
  REQUIRE_TRUE(sigma_calibration.sigma == 0.0);
  REQUIRE_TRUE(multi_curve_definition.discount_curve.times.empty());
  REQUIRE_TRUE(ois_quote_inputs.maturities.empty());
  REQUIRE_TRUE(ibor_quote_inputs.maturities.empty());
  REQUIRE_TRUE(curve_id == rates::CurveId::Projection3M);
}
