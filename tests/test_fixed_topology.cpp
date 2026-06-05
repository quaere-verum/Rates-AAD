#include <algorithm>
#include <cmath>
#include <thread>
#include <vector>

#include "rates/engines/dynamic_aad/path_runner.hpp"
#include "rates/engines/dynamic_aad/selected_runner.hpp"
#include "rng/sobol_normal.hpp"
#include "rates/engines/compiled/fixed_topology.hpp"
#include "rates/curves/curve.hpp"
#include "rates/models/short_rate_model.hpp"
#include "rates/instruments/swap.hpp"
#include "tests/test_util.hpp"

void test_mc_accumulator_batch4_matches_scalar_accumulation() {
  announce_test("McAccumulator batch4 matches scalar accumulation");

  const double values[4]{1.25, -0.75, 0.5, 2.0};
  const double gradients[12]{
      1.0, 2.0, 3.0, 4.0,
      -1.0, -2.0, -3.0, -4.0,
      0.25, 0.5, 0.75, 1.0};

  mc::McAccumulator scalar(3);
  for (std::size_t lane = 0; lane < 4; ++lane) {
    scalar.add_strided(values[lane], gradients, 3, 4, lane, 7);
  }

  mc::McAccumulator batch(3);
  batch.add_batch4_strided(values, gradients, 3, 4, 7);

  const mc::McResult scalar_result = scalar.result();
  const mc::McResult batch_result = batch.result();
  REQUIRE_TRUE(batch_result.paths == 4);
  REQUIRE_NEAR(scalar_result.price, batch_result.price, 0.0);
  REQUIRE_NEAR(scalar_result.standard_error, batch_result.standard_error, 0.0);
  REQUIRE_NEAR(scalar_result.average_tape_nodes,
               batch_result.average_tape_nodes, 0.0);
  for (std::size_t i = 0; i < scalar_result.gradients.size(); ++i) {
    REQUIRE_NEAR(scalar_result.gradients[i], batch_result.gradients[i], 0.0);
  }

  mc::McAccumulator scalar_values(0);
  for (double value : values) {
    scalar_values.add_value(value);
  }
  mc::McAccumulator batch_values(0);
  batch_values.add_values4(values);
  REQUIRE_NEAR(scalar_values.result().price, batch_values.result().price, 0.0);
}

void test_fixed_topology_matches_fastactive_aad() {
  announce_test("fixed-topology AAD matches FastActive AAD");

  const rates::CurveDefinition curve = rates::make_upward_curve(5.0, 8, 0.025, 0.042);
  const rates::FixedFloatSwap swap{1.0, 0.036, 5.0, 1.0, true};
  const rates::ShortRateModel model{0.012, 0.04, 12};
  const mc::McRunConfig config{512, 20260510, 5, 512};
  const rates::PreparedSwapMcWorkload workload =
      mc::prepare_swap_mc_workload(curve, swap, model, config);

  REQUIRE_TRUE(workload.interp_left().size() == workload.steps());
  REQUIRE_TRUE(workload.interp_right().size() == workload.steps());
  REQUIRE_TRUE(workload.interp_w_left().size() == workload.steps());
  REQUIRE_TRUE(workload.step_zero_rates().size() == workload.steps());
  REQUIRE_TRUE(workload.payment_run_start().size() == workload.steps());
  REQUIRE_TRUE(workload.payment_run_count().size() == workload.steps());
  REQUIRE_TRUE(workload.coupon_amounts().size() == workload.payments());
  REQUIRE_TRUE(workload.payment_df_adjoints().size() == workload.payments());
  std::size_t payment_run_total = 0;
  for (std::size_t step = 0; step < workload.steps(); ++step) {
    payment_run_total += workload.payment_run_count()[step];
    REQUIRE_NEAR(workload.interp_w_left()[step] + workload.interp_w_right()[step],
                 1.0, 1.0e-15);
    const double expected_zero =
        workload.interp_w_left()[step] *
            workload.curve().zero_rates[workload.interp_left()[step]] +
        workload.interp_w_right()[step] *
            workload.curve().zero_rates[workload.interp_right()[step]];
    REQUIRE_NEAR(workload.step_zero_rates()[step], expected_zero, 1.0e-15);
    const std::size_t payment_begin = workload.payment_run_start()[step];
    const std::size_t payment_end = payment_begin + workload.payment_run_count()[step];
    for (std::size_t payment = payment_begin; payment < payment_end; ++payment) {
      REQUIRE_TRUE(workload.payment_step_indices()[payment] == step);
    }
  }
  REQUIRE_TRUE(payment_run_total == workload.payments());
  REQUIRE_NEAR(workload.coupon_amounts().front(),
               swap.notional * swap.fixed_rate * workload.schedule().accruals.front(),
               1.0e-15);
  REQUIRE_NEAR(workload.payment_df_adjoints().front(),
               -workload.coupon_amounts().front(), 1.0e-15);
  REQUIRE_NEAR(workload.payment_df_adjoints().back(),
               -workload.coupon_amounts().back() - swap.notional, 1.0e-15);

  mc::SobolNormalRng baseline_rng;
  mc::AadThreadWorkspace baseline_workspace(workload);
  const mc::McResult baseline =
      mc::price_aad_mc_range(workload, config, 0, config.paths,
                             baseline_workspace, baseline_rng);

  const rates::PreparedSwapKernelShape kernel_shape(workload);
  rates::FixedSwapAadWorkspace fixed_workspace(workload, kernel_shape);
  mc::SobolNormalRng fixed_rng;
  const mc::McResult fixed =
      rates::fixed_topology_aad_range(
          workload, kernel_shape, config, 0, config.paths, fixed_rng, fixed_workspace);

  REQUIRE_NEAR(baseline.price, fixed.price, 1.0e-14);
  REQUIRE_TRUE(baseline.gradients.size() == fixed.gradients.size());
  for (std::size_t i = 0; i < baseline.gradients.size(); ++i) {
    REQUIRE_NEAR(baseline.gradients[i], fixed.gradients[i], 1.0e-13);
  }
  REQUIRE_NEAR(fixed.average_tape_nodes, 0.0, 0.0);
  REQUIRE_TRUE(static_cast<double>(kernel_shape.estimated_equivalent_nodes()) <=
               baseline.average_tape_nodes);

  const mc::McResult fixed_parallel =
      rates::fixed_topology_aad_parallel(workload, kernel_shape, config, 3);
  REQUIRE_NEAR(baseline.price, fixed_parallel.price, 1.0e-14);
  for (std::size_t i = 0; i < baseline.gradients.size(); ++i) {
    REQUIRE_NEAR(baseline.gradients[i], fixed_parallel.gradients[i], 1.0e-13);
  }

  rates::FixedTopologyMcRunner<mc::SobolNormalRng> scheduled_runner(3, workload, kernel_shape);
  const mc::McResult scheduled =
      scheduled_runner.price_aad(workload, kernel_shape, config);
  REQUIRE_NEAR(baseline.price, scheduled.price, 1.0e-14);
  for (std::size_t i = 0; i < baseline.gradients.size(); ++i) {
    REQUIRE_NEAR(baseline.gradients[i], scheduled.gradients[i], 1.0e-13);
  }
}

void test_fixed_topology_runner_matches_scalar_range() {
  announce_test("fixed-topology runner matches scalar range");

  const rates::CurveDefinition curve = rates::make_upward_curve(5.0, 8, 0.025, 0.042);
  const rates::FixedFloatSwap swap{1.0, 0.036, 5.0, 1.0, true};
  const rates::ShortRateModel model{0.012, 0.04, 12};
  const mc::McRunConfig config{515, 20260510, 5, 512};
  const rates::PreparedSwapMcWorkload workload =
      mc::prepare_swap_mc_workload(curve, swap, model, config);
  const rates::PreparedSwapKernelShape kernel_shape(workload);

  mc::SobolNormalRng scalar_rng;
  rates::FixedSwapAadWorkspace scalar_workspace(workload, kernel_shape);
  const mc::McResult scalar = rates::fixed_topology_aad_range(
      workload, kernel_shape, config, 0, config.paths, scalar_rng, scalar_workspace);

  rates::FixedTopologyMcRunner<mc::SobolNormalRng> runner(3, workload, kernel_shape);
  const mc::McResult runner_result = runner.price_aad(workload, kernel_shape, config);

  REQUIRE_NEAR(scalar.price, runner_result.price, 1.0e-14);
  REQUIRE_TRUE(scalar.gradients.size() == runner_result.gradients.size());
  for (std::size_t i = 0; i < scalar.gradients.size(); ++i) {
    REQUIRE_NEAR(scalar.gradients[i], runner_result.gradients[i], 1.0e-13);
  }
  REQUIRE_NEAR(scalar.average_tape_nodes, runner_result.average_tape_nodes, 1.0e-14);
  REQUIRE_NEAR(runner_result.average_tape_nodes, 0.0, 0.0);
}

void test_fixed_topology_price_only_matches_prepared_path() {
  announce_test("fixed-topology price-only matches prepared path");

  const rates::CurveDefinition curve = rates::make_upward_curve(5.0, 8, 0.025, 0.042);
  const rates::FixedFloatSwap swap{1.0, 0.036, 5.0, 1.0, true};
  const rates::ShortRateModel model{0.012, 0.04, 12};
  const mc::McRunConfig config{515, 20260510, 5, 512};
  const rates::PreparedSwapMcWorkload workload =
      mc::prepare_swap_mc_workload(curve, swap, model, config);
  const rates::PreparedSwapKernelShape kernel_shape(workload);

  mc::PassiveThreadWorkspace baseline_workspace(workload);
  mc::SobolNormalRng baseline_rng;
  const mc::McResult baseline = mc::price_only_mc_range(
      workload, config, 0, config.paths, baseline_workspace, baseline_rng);

  rates::FixedSwapAadWorkspace scalar_workspace(workload, kernel_shape);
  mc::SobolNormalRng scalar_rng;
  const mc::McResult scalar = rates::fixed_topology_price_only_range(
      workload, kernel_shape, config, 0, config.paths, scalar_rng, scalar_workspace);

  rates::FixedTopologyMcRunner<mc::SobolNormalRng> runner(3, workload, kernel_shape);
  const mc::McResult parallel = runner.price_only(workload, kernel_shape, config);

  REQUIRE_NEAR(baseline.price, scalar.price, 1.0e-14);
  REQUIRE_NEAR(baseline.price, parallel.price, 1.0e-14);
  REQUIRE_TRUE(scalar.gradients.empty());
  REQUIRE_TRUE(parallel.gradients.empty());
  REQUIRE_NEAR(scalar.average_tape_nodes, 0.0, 0.0);
  REQUIRE_NEAR(parallel.average_tape_nodes, 0.0, 0.0);
}

void test_selected_runner_uses_fixed_topology_for_swap_workload() {
  announce_test("selected runner uses fixed topology for swap workload");

  const rates::CurveDefinition curve = rates::make_upward_curve(5.0, 8, 0.025, 0.042);
  const rates::FixedFloatSwap swap{1.0, 0.036, 5.0, 1.0, true};
  const rates::ShortRateModel model{0.012, 0.04, 12};
  const mc::McRunConfig config{512, 20260510, 5, 512};
  const rates::PreparedSwapMcWorkload workload =
      mc::prepare_swap_mc_workload(curve, swap, model, config);

  mc::DynamicTapeMcRunner<> dynamic_runner(3, workload.shape());
  const mc::McResult generic = dynamic_runner.price_aad(workload, config);

  mc::SelectedMcRunner<> selected_runner(3, workload);
  const mc::McResult selected = selected_runner.price_aad(workload, config);
  const mc::McResult selected_bump =
      selected_runner.bump_and_revalue(workload, config);
  const mc::McResult generic_bump =
      dynamic_runner.bump_and_revalue(workload, config);

  REQUIRE_TRUE(selected_runner.uses_fixed_topology());
  REQUIRE_NEAR(generic.price, selected.price, 1.0e-14);
  REQUIRE_TRUE(generic.gradients.size() == selected.gradients.size());
  for (std::size_t i = 0; i < generic.gradients.size(); ++i) {
    REQUIRE_NEAR(generic.gradients[i], selected.gradients[i], 1.0e-13);
  }
  REQUIRE_NEAR(selected.average_tape_nodes, 0.0, 0.0);
  REQUIRE_NEAR(generic_bump.price, selected_bump.price, 1.0e-14);
  for (std::size_t i = 0; i < generic_bump.gradients.size(); ++i) {
    REQUIRE_NEAR(generic_bump.gradients[i], selected_bump.gradients[i], 1.0e-10);
  }
}

void test_fixed_topology_runner_reuse_and_thread_determinism() {
  announce_test("fixed-topology persistent runner reuse and determinism");

  const rates::CurveDefinition curve = rates::make_upward_curve(5.0, 8, 0.025, 0.042);
  const rates::FixedFloatSwap swap{1.0, 0.036, 5.0, 1.0, true};
  const rates::ShortRateModel model{0.012, 0.04, 12};
  const mc::McRunConfig config{777, 20260510, 5, 512};
  const rates::PreparedSwapMcWorkload workload =
      mc::prepare_swap_mc_workload(curve, swap, model, config);
  const rates::PreparedSwapKernelShape kernel_shape(workload);

  rates::FixedTopologyMcRunner<mc::SobolNormalRng> runner(3, workload, kernel_shape);
  const std::vector<std::thread::id> ids_before = runner.worker_ids();
  const mc::McResult first = runner.price_aad(workload, kernel_shape, config);
  const std::size_t capacity_after_first = runner.workspace_capacity_bytes();
  const mc::McResult second = runner.price_aad(workload, kernel_shape, config);
  const std::size_t capacity_after_second = runner.workspace_capacity_bytes();
  const std::vector<std::thread::id> ids_after = runner.worker_ids();

  REQUIRE_TRUE(ids_before == ids_after);
  REQUIRE_TRUE(capacity_after_first == capacity_after_second);
  REQUIRE_NEAR(first.price, second.price, 1.0e-14);
  for (std::size_t i = 0; i < first.gradients.size(); ++i) {
    REQUIRE_NEAR(first.gradients[i], second.gradients[i], 1.0e-13);
  }

  const mc::McResult one_thread =
      rates::FixedTopologyMcRunner<mc::SobolNormalRng>(1, workload, kernel_shape)
          .price_aad(workload, kernel_shape, config);
  const mc::McResult two_threads =
      rates::FixedTopologyMcRunner<mc::SobolNormalRng>(2, workload, kernel_shape)
          .price_aad(workload, kernel_shape, config);

  REQUIRE_NEAR(one_thread.price, first.price, 1.0e-14);
  REQUIRE_NEAR(two_threads.price, first.price, 1.0e-14);
  for (std::size_t i = 0; i < first.gradients.size(); ++i) {
    REQUIRE_NEAR(one_thread.gradients[i], first.gradients[i], 1.0e-13);
    REQUIRE_NEAR(two_threads.gradients[i], first.gradients[i], 1.0e-13);
  }
}

void test_fixed_topology_vector_exp_matches_scalar() {
  announce_test("fixed-topology vector exp matches scalar");

#if defined(RATES_AAD_ENABLE_AVX2)
  alignas(32) const double input[4]{-0.80, -0.25, 0.0, 0.35};
  alignas(32) double output[4]{};
  rates::exp_approx(util::simd::Vec4d::loadu(input)).storeu(output);
  for (std::size_t i = 0; i < 4; ++i) {
    REQUIRE_NEAR(output[i], std::exp(input[i]), 2.0e-15);
  }
#else
  REQUIRE_TRUE(true);
#endif
}
