#include <cstddef>
#include <cstdint>
#include <cmath>
#include <thread>
#include <vector>

#include "rates/engines/dynamic_aad/path_runner.hpp"
#include "rng/sobol_normal.hpp"
#include "rates/engines/compiled/bermudan.hpp"
#include "rates/engines/kernels/compiled_kernel_fused.hpp"
#include "rates/engines/kernels/compiled_kernel_batch4.hpp"
#include "rates/engines/kernels/compiled_kernel_scalar.hpp"
#include "rates/engines/compiled/compiled_portfolio.hpp"
#include "rates/engines/kernels/compiled_portfolio_kernel_scalar.hpp"
#include "rates/engines/compiled/compiled_runner.hpp"
#include "rates/engines/compiled/compiled_swaption.hpp"
#include "rates/engines/compiled/compiled_workload.hpp"
#include "rates/engines/compiled/sparse_path.hpp"
#include "rates/topology/event_grid.hpp"
#include "rates/engines/compiled/fixed_topology.hpp"
#include "rates/models/short_rate_model.hpp"
#include "rates/instruments/swap.hpp"
#include "rates/engines/dynamic_aad/swaption.hpp"
#include "tests/test_util.hpp"

namespace {

void require_grid_runs_match_counts(const rates::EventGrid& grid) {
  std::size_t total = 0;
  for (std::size_t step = 0; step < grid.steps; ++step) {
    REQUIRE_TRUE(grid.first_event_at_step[step] == total);
    total += grid.event_count_at_step[step];
  }
  REQUIRE_TRUE(total == grid.times.size());
}

mc::McResult compiled_swap_aad_range(const rates::CompiledRatesWorkload& workload,
                                     const mc::McRunConfig& config,
                                     std::size_t first_path,
                                     std::size_t path_count) {
  mc::McAccumulator accumulator(workload.active_inputs);
  mc::SobolNormalRng rng;
  rng.reserve_dimension(workload.grid.steps);
  rng.begin_path_range(config.seed, first_path, path_count, workload.grid.steps);
  std::vector<double> normals(workload.grid.steps, 0.0);
  rates::CompiledPathWorkspace workspace(workload);
  for (std::size_t local = 0; local < path_count; ++local) {
    rng.next_path_normals(normals.data());
    const double pv =
        rates::compiled_swap_path_value_and_gradient(
            workload, normals.data(), workspace);
    accumulator.add(pv, workspace.gradient);
  }
  return accumulator.result();
}

mc::McResult compiled_swaption_aad_range(
    const rates::CompiledRatesWorkload& workload,
    const mc::McRunConfig& config,
    std::size_t first_path,
    std::size_t path_count) {
  mc::McAccumulator accumulator(workload.active_inputs);
  mc::SobolNormalRng rng;
  rng.reserve_dimension(workload.grid.steps);
  rng.begin_path_range(config.seed, first_path, path_count, workload.grid.steps);
  std::vector<double> normals(workload.grid.steps, 0.0);
  rates::CompiledPathWorkspace workspace(workload);
  for (std::size_t local = 0; local < path_count; ++local) {
    rng.next_path_normals(normals.data());
    const double pv =
        rates::compiled_european_swaption_path_value_and_gradient(
            workload, normals.data(), workspace);
    accumulator.add(pv, workspace.gradient);
  }
  return accumulator.result();
}

}  // namespace

void test_event_grid_step_mapping_and_runs() {
  announce_test("event grid step mapping and runs");

  const double dt = 0.25;
  const std::size_t steps = 8;
  REQUIRE_TRUE(rates::step_for_time(0.0, dt, steps) == 0);
  REQUIRE_TRUE(rates::step_for_time(0.25, dt, steps) == 0);
  REQUIRE_TRUE(rates::step_for_time(0.2500000001, dt, steps) == 1);
  REQUIRE_TRUE(rates::step_for_time(99.0, dt, steps) == 7);

  const std::vector<double> event_times{0.25, 0.26, 0.50, 0.51, 2.0};
  const rates::EventGrid grid = rates::make_event_grid(event_times, dt, steps);

  REQUIRE_TRUE(grid.steps == steps);
  REQUIRE_NEAR(grid.dt, dt, 0.0);
  REQUIRE_TRUE(grid.times.size() == event_times.size());
  REQUIRE_TRUE(grid.step_index.size() == event_times.size());
  REQUIRE_TRUE(grid.first_event_at_step.size() == steps);
  REQUIRE_TRUE(grid.event_count_at_step.size() == steps);
  REQUIRE_TRUE(grid.step_index[0] == 0);
  REQUIRE_TRUE(grid.step_index[1] == 1);
  REQUIRE_TRUE(grid.step_index[2] == 1);
  REQUIRE_TRUE(grid.step_index[3] == 2);
  REQUIRE_TRUE(grid.step_index[4] == 7);
  REQUIRE_TRUE(grid.event_count_at_step[1] == 2);
  require_grid_runs_match_counts(grid);
}

void test_event_grid_reproduces_swap_payment_steps() {
  announce_test("event grid reproduces swap payment steps");

  const rates::CurveDefinition curve =
      rates::make_upward_curve(5.0, 8, 0.025, 0.042);
  const rates::FixedFloatSwap swap{1.0, 0.036, 5.0, 1.0, true};
  const rates::ShortRateModel model{0.012, 0.04, 12};
  const mc::McRunConfig config{128, 20260510, 5, 512};
  const rates::PreparedSwapMcWorkload workload =
      mc::prepare_swap_mc_workload(curve, swap, model, config);

  const rates::EventGrid grid =
      rates::make_event_grid(workload.schedule().payment_times,
                             workload.dt(), workload.steps());

  REQUIRE_TRUE(grid.times == workload.schedule().payment_times);
  REQUIRE_TRUE(grid.step_index.size() == workload.payment_step_indices().size());
  for (std::size_t i = 0; i < grid.step_index.size(); ++i) {
    REQUIRE_TRUE(grid.step_index[i] == workload.payment_step_indices()[i]);
  }
  for (std::size_t step = 0; step < workload.steps(); ++step) {
    REQUIRE_TRUE(grid.first_event_at_step[step] == workload.payment_run_start()[step]);
    REQUIRE_TRUE(grid.event_count_at_step[step] == workload.payment_run_count()[step]);
  }
}

void test_event_grid_reproduces_swaption_observation_steps() {
  announce_test("event grid reproduces swaption observation steps");

  const rates::CurveDefinition curve =
      rates::make_upward_curve(10.0, 10, 0.025, 0.0475);
  const rates::FixedFloatSwap underlying{1.0, 0.038, 10.0, 1.0, true};
  const rates::EuropeanSwaption swaption{underlying, 5.0};
  const rates::ShortRateModel model{0.012, 0.04, 12};
  const mc::McRunConfig config{128, 20260510, 10, 768};
  const rates::PreparedEuropeanSwaptionMcWorkload workload(
      curve, swaption, model, config.active_inputs, config.tape_reserve_nodes);

  const rates::EventGrid grid =
      rates::make_event_grid(workload.observation_times(),
                             workload.dt(), workload.steps());

  REQUIRE_TRUE(grid.times == workload.observation_times());
  REQUIRE_TRUE(grid.step_index.size() == workload.observation_step_indices().size());
  for (std::size_t i = 0; i < grid.step_index.size(); ++i) {
    REQUIRE_TRUE(grid.step_index[i] == workload.observation_step_indices()[i]);
  }
  for (std::size_t step = 0; step < workload.steps(); ++step) {
    REQUIRE_TRUE(grid.first_event_at_step[step] ==
                 workload.observation_run_start()[step]);
    REQUIRE_TRUE(grid.event_count_at_step[step] ==
                 workload.observation_run_count()[step]);
  }
}

void test_curve_step_data_matches_prepared_swap_workload() {
  announce_test("curve step data matches prepared swap workload");

  const rates::CurveDefinition curve =
      rates::make_upward_curve(7.0, 9, 0.021, 0.044);
  const rates::FixedFloatSwap swap{1.0, 0.035, 7.0, 0.5, false};
  const rates::ShortRateModel model{0.010, 0.035, 12};
  const mc::McRunConfig config{128, 20260510, 6, 512};
  const rates::PreparedSwapMcWorkload workload =
      mc::prepare_swap_mc_workload(curve, swap, model, config);
  const rates::CurveStepData curve_steps =
      rates::make_curve_step_data(curve, config.active_inputs,
                                  workload.dt(), workload.steps());

  REQUIRE_TRUE(curve_steps.left.size() == workload.steps());
  REQUIRE_TRUE(curve_steps.right.size() == workload.steps());
  REQUIRE_TRUE(curve_steps.w_left.size() == workload.steps());
  REQUIRE_TRUE(curve_steps.w_right.size() == workload.steps());
  REQUIRE_TRUE(curve_steps.zero_rate.size() == workload.steps());
  REQUIRE_TRUE(curve_steps.scatter_count.size() == workload.steps());

  for (std::size_t step = 0; step < workload.steps(); ++step) {
    REQUIRE_TRUE(curve_steps.left[step] == workload.interp_left()[step]);
    REQUIRE_TRUE(curve_steps.right[step] == workload.interp_right()[step]);
    REQUIRE_NEAR(curve_steps.w_left[step], workload.interp_w_left()[step], 0.0);
    REQUIRE_NEAR(curve_steps.w_right[step], workload.interp_w_right()[step], 0.0);
    REQUIRE_NEAR(curve_steps.zero_rate[step],
                 workload.step_zero_rates()[step], 0.0);
    REQUIRE_TRUE(curve_steps.scatter_count[step] ==
                 workload.scatter_count()[step]);
    REQUIRE_TRUE(curve_steps.scatter_first_idx[step] ==
                 workload.scatter_first_idx()[step]);
    REQUIRE_TRUE(curve_steps.scatter_second_idx[step] ==
                 workload.scatter_second_idx()[step]);
    REQUIRE_NEAR(curve_steps.scatter_first_weight[step],
                 workload.scatter_first_weight()[step], 0.0);
    REQUIRE_NEAR(curve_steps.scatter_second_weight[step],
                 workload.scatter_second_weight()[step], 0.0);
  }
}

void test_compiled_rates_workload_shape_shell() {
  announce_test("compiled rates workload shape shell");

  rates::CompiledRatesWorkload workload;
  workload.curve = rates::make_flat_curve(2.0, 4, 0.03);
  workload.model = rates::ShortRateModel{0.01, 0.03, 4};
  workload.active_inputs = 3;
  workload.grid = rates::make_event_grid(std::vector<double>{0.5, 1.0, 2.0},
                                         0.25, 8);
  workload.curve_steps =
      rates::make_curve_step_data(workload.curve, workload.active_inputs,
                                  workload.grid.dt, workload.grid.steps);
  workload.cashflows.push_back(rates::CashflowEvent{0, 0, 1, 100.0});
  workload.exercises.push_back(rates::ExerciseEvent{0, 0, 2, 0, 1, 0, 0});
  workload.netting_sets.push_back(rates::NettingSetDefinition{0, 0, 1});
  workload.exposure_events.push_back(rates::ExposureEvent{0, 2});
  workload.product_value_offsets.push_back(-100.0);
  workload.shape = mc::WorkloadShape{
      workload.grid.steps, workload.grid.times.size(), workload.active_inputs,
      workload.curve.zero_rates.size() - workload.active_inputs, 0};

  REQUIRE_TRUE(workload.shape.path_steps == workload.grid.steps);
  REQUIRE_TRUE(workload.shape.outputs == workload.grid.times.size());
  REQUIRE_TRUE(workload.shape.active_inputs == workload.active_inputs);
  REQUIRE_TRUE(workload.curve_steps.zero_rate.size() == workload.grid.steps);
  REQUIRE_TRUE(workload.cashflows.front().amount == 100.0);
  REQUIRE_TRUE(workload.product_value_offsets.front() == -100.0);
}

void test_compiled_batch4_exp_modes_match_scalar() {
  announce_test("compiled batch4 exp modes match scalar");

#if defined(RATES_AAD_ENABLE_AVX2)
  alignas(32) const double input[4]{-1.15, -0.72, -0.01, 0.28};
  alignas(32) double fast[4]{};
  alignas(32) double exact[4]{};
  rates::compiled_exp<rates::CompiledExpMode::Fast>(
      util::simd::Vec4d::loadu(input)).storeu(fast);
  rates::compiled_exp<rates::CompiledExpMode::Exact>(
      util::simd::Vec4d::loadu(input)).storeu(exact);
  for (std::size_t i = 0; i < 4; ++i) {
    REQUIRE_NEAR(exact[i], std::exp(input[i]), 0.0);
    REQUIRE_NEAR(fast[i], std::exp(input[i]), 2.0e-15);
  }
#else
  REQUIRE_TRUE(true);
#endif
}

void test_compile_swap_workload_matches_prepared_swap_tables() {
  announce_test("compile swap workload matches prepared swap tables");

  const rates::CurveDefinition curve =
      rates::make_upward_curve(6.0, 8, 0.024, 0.043);
  const rates::FixedFloatSwap swap{2.0, 0.037, 6.0, 0.5, true};
  const rates::ShortRateModel model{0.013, 0.041, 12};
  const mc::McRunConfig config{128, 20260510, 5, 512};
  const rates::PreparedSwapMcWorkload prepared =
      mc::prepare_swap_mc_workload(curve, swap, model, config);
  const rates::CompiledRatesWorkload compiled =
      rates::compile_swap_workload(curve, swap, model, config.active_inputs);

  REQUIRE_TRUE(compiled.active_inputs == prepared.active_inputs());
  REQUIRE_TRUE(compiled.grid.steps == prepared.steps());
  REQUIRE_NEAR(compiled.grid.dt, prepared.dt(), 0.0);
  REQUIRE_TRUE(compiled.cashflows.size() == prepared.payments());
  REQUIRE_TRUE(compiled.product_value_offsets.size() == 1);
  REQUIRE_NEAR(compiled.product_value_offsets.front(), swap.notional, 0.0);
  REQUIRE_TRUE(compiled.shape.path_steps == prepared.steps());
  REQUIRE_TRUE(compiled.shape.outputs == prepared.payments());
  REQUIRE_TRUE(compiled.shape.active_inputs == prepared.active_inputs());

  for (std::size_t payment = 0; payment < prepared.payments(); ++payment) {
    REQUIRE_TRUE(compiled.grid.step_index[payment] ==
                 prepared.payment_step_indices()[payment]);
    REQUIRE_TRUE(compiled.cashflows[payment].event_step ==
                 prepared.payment_step_indices()[payment]);
    REQUIRE_NEAR(compiled.cashflows[payment].amount,
                 prepared.payment_df_adjoints()[payment], 0.0);
  }
  for (std::size_t step = 0; step < prepared.steps(); ++step) {
    REQUIRE_TRUE(compiled.grid.first_event_at_step[step] ==
                 prepared.payment_run_start()[step]);
    REQUIRE_TRUE(compiled.grid.event_count_at_step[step] ==
                 prepared.payment_run_count()[step]);
    REQUIRE_TRUE(compiled.curve_steps.left[step] == prepared.interp_left()[step]);
    REQUIRE_TRUE(compiled.curve_steps.right[step] == prepared.interp_right()[step]);
    REQUIRE_NEAR(compiled.curve_steps.zero_rate[step],
                 prepared.step_zero_rates()[step], 0.0);
  }
}

void test_compiled_swap_scalar_pathwise_matches_fixed_topology() {
  announce_test("compiled swap scalar pathwise matches fixed topology");

  const rates::CurveDefinition curve =
      rates::make_upward_curve(5.0, 9, 0.023, 0.044);
  const rates::ShortRateModel model{0.011, 0.037, 12};
  const mc::McRunConfig config{128, 20260510, 7, 512};

  for (bool receive_float : {true, false}) {
    const rates::FixedFloatSwap swap{1.5, 0.036, 5.0, 1.0, receive_float};
    const rates::PreparedSwapMcWorkload prepared =
        mc::prepare_swap_mc_workload(curve, swap, model, config);
    const rates::PreparedSwapKernelShape kernel_shape(prepared);
    rates::FixedSwapAadWorkspace fixed_workspace(prepared, kernel_shape);
    const rates::CompiledRatesWorkload compiled =
        rates::compile_swap_workload(curve, swap, model, config.active_inputs);
    rates::CompiledPathWorkspace compiled_workspace(compiled);

    std::vector<double> normals(prepared.steps(), 0.0);
    for (std::size_t step = 0; step < normals.size(); ++step) {
      normals[step] =
          0.35 * std::sin(static_cast<double>(step) * 0.73) -
          0.15 * std::cos(static_cast<double>(step) * 0.19);
    }

    const double fixed_price = rates::fixed_topology_path_value(
        prepared, kernel_shape, normals, fixed_workspace);
    const double fixed_aad = rates::fixed_topology_path_value_and_gradient(
        prepared, kernel_shape, normals, fixed_workspace);
    const double compiled_price =
        rates::compiled_swap_path_value(
            compiled, normals.data(), compiled_workspace);
    const double compiled_aad =
        rates::compiled_swap_path_value_and_gradient(
            compiled, normals.data(), compiled_workspace);

    REQUIRE_NEAR(compiled_price, fixed_price, 1.0e-14);
    REQUIRE_NEAR(compiled_aad, fixed_aad, 1.0e-14);
    REQUIRE_TRUE(compiled_workspace.gradient.size() ==
                 fixed_workspace.gradient.size());
    for (std::size_t i = 0; i < fixed_workspace.gradient.size(); ++i) {
      REQUIRE_NEAR(compiled_workspace.gradient[i],
                   fixed_workspace.gradient[i], 1.0e-13);
    }
  }
}

void test_compiled_swap_scalar_mc_matches_fixed_topology() {
  announce_test("compiled swap scalar MC matches fixed topology");

  const rates::CurveDefinition curve =
      rates::make_upward_curve(5.0, 8, 0.025, 0.042);
  const rates::FixedFloatSwap swap{1.0, 0.036, 5.0, 1.0, true};
  const rates::ShortRateModel model{0.012, 0.04, 12};
  const mc::McRunConfig config{257, 20260510, 5, 512};
  const rates::PreparedSwapMcWorkload prepared =
      mc::prepare_swap_mc_workload(curve, swap, model, config);
  const rates::PreparedSwapKernelShape kernel_shape(prepared);

  mc::SobolNormalRng fixed_rng;
  rates::FixedSwapAadWorkspace fixed_workspace(prepared, kernel_shape);
  const mc::McResult fixed = rates::fixed_topology_aad_range(
      prepared, kernel_shape, config, 0, config.paths, fixed_rng, fixed_workspace);

  const rates::CompiledRatesWorkload compiled =
      rates::compile_swap_workload(curve, swap, model, config.active_inputs);
  const mc::McResult compiled_result =
      compiled_swap_aad_range(compiled, config, 0, config.paths);

  REQUIRE_NEAR(compiled_result.price, fixed.price, 1.0e-14);
  REQUIRE_NEAR(compiled_result.standard_error, fixed.standard_error, 1.0e-14);
  REQUIRE_TRUE(compiled_result.gradients.size() == fixed.gradients.size());
  for (std::size_t i = 0; i < fixed.gradients.size(); ++i) {
    REQUIRE_NEAR(compiled_result.gradients[i], fixed.gradients[i], 1.0e-13);
  }
}

void test_compiled_swap_batch4_matches_scalar_paths() {
  announce_test("compiled swap batch4 matches scalar paths");

#if defined(RATES_AAD_ENABLE_AVX2)
  const rates::CurveDefinition curve =
      rates::make_upward_curve(5.0, 8, 0.025, 0.042);
  const rates::FixedFloatSwap swap{1.0, 0.036, 5.0, 1.0, true};
  const rates::ShortRateModel model{0.012, 0.04, 12};
  const rates::CompiledRatesWorkload compiled =
      rates::compile_swap_workload(curve, swap, model, 5);
  rates::CompiledPathWorkspace scalar_workspace(compiled);
  rates::CompiledPathBatch4Workspace batch_workspace(compiled);

  std::vector<double> scalar_normals(compiled.grid.steps, 0.0);
  for (std::size_t step = 0; step < compiled.grid.steps; ++step) {
    for (std::size_t lane = 0; lane < 4; ++lane) {
      batch_workspace.normals[step * 4 + lane] =
          0.30 * std::sin(static_cast<double>(step + 1) *
                          static_cast<double>(lane + 1) * 0.17) -
          0.20 * std::cos(static_cast<double>(step + 3) *
                          static_cast<double>(lane + 2) * 0.11);
    }
  }

  rates::compiled_swap_batch4_path_values_and_gradients(
      compiled, batch_workspace);

  for (std::size_t lane = 0; lane < 4; ++lane) {
    for (std::size_t step = 0; step < compiled.grid.steps; ++step) {
      scalar_normals[step] = batch_workspace.normals[step * 4 + lane];
    }
    const double scalar_pv = rates::compiled_swap_path_value_and_gradient(
        compiled, scalar_normals.data(), scalar_workspace);
    REQUIRE_NEAR(batch_workspace.pv[lane], scalar_pv, 2.0e-13);
    for (std::size_t i = 0; i < compiled.active_inputs; ++i) {
      REQUIRE_NEAR(batch_workspace.gradient[i * 4 + lane],
                   scalar_workspace.gradient[i], 2.0e-12);
    }
  }
#else
  REQUIRE_TRUE(true);
#endif
}

void test_compiled_runner_matches_scalar_range_and_fixed_topology() {
  announce_test("compiled runner matches scalar range and fixed topology");

  const rates::CurveDefinition curve =
      rates::make_upward_curve(5.0, 8, 0.025, 0.042);
  const rates::FixedFloatSwap swap{1.0, 0.036, 5.0, 1.0, true};
  const rates::ShortRateModel model{0.012, 0.04, 12};
  const mc::McRunConfig config{515, 20260510, 5, 512};
  const rates::PreparedSwapMcWorkload prepared =
      mc::prepare_swap_mc_workload(curve, swap, model, config);
  const rates::PreparedSwapKernelShape kernel_shape(prepared);
  const rates::CompiledRatesWorkload compiled =
      rates::compile_swap_workload(curve, swap, model, config.active_inputs);

  mc::SobolNormalRng fixed_rng;
  rates::FixedSwapAadWorkspace fixed_workspace(prepared, kernel_shape);
  const mc::McResult fixed = rates::fixed_topology_aad_range(
      prepared, kernel_shape, config, 0, config.paths, fixed_rng, fixed_workspace);

  const mc::McResult scalar =
      compiled_swap_aad_range(compiled, config, 0, config.paths);

  rates::CompiledRatesMcRunner<mc::SobolNormalRng> runner(3, compiled);
  const mc::McResult parallel = runner.price_aad(compiled, config);
  const mc::McResult price_only = runner.price_only(compiled, config);

  REQUIRE_NEAR(parallel.price, scalar.price, 1.0e-14);
  REQUIRE_NEAR(parallel.standard_error, scalar.standard_error, 1.0e-14);
  REQUIRE_NEAR(parallel.average_tape_nodes, 0.0, 0.0);
  REQUIRE_NEAR(price_only.price, fixed.price, 1.0e-14);
  REQUIRE_TRUE(price_only.gradients.empty());
  REQUIRE_TRUE(parallel.gradients.size() == fixed.gradients.size());
  for (std::size_t i = 0; i < fixed.gradients.size(); ++i) {
    REQUIRE_NEAR(parallel.gradients[i], fixed.gradients[i], 1.0e-13);
  }
}

void test_compiled_runner_reuse_and_thread_determinism() {
  announce_test("compiled runner reuse and thread determinism");

  const rates::CurveDefinition curve =
      rates::make_upward_curve(7.0, 9, 0.022, 0.044);
  const rates::FixedFloatSwap swap{1.25, 0.035, 7.0, 0.5, false};
  const rates::ShortRateModel model{0.010, 0.035, 12};
  const mc::McRunConfig config{777, 20260510, 6, 512};
  const rates::CompiledRatesWorkload compiled =
      rates::compile_swap_workload(curve, swap, model, config.active_inputs);

  rates::CompiledRatesMcRunner<mc::SobolNormalRng> runner(3, compiled);
  const std::vector<std::thread::id> ids_before = runner.worker_ids();
  const mc::McResult first = runner.price_aad(compiled, config);
  const std::size_t capacity_after_first = runner.workspace_capacity_bytes();
  const mc::McResult second = runner.price_aad(compiled, config);
  const std::size_t capacity_after_second = runner.workspace_capacity_bytes();
  const std::vector<std::thread::id> ids_after = runner.worker_ids();

  REQUIRE_TRUE(ids_before == ids_after);
  REQUIRE_TRUE(capacity_after_first == capacity_after_second);
  REQUIRE_NEAR(first.price, second.price, 1.0e-14);
  for (std::size_t i = 0; i < first.gradients.size(); ++i) {
    REQUIRE_NEAR(first.gradients[i], second.gradients[i], 1.0e-13);
  }

  const mc::McResult one_thread =
      rates::CompiledRatesMcRunner<mc::SobolNormalRng>(1, compiled)
          .price_aad(compiled, config);
  const mc::McResult two_threads =
      rates::CompiledRatesMcRunner<mc::SobolNormalRng>(2, compiled)
          .price_aad(compiled, config);
  const mc::McResult free_function =
      rates::compiled_rates_aad_parallel(compiled, config, 3);

  REQUIRE_NEAR(one_thread.price, first.price, 1.0e-14);
  REQUIRE_NEAR(two_threads.price, first.price, 1.0e-14);
  REQUIRE_NEAR(free_function.price, first.price, 1.0e-14);
  for (std::size_t i = 0; i < first.gradients.size(); ++i) {
    REQUIRE_NEAR(one_thread.gradients[i], first.gradients[i], 1.0e-13);
    REQUIRE_NEAR(two_threads.gradients[i], first.gradients[i], 1.0e-13);
    REQUIRE_NEAR(free_function.gradients[i], first.gradients[i], 1.0e-13);
  }
}

void test_compile_european_swaption_workload_matches_prepared_tables() {
  announce_test("compile European swaption workload matches prepared tables");

  const rates::CurveDefinition curve =
      rates::make_upward_curve(10.0, 10, 0.025, 0.0475);
  const rates::FixedFloatSwap underlying{1.0, 0.038, 10.0, 1.0, true};
  const rates::EuropeanSwaption swaption{underlying, 5.0};
  const rates::ShortRateModel model{0.012, 0.04, 12};
  const mc::McRunConfig config{128, 20260510, 10, 768};
  const rates::PreparedEuropeanSwaptionMcWorkload prepared(
      curve, swaption, model, config.active_inputs, config.tape_reserve_nodes);
  const rates::CompiledRatesWorkload compiled =
      rates::compile_european_swaption_workload(
          curve, swaption, model, config.active_inputs);

  REQUIRE_TRUE(compiled.active_inputs == prepared.active_inputs());
  REQUIRE_TRUE(compiled.grid.steps == prepared.steps());
  REQUIRE_NEAR(compiled.grid.dt, prepared.dt(), 0.0);
  REQUIRE_TRUE(compiled.grid.times == prepared.observation_times());
  REQUIRE_TRUE(compiled.cashflows.size() == prepared.observations());
  REQUIRE_TRUE(compiled.exercises.size() == 1);
  REQUIRE_TRUE(compiled.exercises.front().event_step ==
               prepared.observation_step_indices().front());
  REQUIRE_TRUE(compiled.exercises.front().first_underlying_cashflow == 0);
  REQUIRE_TRUE(compiled.exercises.front().underlying_cashflow_count ==
               prepared.observations());

  for (std::size_t observation = 0; observation < prepared.observations();
       ++observation) {
    REQUIRE_TRUE(compiled.grid.step_index[observation] ==
                 prepared.observation_step_indices()[observation]);
    REQUIRE_TRUE(compiled.cashflows[observation].event_step ==
                 prepared.observation_step_indices()[observation]);
    REQUIRE_NEAR(compiled.cashflows[observation].amount,
                 prepared.df_adjoints()[observation], 0.0);
  }
  for (std::size_t step = 0; step < prepared.steps(); ++step) {
    REQUIRE_TRUE(compiled.grid.first_event_at_step[step] ==
                 prepared.observation_run_start()[step]);
    REQUIRE_TRUE(compiled.grid.event_count_at_step[step] ==
                 prepared.observation_run_count()[step]);
    REQUIRE_NEAR(compiled.curve_steps.zero_rate[step],
                 prepared.step_zero_rates()[step], 0.0);
  }
}

void test_compiled_european_swaption_scalar_pathwise_matches_fixed_topology() {
  announce_test("compiled European swaption scalar pathwise matches fixed topology");

  const rates::CurveDefinition curve =
      rates::make_upward_curve(10.0, 10, 0.025, 0.0475);
  const rates::ShortRateModel model{0.012, 0.04, 12};
  const mc::McRunConfig config{128, 20260510, 10, 768};

  for (bool receive_float : {true, false}) {
    const rates::FixedFloatSwap underlying{1.0, 0.038, 10.0, 1.0,
                                           receive_float};
    const rates::EuropeanSwaption swaption{underlying, 5.0};
    const rates::PreparedEuropeanSwaptionMcWorkload prepared(
        curve, swaption, model, config.active_inputs, config.tape_reserve_nodes);
    rates::FixedSwaptionAadWorkspace fixed_workspace(prepared);
    const rates::CompiledRatesWorkload compiled =
        rates::compile_european_swaption_workload(
            curve, swaption, model, config.active_inputs);
    rates::CompiledPathWorkspace compiled_workspace(compiled);

    std::vector<double> normals(prepared.steps(), 0.0);
    for (std::size_t step = 0; step < normals.size(); ++step) {
      normals[step] =
          0.25 * std::sin(static_cast<double>(step) * 0.41) -
          0.10 * std::cos(static_cast<double>(step) * 0.23);
    }

    const double fixed = rates::fixed_swaption_path_value_and_gradient(
        prepared, normals, fixed_workspace);
    const double compiled_pv =
        rates::compiled_european_swaption_path_value_and_gradient(
            compiled, normals.data(), compiled_workspace);

    REQUIRE_NEAR(compiled_pv, fixed, 1.0e-13);
    REQUIRE_TRUE(compiled_workspace.gradient.size() ==
                 fixed_workspace.gradient.size());
    for (std::size_t i = 0; i < fixed_workspace.gradient.size(); ++i) {
      REQUIRE_NEAR(compiled_workspace.gradient[i],
                   fixed_workspace.gradient[i], 1.0e-12);
    }
  }
}

void test_compiled_european_swaption_batch4_matches_scalar_paths() {
  announce_test("compiled European swaption batch4 matches scalar paths");

#if defined(RATES_AAD_ENABLE_AVX2)
  const rates::CurveDefinition curve =
      rates::make_upward_curve(10.0, 10, 0.025, 0.0475);
  const rates::FixedFloatSwap underlying{1.0, 0.038, 10.0, 1.0, true};
  const rates::EuropeanSwaption swaption{underlying, 5.0};
  const rates::ShortRateModel model{0.012, 0.04, 12};
  const rates::CompiledRatesWorkload compiled =
      rates::compile_european_swaption_workload(curve, swaption, model, 10);
  rates::CompiledPathWorkspace scalar_workspace(compiled);
  rates::CompiledPathBatch4Workspace batch_workspace(compiled);

  std::vector<double> scalar_normals(compiled.grid.steps, 0.0);
  for (std::size_t step = 0; step < compiled.grid.steps; ++step) {
    for (std::size_t lane = 0; lane < 4; ++lane) {
      batch_workspace.normals[step * 4 + lane] =
          0.22 * std::sin(static_cast<double>(step + 2) *
                          static_cast<double>(lane + 1) * 0.13) -
          0.18 * std::cos(static_cast<double>(step + 5) *
                          static_cast<double>(lane + 3) * 0.07);
    }
  }

  rates::compiled_european_swaption_batch4_path_values_and_gradients(
      compiled, batch_workspace);

  for (std::size_t lane = 0; lane < 4; ++lane) {
    for (std::size_t step = 0; step < compiled.grid.steps; ++step) {
      scalar_normals[step] = batch_workspace.normals[step * 4 + lane];
    }
    const double scalar_pv =
        rates::compiled_european_swaption_path_value_and_gradient(
            compiled, scalar_normals.data(), scalar_workspace);
    REQUIRE_NEAR(batch_workspace.pv[lane], scalar_pv, 2.0e-13);
    for (std::size_t i = 0; i < compiled.active_inputs; ++i) {
      REQUIRE_NEAR(batch_workspace.gradient[i * 4 + lane],
                   scalar_workspace.gradient[i], 2.0e-12);
    }
  }
#else
  REQUIRE_TRUE(true);
#endif
}

void test_compiled_european_swaption_runner_matches_fixed_topology() {
  announce_test("compiled European swaption runner matches fixed topology");

  const rates::CurveDefinition curve =
      rates::make_upward_curve(10.0, 10, 0.025, 0.0475);
  const rates::FixedFloatSwap underlying{1.0, 0.038, 10.0, 1.0, true};
  const rates::EuropeanSwaption swaption{underlying, 5.0};
  const rates::ShortRateModel model{0.012, 0.04, 12};
  const mc::McRunConfig config{1027, 20260510, 10, 768};
  const rates::PreparedEuropeanSwaptionMcWorkload prepared(
      curve, swaption, model, config.active_inputs, config.tape_reserve_nodes);
  const rates::CompiledRatesWorkload compiled =
      rates::compile_european_swaption_workload(
          curve, swaption, model, config.active_inputs);

  const mc::McResult fixed =
      rates::fixed_swaption_aad_parallel(prepared, config, 3);
  const mc::McResult scalar =
      compiled_swaption_aad_range(compiled, config, 0, config.paths);
  rates::CompiledRatesMcRunner<mc::SobolNormalRng> runner(3, compiled);
  const mc::McResult parallel = runner.price_aad(compiled, config);
  const mc::McResult price_only = runner.price_only(compiled, config);

  REQUIRE_NEAR(scalar.price, fixed.price, 1.0e-13);
  REQUIRE_NEAR(parallel.price, fixed.price, 1.0e-13);
  REQUIRE_NEAR(price_only.price, fixed.price, 1.0e-13);
  REQUIRE_TRUE(price_only.gradients.empty());
  REQUIRE_TRUE(parallel.gradients.size() == fixed.gradients.size());
  for (std::size_t i = 0; i < fixed.gradients.size(); ++i) {
    REQUIRE_NEAR(scalar.gradients[i], fixed.gradients[i], 1.0e-12);
    REQUIRE_NEAR(parallel.gradients[i], fixed.gradients[i], 1.0e-12);
  }
  REQUIRE_NEAR(parallel.average_tape_nodes, 0.0, 0.0);
}

void test_compiled_swap_portfolio_matches_sum_of_individual_swaps() {
  announce_test("compiled swap portfolio matches sum of individual swaps");

  const rates::CurveDefinition curve =
      rates::make_upward_curve(6.0, 9, 0.023, 0.044);
  const rates::ShortRateModel model{0.011, 0.037, 12};
  const std::size_t active_inputs = 7;
  const std::vector<rates::FixedFloatSwap> swaps{
      rates::FixedFloatSwap{1.0, 0.035, 5.0, 1.0, true},
      rates::FixedFloatSwap{1.5, 0.037, 6.0, 0.5, false},
      rates::FixedFloatSwap{0.8, 0.034, 4.0, 1.0, true}};
  const std::vector<std::uint32_t> netting_sets{0, 1, 0};
  const rates::CompiledRatesWorkload portfolio =
      rates::compile_swap_portfolio_workload(
          curve, swaps, netting_sets, model, active_inputs);
  rates::CompiledPortfolioPathWorkspace portfolio_workspace(portfolio);

  std::vector<double> normals(portfolio.grid.steps, 0.0);
  for (std::size_t step = 0; step < normals.size(); ++step) {
    normals[step] =
        0.20 * std::sin(static_cast<double>(step) * 0.31) -
        0.12 * std::cos(static_cast<double>(step) * 0.17);
  }

  const double portfolio_pv =
      rates::compiled_swap_portfolio_path_value_and_gradient(
          portfolio, normals.data(), portfolio_workspace);

  double sum_pv = 0.0;
  std::vector<double> sum_gradient(active_inputs, 0.0);
  for (const rates::FixedFloatSwap& swap : swaps) {
    const rates::CompiledRatesWorkload single =
        rates::compile_swap_workload(curve, swap, model, active_inputs);
    rates::CompiledPathWorkspace single_workspace(single);
    std::vector<double> single_normals(single.grid.steps, 0.0);
    for (std::size_t step = 0; step < single.grid.steps; ++step) {
      single_normals[step] = normals[step];
    }
    const double pv = rates::compiled_swap_path_value_and_gradient(
        single, single_normals.data(), single_workspace);
    sum_pv += pv;
    for (std::size_t i = 0; i < active_inputs; ++i) {
      sum_gradient[i] += single_workspace.gradient[i];
    }
  }

  REQUIRE_NEAR(portfolio_pv, sum_pv, 1.0e-13);
  REQUIRE_TRUE(portfolio_workspace.gradient.size() == sum_gradient.size());
  for (std::size_t i = 0; i < sum_gradient.size(); ++i) {
    REQUIRE_NEAR(portfolio_workspace.gradient[i], sum_gradient[i], 1.0e-12);
  }
}

void test_compiled_netted_exposure_offsets_opposite_swaps() {
  announce_test("compiled netted exposure offsets opposite swaps");

  const rates::CurveDefinition curve =
      rates::make_upward_curve(5.0, 8, 0.025, 0.042);
  const rates::ShortRateModel model{0.012, 0.04, 12};
  const std::vector<rates::FixedFloatSwap> swaps{
      rates::FixedFloatSwap{1.0, 0.036, 5.0, 1.0, true},
      rates::FixedFloatSwap{1.0, 0.036, 5.0, 1.0, false}};
  const std::vector<double> exposure_times{2.0};

  const rates::CompiledRatesWorkload netted =
      rates::compile_swap_portfolio_workload(
          curve, swaps, std::vector<std::uint32_t>{0, 0}, model, 5,
          exposure_times);
  const rates::CompiledRatesWorkload unnetted =
      rates::compile_swap_portfolio_workload(
          curve, swaps, std::vector<std::uint32_t>{0, 1}, model, 5,
          exposure_times);
  rates::CompiledPortfolioPathWorkspace netted_workspace(netted);
  rates::CompiledPortfolioPathWorkspace unnetted_workspace(unnetted);

  std::vector<double> normals(netted.grid.steps, 0.0);
  for (std::size_t step = 0; step < normals.size(); ++step) {
    normals[step] =
        0.15 * std::sin(static_cast<double>(step) * 0.29) -
        0.10 * std::cos(static_cast<double>(step) * 0.13);
  }

  const double netted_exposure =
      rates::compiled_netted_exposure_path_value_and_gradient(
          netted, normals.data(), netted_workspace);
  const double unnetted_exposure =
      rates::compiled_netted_exposure_path_value_and_gradient(
          unnetted, normals.data(), unnetted_workspace);

  REQUIRE_NEAR(netted_exposure, 0.0, 1.0e-13);
  REQUIRE_TRUE(unnetted_exposure > 0.0);
  for (double gradient : netted_workspace.gradient) {
    REQUIRE_NEAR(gradient, 0.0, 1.0e-13);
  }
}

void test_compiled_bermudan_single_exercise_matches_european_swaption() {
  announce_test("compiled Bermudan single exercise matches European swaption");

  const rates::CurveDefinition curve =
      rates::make_upward_curve(10.0, 10, 0.025, 0.0475);
  const rates::FixedFloatSwap underlying{1.0, 0.038, 10.0, 1.0, true};
  const rates::ShortRateModel model{0.012, 0.04, 12};
  const rates::FrozenExercisePolicy policy{
      rates::LsmBasis::Constant, std::vector<double>{0.0}, 1, 1.0e-10};
  const rates::BermudanSwaption bermudan{
      underlying, std::vector<double>{5.0}, policy};
  const rates::EuropeanSwaption european{underlying, 5.0};
  const mc::McRunConfig config{384, 20260510, 10, 768};

  const rates::CompiledRatesWorkload bermudan_workload =
      rates::compile_bermudan_swaption_workload(
          curve, bermudan, model, config.active_inputs);
  const rates::CompiledRatesWorkload european_workload =
      rates::compile_european_swaption_workload(
          curve, european, model, config.active_inputs);

  rates::BermudanDiagnostics diagnostics;
  const mc::McResult bermudan_result =
      rates::compiled_bermudan_swaption_aad_range(
          bermudan_workload, policy, config, 0, config.paths, &diagnostics);
  const mc::McResult european_result =
      compiled_swaption_aad_range(european_workload, config, 0, config.paths);

  REQUIRE_NEAR(bermudan_result.price, european_result.price, 1.0e-13);
  REQUIRE_TRUE(bermudan_result.gradients.size() ==
               european_result.gradients.size());
  for (std::size_t i = 0; i < bermudan_result.gradients.size(); ++i) {
    REQUIRE_NEAR(bermudan_result.gradients[i],
                 european_result.gradients[i], 1.0e-12);
  }
  REQUIRE_TRUE(diagnostics.paths == config.paths);
}

void test_compiled_bermudan_policy_is_seed_deterministic() {
  announce_test("compiled Bermudan frozen policy is seed deterministic");

  const rates::CurveDefinition curve =
      rates::make_upward_curve(10.0, 10, 0.025, 0.0475);
  const rates::FixedFloatSwap underlying{1.0, 0.030, 10.0, 1.0, true};
  const rates::ShortRateModel model{0.012, 0.04, 12};
  const std::vector<double> exercises{3.0, 5.0, 7.0};
  const rates::FrozenExercisePolicy policy{
      rates::LsmBasis::Intrinsic,
      std::vector<double>{
          0.015, 0.25,
          0.010, 0.20,
          0.000, 0.00},
      2, 1.0e-4};
  const rates::BermudanSwaption bermudan{underlying, exercises, policy};
  const mc::McRunConfig config{257, 20260510, 6, 768};
  const rates::CompiledRatesWorkload workload =
      rates::compile_bermudan_swaption_workload(
          curve, bermudan, model, config.active_inputs);

  rates::BermudanDiagnostics first_diagnostics;
  rates::BermudanDiagnostics second_diagnostics;
  const mc::McResult first = rates::compiled_bermudan_swaption_aad_range(
      workload, policy, config, 0, config.paths, &first_diagnostics);
  const mc::McResult second = rates::compiled_bermudan_swaption_aad_range(
      workload, policy, config, 0, config.paths, &second_diagnostics);

  REQUIRE_NEAR(first.price, second.price, 0.0);
  REQUIRE_TRUE(first_diagnostics.paths == second_diagnostics.paths);
  REQUIRE_TRUE(first_diagnostics.exercised_paths ==
               second_diagnostics.exercised_paths);
  REQUIRE_TRUE(first_diagnostics.near_boundary_paths ==
               second_diagnostics.near_boundary_paths);
  REQUIRE_TRUE(first_diagnostics.exercise_rate() >= 0.0);
  REQUIRE_TRUE(first_diagnostics.near_boundary_rate() >= 0.0);
  for (std::size_t i = 0; i < first.gradients.size(); ++i) {
    REQUIRE_NEAR(first.gradients[i], second.gradients[i], 0.0);
  }
}

void test_compiled_bermudan_gradient_matches_bump_small_case() {
  announce_test("compiled Bermudan gradient matches bump small case");

  const rates::CurveDefinition curve =
      rates::make_upward_curve(6.0, 6, 0.025, 0.040);
  const rates::FixedFloatSwap underlying{1.0, 0.005, 6.0, 1.0, true};
  const rates::ShortRateModel model{0.005, 0.03, 8};
  const std::vector<double> exercises{3.0, 5.0};
  const rates::FrozenExercisePolicy policy{
      rates::LsmBasis::Constant, std::vector<double>{-1.0, -1.0}, 1,
      1.0e-8};
  const rates::BermudanSwaption bermudan{underlying, exercises, policy};
  const mc::McRunConfig config{128, 20260510, 3, 512};
  const rates::CompiledRatesWorkload workload =
      rates::compile_bermudan_swaption_workload(
          curve, bermudan, model, config.active_inputs);

  rates::BermudanDiagnostics diagnostics;
  const mc::McResult aad = rates::compiled_bermudan_swaption_aad_range(
      workload, policy, config, 0, config.paths, &diagnostics);
  REQUIRE_TRUE(diagnostics.near_boundary_paths == 0);

  const double bump = 1.0e-5;
  for (std::size_t i = 0; i < config.active_inputs; ++i) {
    rates::CurveDefinition up = curve;
    rates::CurveDefinition down = curve;
    up.zero_rates[i] += bump;
    down.zero_rates[i] -= bump;
    const rates::CompiledRatesWorkload up_workload =
        rates::compile_bermudan_swaption_workload(
            up, bermudan, model, config.active_inputs);
    const rates::CompiledRatesWorkload down_workload =
        rates::compile_bermudan_swaption_workload(
            down, bermudan, model, config.active_inputs);
    const double up_price = rates::compiled_bermudan_swaption_aad_range(
                                up_workload, policy, config, 0, config.paths)
                                .price;
    const double down_price = rates::compiled_bermudan_swaption_aad_range(
                                  down_workload, policy, config, 0, config.paths)
                                  .price;
    const double fd = (up_price - down_price) / (2.0 * bump);
    REQUIRE_NEAR(aad.gradients[i], fd, 2.0e-8);
  }
}

void test_sobol_current_path_normal_matches_materialized_normals() {
  announce_test("Sobol current path normal matches materialized normals");

  constexpr std::size_t steps = 17;
  constexpr std::size_t paths = 9;
  constexpr std::uint64_t seed = 20260510;
  mc::SobolNormalRng materialized_rng;
  mc::SobolNormalRng fused_rng;
  materialized_rng.begin_path_range(seed, 0, paths, steps);
  fused_rng.begin_path_range(seed, 0, paths, steps);
  std::vector<double> normals(steps, 0.0);

  for (std::size_t path = 0; path < paths; ++path) {
    materialized_rng.next_path_normals(normals.data());
    for (std::size_t step = 0; step < steps; ++step) {
      REQUIRE_NEAR(fused_rng.current_path_normal(step),
                   normals[step], 0.0);
    }
    fused_rng.advance_path();
  }
}

void test_compiled_swap_fused_rng_matches_materialized_path() {
  announce_test("compiled swap fused RNG matches materialized path");

  const rates::CurveDefinition curve =
      rates::make_upward_curve(5.0, 8, 0.025, 0.042);
  const rates::FixedFloatSwap swap{1.0, 0.036, 5.0, 1.0, true};
  const rates::ShortRateModel model{0.012, 0.04, 12};
  const mc::McRunConfig config{19, 20260510, 5, 512};
  const rates::CompiledRatesWorkload workload =
      rates::compile_swap_workload(curve, swap, model, config.active_inputs);

  mc::SobolNormalRng materialized_rng;
  mc::SobolNormalRng fused_rng;
  materialized_rng.begin_path_range(
      config.seed, 0, config.paths, workload.grid.steps);
  fused_rng.begin_path_range(config.seed, 0, config.paths, workload.grid.steps);
  std::vector<double> normals(workload.grid.steps, 0.0);
  rates::CompiledPathWorkspace materialized_workspace(workload);
  rates::CompiledPathWorkspace fused_workspace(workload);

  for (std::size_t path = 0; path < config.paths; ++path) {
    materialized_rng.next_path_normals(normals.data());
    const double materialized =
        rates::compiled_swap_path_value_and_gradient(
            workload, normals.data(), materialized_workspace);
    const double fused =
        rates::compiled_swap_path_value_and_gradient_fused_rng(
            workload, fused_rng, fused_workspace);
    REQUIRE_NEAR(fused, materialized, 0.0);
    for (std::size_t i = 0; i < workload.active_inputs; ++i) {
      REQUIRE_NEAR(fused_workspace.gradient[i],
                   materialized_workspace.gradient[i], 0.0);
    }
  }
}

void test_compiled_swap_fused_rng_mc_matches_materialized_mc() {
  announce_test("compiled swap fused RNG MC matches materialized MC");

  const rates::CurveDefinition curve =
      rates::make_upward_curve(5.0, 8, 0.025, 0.042);
  const rates::FixedFloatSwap swap{1.0, 0.036, 5.0, 1.0, true};
  const rates::ShortRateModel model{0.012, 0.04, 12};
  const mc::McRunConfig config{257, 20260510, 5, 512};
  const rates::CompiledRatesWorkload workload =
      rates::compile_swap_workload(curve, swap, model, config.active_inputs);

  const mc::McResult materialized =
      compiled_swap_aad_range(workload, config, 0, config.paths);
  const mc::McResult fused =
      rates::compiled_swap_aad_fused_range(workload, config, 0, config.paths);

  REQUIRE_NEAR(fused.price, materialized.price, 0.0);
  REQUIRE_NEAR(fused.standard_error, materialized.standard_error, 0.0);
  REQUIRE_TRUE(fused.gradients.size() == materialized.gradients.size());
  for (std::size_t i = 0; i < fused.gradients.size(); ++i) {
    REQUIRE_NEAR(fused.gradients[i], materialized.gradients[i], 0.0);
  }
}

void test_sparse_path_zero_vol_reproduces_curve_discounts() {
  announce_test("sparse path zero-vol reproduces curve discounts");

  const rates::CurveDefinition curve =
      rates::make_upward_curve(10.0, 10, 0.02, 0.04);
  const rates::ShortRateModel model{0.0, 0.03, 12};
  const std::vector<double> requested{0.5, 1.0, 2.75, 7.0, 10.0};
  const rates::SparsePathData path =
      rates::make_sparse_path_data(curve, model, curve.zero_rates.size(),
                                   requested);
  std::vector<double> normals(path.grid.sobol_dimension(), 0.0);
  std::vector<double> dfs;
  rates::sparse_path_forward_discount_factors(path, normals.data(), dfs);
  const rates::ZeroCurve<double> zero_curve(curve.times, curve.zero_rates);

  REQUIRE_TRUE(dfs.size() == path.grid.times.size());
  for (std::size_t i = 0; i < path.grid.times.size(); ++i) {
    REQUIRE_NEAR(dfs[i], zero_curve.discount(path.grid.times[i]), 1.0e-13);
  }
}

void test_sparse_path_curve_adjoint_matches_bump() {
  announce_test("sparse path curve adjoint matches bump");

  rates::CurveDefinition curve =
      rates::make_upward_curve(5.0, 5, 0.02, 0.035);
  const rates::ShortRateModel model{0.0, 0.03, 12};
  const std::vector<double> requested{1.0, 2.0, 3.0, 5.0};
  const rates::SparsePathData path =
      rates::make_sparse_path_data(curve, model, curve.zero_rates.size(),
                                   requested);
  std::vector<double> normals(path.grid.sobol_dimension(), 0.0);
  std::vector<double> dfs;
  rates::sparse_path_forward_discount_factors(path, normals.data(), dfs);

  std::vector<double> df_adjoints(path.grid.times.size(), 0.0);
  for (std::size_t i = 1; i < df_adjoints.size(); ++i) {
    df_adjoints[i] = 0.1 * static_cast<double>(i);
  }
  std::vector<double> log_df_adjoints(path.grid.times.size(), 0.0);
  std::vector<double> gradient(path.active_inputs, 0.0);

  rates::sparse_path_reverse_zero_rate_adjoints(
      path, dfs, df_adjoints, log_df_adjoints, gradient);

  const auto value = [&](const rates::CurveDefinition& c) {
    const rates::SparsePathData bumped =
        rates::make_sparse_path_data(c, model, c.zero_rates.size(), requested);
    std::vector<double> bumped_dfs;
    rates::sparse_path_forward_discount_factors(
        bumped, normals.data(), bumped_dfs);
    double total = 0.0;
    for (std::size_t i = 0; i < df_adjoints.size(); ++i) {
      total += df_adjoints[i] * bumped_dfs[i];
    }
    return total;
  };

  const double bump = 1.0e-6;
  for (std::size_t i = 0; i < curve.zero_rates.size(); ++i) {
    rates::CurveDefinition up = curve;
    rates::CurveDefinition down = curve;
    up.zero_rates[i] += bump;
    down.zero_rates[i] -= bump;
    const double fd = (value(up) - value(down)) / (2.0 * bump);
    REQUIRE_NEAR(gradient[i], fd, 1.0e-8);
  }
}
