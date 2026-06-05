#include <algorithm>
#include <thread>
#include <vector>

#include "rates/engines/dynamic_aad/path_runner.hpp"
#include "rng/sobol_normal.hpp"
#include "rates/curves/curve.hpp"
#include "rates/models/short_rate_model.hpp"
#include "rates/instruments/swap.hpp"
#include "tests/test_util.hpp"

namespace {

rates::PreparedSwapMcWorkload test_workload(const rates::CurveDefinition& curve,
                                            const rates::FixedFloatSwap& swap,
                                            const rates::ShortRateModel& model,
                                            const mc::McRunConfig& config) {
  return mc::prepare_swap_mc_workload(curve, swap, model, config);
}

void require_result_near(const mc::McResult& lhs, const mc::McResult& rhs) {
  REQUIRE_NEAR(lhs.price, rhs.price, 1.0e-15);
  REQUIRE_TRUE(lhs.gradients.size() == rhs.gradients.size());
  for (std::size_t i = 0; i < lhs.gradients.size(); ++i) {
    REQUIRE_NEAR(lhs.gradients[i], rhs.gradients[i], 1.0e-15);
  }
}

}  // namespace

void test_parallel_consistency_placeholder() {
  announce_test("parallel consistency");

  const rates::CurveDefinition curve = rates::make_upward_curve(5.0, 8, 0.025, 0.042);
  const rates::FixedFloatSwap swap{1.0, 0.036, 5.0, 1.0, true};
  const rates::ShortRateModel model{0.012, 0.04, 12};
  const mc::McRunConfig config{400, 20240509, 5, 512};
  const rates::PreparedSwapMcWorkload workload = test_workload(curve, swap, model, config);
  const std::size_t logical_threads = mc::logical_thread_count();
  const std::size_t estimated_physical_threads =
      mc::estimated_physical_thread_count();
  const std::size_t default_threads = mc::default_thread_count();
  REQUIRE_TRUE(logical_threads >= 1);
  REQUIRE_TRUE(estimated_physical_threads >= 1);
  REQUIRE_TRUE(estimated_physical_threads <= logical_threads);
  REQUIRE_TRUE(default_threads >= 1);
  REQUIRE_TRUE(default_threads <= logical_threads);

  mc::AadThreadWorkspace serial_workspace(workload);
  const mc::McResult serial =
      mc::price_aad_mc_range(workload, config, 0, config.paths, serial_workspace);

  const std::vector<std::size_t> thread_counts{
      1,
      2,
      3,
      estimated_physical_threads,
      default_threads,
      logical_threads};
  for (const std::size_t threads : thread_counts) {
    const mc::McResult parallel = mc::price_aad_mc_parallel(workload, config, threads);
    require_result_near(serial, parallel);
  }

  mc::ParallelMcRunner<> runner(3, workload.shape());
  const std::vector<std::thread::id> ids_before = runner.worker_ids();
  const mc::McResult runner_first = runner.price_aad(workload, config);
  const std::size_t footprint_after_first = runner.workspace_capacity_bytes();
  const mc::McResult runner_second = runner.price_aad(workload, config);
  const std::vector<std::thread::id> ids_after = runner.worker_ids();
  const std::size_t footprint_after_second = runner.workspace_capacity_bytes();
  require_result_near(serial, runner_first);
  require_result_near(serial, runner_second);
  REQUIRE_TRUE(ids_before == ids_after);
  REQUIRE_TRUE(footprint_after_first == footprint_after_second);

  const mc::McRunConfig passive_config{config.paths, config.seed, 0, config.tape_reserve_nodes};
  const rates::PreparedSwapMcWorkload passive_workload =
      test_workload(curve, swap, model, passive_config);
  mc::PassiveThreadWorkspace passive_workspace(passive_workload);
  const mc::McResult passive_serial =
      mc::price_only_mc_range(passive_workload, passive_config, 0,
                              passive_config.paths, passive_workspace);
  for (const std::size_t threads : thread_counts) {
    const mc::McResult passive_parallel =
        mc::price_only_mc_parallel(passive_workload, passive_config, threads);
    REQUIRE_NEAR(passive_serial.price, passive_parallel.price, 1.0e-15);
  }
}

void test_rng_path_determinism() {
  announce_test("RNG path determinism");

  mc::SobolNormalRng rng;
  std::vector<double> first(17);
  std::vector<double> second(17);
  std::vector<double> other(17);
  rng.reserve_dimension(first.size());
  rng.fill_path_normals(1234, 99, first.data(), first.size());
  rng.fill_path_normals(1234, 100, other.data(), other.size());
  rng.fill_path_normals(1234, 99, second.data(), second.size());

  for (std::size_t i = 0; i < first.size(); ++i) {
    REQUIRE_NEAR(first[i], second[i], 0.0);
  }
}

void test_workspace_preallocation_stability() {
  announce_test("workspace preallocation stability");

  const rates::CurveDefinition curve = rates::make_upward_curve(5.0, 8, 0.025, 0.042);
  const rates::FixedFloatSwap swap{1.0, 0.036, 5.0, 1.0, true};
  const rates::ShortRateModel model{0.012, 0.04, 12};
  const mc::McRunConfig config{128, 20240509, 5, 512};
  const rates::PreparedSwapMcWorkload workload = test_workload(curve, swap, model, config);

  mc::AadThreadWorkspace aad_workspace(workload);
  const std::size_t normals_capacity = aad_workspace.normals.capacity();
  const std::size_t zero_capacity = aad_workspace.zero_rates.capacity();
  const std::size_t discount_capacity = aad_workspace.discount_factors.capacity();
  const std::size_t gradient_capacity = aad_workspace.gradient.capacity();
  const std::size_t tape_capacity = aad_workspace.context.tape().capacity();

  (void)mc::price_aad_mc_range(workload, config, 0, config.paths, aad_workspace);
  REQUIRE_TRUE(aad_workspace.context.tape().topology_replay_enabled());
  (void)mc::price_aad_mc_range(workload, config, 0, config.paths, aad_workspace);
  REQUIRE_TRUE(aad_workspace.context.tape().topology_replay_enabled());
  rates::CurveDefinition bumped_curve = curve;
  bumped_curve.zero_rates[0] += 1.0e-4;
  const rates::PreparedSwapMcWorkload bumped_workload =
      test_workload(bumped_curve, swap, model, config);
  (void)mc::price_aad_mc_range(
      bumped_workload, config, 0, config.paths, aad_workspace);
  REQUIRE_TRUE(aad_workspace.context.tape().topology_replay_enabled());

  REQUIRE_TRUE(aad_workspace.normals.capacity() == normals_capacity);
  REQUIRE_TRUE(aad_workspace.zero_rates.capacity() == zero_capacity);
  REQUIRE_TRUE(aad_workspace.discount_factors.capacity() == discount_capacity);
  REQUIRE_TRUE(aad_workspace.gradient.capacity() == gradient_capacity);
  REQUIRE_TRUE(aad_workspace.context.tape().capacity() == tape_capacity);

  const mc::McRunConfig larger_tape_config{16, 20240509, 5, 4096};
  const rates::PreparedSwapMcWorkload larger_tape_workload =
      test_workload(curve, swap, model, larger_tape_config);
  REQUIRE_TRUE(larger_tape_workload.shape().tape_nodes >=
               larger_tape_config.tape_reserve_nodes);

  mc::AadThreadWorkspace resizable_workspace(workload);
  (void)mc::price_aad_mc_range(larger_tape_workload, larger_tape_config, 0,
                               larger_tape_config.paths, resizable_workspace);
  REQUIRE_TRUE(resizable_workspace.context.tape().capacity() >=
               larger_tape_config.tape_reserve_nodes);
}
