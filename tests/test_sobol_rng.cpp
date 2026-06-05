#include <algorithm>
#include <cstdint>
#include <cmath>
#include <limits>
#include <thread>
#include <vector>

#include "rates/engines/dynamic_aad/path_runner.hpp"
#include "rng/sobol_normal.hpp"
#include "rates/curves/curve.hpp"
#include "rates/models/short_rate_model.hpp"
#include "rates/instruments/swap.hpp"
#include "tests/test_util.hpp"

namespace {

void require_vectors_near(const std::vector<double>& lhs,
                          const std::vector<double>& rhs,
                          double tolerance = 0.0) {
  REQUIRE_TRUE(lhs.size() == rhs.size());
  for (std::size_t i = 0; i < lhs.size(); ++i) {
    REQUIRE_NEAR(lhs[i], rhs[i], tolerance);
  }
}

rates::PreparedSwapMcWorkload sobol_test_workload(const mc::McRunConfig& config) {
  const rates::CurveDefinition curve = rates::make_upward_curve(5.0, 8, 0.025, 0.042);
  const rates::FixedFloatSwap swap{1.0, 0.036, 5.0, 1.0, true};
  const rates::ShortRateModel model{0.012, 0.04, 12};
  return mc::prepare_swap_mc_workload(curve, swap, model, config);
}

}  // namespace

void test_sobol_skip_ahead_matches_range() {
  announce_test("Sobol skip-ahead matches range mode");

  constexpr std::uint64_t seed = 20260510;
  constexpr std::size_t dimension = 17;
  constexpr std::size_t first_path = 9;
  constexpr std::size_t path_count = 23;

  mc::SobolNormalRng range_rng;
  mc::SobolNormalRng direct_rng;
  range_rng.reserve_dimension(dimension);
  range_rng.begin_path_range(seed, first_path, path_count, dimension);

  std::vector<double> range_values(dimension);
  std::vector<double> direct_values(dimension);
  for (std::size_t i = 0; i < path_count; ++i) {
    range_rng.next_path_normals(range_values.data());
    direct_rng.fill_path_normals(seed, first_path + i, direct_values.data(), dimension);
    require_vectors_near(range_values, direct_values);
  }
}

void test_sobol_seed_shift_and_validation() {
  announce_test("Sobol seed shift and validation");

  mc::SobolNormalRng rng;
  std::vector<double> pure(8);
  std::vector<double> shifted(8);
  rng.fill_path_normals(0, 3, pure.data(), pure.size());
  rng.fill_path_normals(17, 3, shifted.data(), shifted.size());

  bool any_difference = false;
  for (std::size_t i = 0; i < pure.size(); ++i) {
    any_difference = any_difference || pure[i] != shifted[i];
  }
  REQUIRE_TRUE(any_difference);

  bool dimension_threw = false;
  try {
    rng.reserve_dimension(mc::SobolNormalRng::max_dimension + 1);
  } catch (const std::invalid_argument&) {
    dimension_threw = true;
  }
  REQUIRE_TRUE(dimension_threw);

  bool path_threw = false;
  try {
    rng.begin_path_range(
        0, static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max()), 1, 1);
  } catch (const std::length_error&) {
    path_threw = true;
  }
  REQUIRE_TRUE(path_threw);
}

void test_sobol_batch4_matches_scalar_paths() {
  announce_test("Sobol batch-4 matches scalar paths");

  constexpr std::uint64_t seed = 20260510;
  constexpr std::size_t dimension = 17;
  constexpr std::size_t first_path = 11;
  constexpr std::size_t path_count = 4;

  mc::SobolNormalRng batch_rng;
  batch_rng.begin_path_range(seed, first_path, path_count, dimension);

  std::vector<double> batch_values(dimension * 4);
  batch_rng.next_4_path_normals_step_major(batch_values.data());

  mc::SobolNormalRng direct_rng;
  std::vector<double> direct_values(dimension);
  for (std::size_t lane = 0; lane < 4; ++lane) {
    direct_rng.fill_path_normals(
        seed, first_path + lane, direct_values.data(), dimension);
    for (std::size_t dim = 0; dim < dimension; ++dim) {
      REQUIRE_NEAR(batch_values[dim * 4 + lane], direct_values[dim], 1.0e-10);
    }
  }
}

namespace {

template <class Rng>
void require_candidate_batch4_matches_scalar(const char* name) {
  constexpr std::uint64_t seed = 20260510;
  constexpr std::size_t dimension = 19;
  constexpr std::size_t first_path = 37;
  constexpr std::size_t path_count = 8;

  Rng batch_rng;
  batch_rng.begin_path_range(seed, first_path, path_count, dimension);

  std::vector<double> batch_values(dimension * 4);
  std::vector<double> scalar_values(dimension);
  for (std::size_t block = 0; block < 2; ++block) {
    batch_rng.next_4_path_normals_step_major(batch_values.data());

    Rng scalar_rng;
    scalar_rng.begin_path_range(seed, first_path + block * 4, 4, dimension);
    for (std::size_t lane = 0; lane < 4; ++lane) {
      scalar_rng.next_path_normals(scalar_values.data());
      for (std::size_t dim = 0; dim < dimension; ++dim) {
        REQUIRE_NEAR(batch_values[dim * 4 + lane], scalar_values[dim],
                     1.0e-11);
      }
    }
  }

  (void)name;
}

template <class Rng>
void require_candidate_distribution_sanity(const char* name) {
  constexpr std::uint64_t seed = 20260510;
  constexpr std::size_t paths = 4096;
  constexpr std::size_t dimension = 64;

  Rng first;
  Rng second;
  first.begin_path_range(seed, 0, paths, dimension);
  second.begin_path_range(seed, 0, paths, dimension);

  std::vector<double> values(dimension);
  std::vector<double> repeat(dimension);
  double sum = 0.0;
  double sum_sq = 0.0;
  double checksum = 0.0;
  double repeat_checksum = 0.0;
  for (std::size_t path = 0; path < paths; ++path) {
    first.next_path_normals(values.data());
    second.next_path_normals(repeat.data());
    for (std::size_t dim = 0; dim < dimension; ++dim) {
      REQUIRE_TRUE(std::isfinite(values[dim]));
      REQUIRE_NEAR(values[dim], repeat[dim], 0.0);
      sum += values[dim];
      sum_sq += values[dim] * values[dim];
      checksum += values[dim] * static_cast<double>((dim % 7) + 1);
      repeat_checksum += repeat[dim] * static_cast<double>((dim % 7) + 1);
    }
  }

  const double count = static_cast<double>(paths * dimension);
  const double mean = sum / count;
  const double variance = sum_sq / count - mean * mean;
  REQUIRE_TRUE(std::abs(mean) < 2.0e-2);
  REQUIRE_TRUE(std::abs(variance - 1.0) < 5.0e-2);
  REQUIRE_NEAR(checksum, repeat_checksum, 0.0);

  (void)name;
}

}  // namespace

void test_sobol_candidate_batch4_and_distribution() {
  announce_test("Sobol candidate batch-4 and distribution sanity");

  require_candidate_batch4_matches_scalar<mc::SobolBaselineNormalRng>(
      mc::SobolBaselineNormalRng::backend_name());
  require_candidate_batch4_matches_scalar<mc::SobolNormalRng>(
      mc::SobolNormalRng::backend_name());
  require_candidate_batch4_matches_scalar<mc::SobolBoxMullerNormalRng>(
      mc::SobolBoxMullerNormalRng::backend_name());

  require_candidate_distribution_sanity<mc::SobolBaselineNormalRng>(
      mc::SobolBaselineNormalRng::backend_name());
  require_candidate_distribution_sanity<mc::SobolNormalRng>(
      mc::SobolNormalRng::backend_name());
  require_candidate_distribution_sanity<mc::SobolBoxMullerNormalRng>(
      mc::SobolBoxMullerNormalRng::backend_name());
}

void test_sobol_parallel_consistency() {
  announce_test("Sobol parallel consistency");

  const mc::McRunConfig config{256, 20260510, 5, 512};
  const rates::PreparedSwapMcWorkload workload = sobol_test_workload(config);

  mc::SobolNormalRng serial_rng;
  mc::PassiveThreadWorkspace passive_workspace(workload);
  const mc::McResult passive_serial =
      mc::price_only_mc_range(workload, config, 0, config.paths,
                              passive_workspace, serial_rng);

  mc::SobolNormalRng aad_serial_rng;
  mc::AadThreadWorkspace aad_workspace(workload);
  const mc::McResult aad_serial =
      mc::price_aad_mc_range(workload, config, 0, config.paths,
                             aad_workspace, aad_serial_rng);

  const std::vector<std::size_t> thread_counts{
      1,
      2,
      3,
      std::max<std::size_t>(1, std::thread::hardware_concurrency())};
  for (const std::size_t threads : thread_counts) {
    const mc::McResult passive_parallel =
        mc::price_only_mc_parallel(workload, config, threads, mc::SobolNormalRng{});
    REQUIRE_NEAR(passive_serial.price, passive_parallel.price, 1.0e-14);

    const mc::McResult aad_parallel =
        mc::price_aad_mc_parallel(workload, config, threads, mc::SobolNormalRng{});
    REQUIRE_NEAR(aad_serial.price, aad_parallel.price, 1.0e-14);
    REQUIRE_TRUE(aad_serial.gradients.size() == aad_parallel.gradients.size());
    for (std::size_t i = 0; i < aad_serial.gradients.size(); ++i) {
      REQUIRE_NEAR(aad_serial.gradients[i], aad_parallel.gradients[i], 1.0e-13);
    }
  }
}

void test_sobol_runner_reuses_rng_capacity() {
  announce_test("Sobol runner reuses RNG capacity");

  const mc::McRunConfig config{128, 20260510, 3, 512};
  const rates::PreparedSwapMcWorkload workload = sobol_test_workload(config);

  mc::ParallelMcRunner<mc::SobolNormalRng> runner(3, workload.shape(), mc::SobolNormalRng{});
  (void)runner.price_aad(workload, config);
  const std::size_t footprint_after_first = runner.workspace_capacity_bytes();
  (void)runner.price_aad(workload, config);
  const std::size_t footprint_after_second = runner.workspace_capacity_bytes();

  REQUIRE_TRUE(footprint_after_first == footprint_after_second);

  const mc::McResult bump = runner.bump_and_revalue(workload, config);
  REQUIRE_TRUE(bump.gradients.size() == workload.active_inputs());
}

void test_simd_inverse_cdf_matches_scalar() {
  announce_test("SIMD inverse-CDF matches scalar");

#if defined(RATES_AAD_ENABLE_AVX2)
  alignas(32) const double p[4]{0.03, 0.25, 0.75, 0.97};
  alignas(32) double z[4]{};
  mc::normal_icdf4(p, z);
  for (std::size_t i = 0; i < 4; ++i) {
    REQUIRE_NEAR(z[i], mc::normal_icdf(p[i]), 1.0e-10);
  }

  alignas(32) const double tail_p[4]{1.0e-6, 0.1, 0.9, 1.0 - 1.0e-6};
  mc::normal_icdf4(tail_p, z);
  for (std::size_t i = 0; i < 4; ++i) {
    REQUIRE_NEAR(z[i], mc::normal_icdf(tail_p[i]), 0.0);
  }
#else
  REQUIRE_TRUE(true);
#endif
}
