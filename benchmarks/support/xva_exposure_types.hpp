#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <type_traits>
#include <vector>

#include "benchmarks/benchmark_common.hpp"
#include "execution/aggregator.hpp"
#include "execution/kernel_timing.hpp"
#include "rng/sobol_normal.hpp"
#include "rates/xva/xva_result.hpp"

namespace xva_bench {

using XvaBenchmarkRng = mc::SobolNormalRng;
static_assert(std::is_same<XvaBenchmarkRng, mc::SobolNormalRng>::value,
              "Main xVA benchmark methods must use Sobol RNG.");

struct XvaWorkerPartial {
  explicit XvaWorkerPartial(std::size_t gradients, std::size_t exposure_dates)
      : accumulator(gradients),
        epe_sum(exposure_dates, 0.0),
        ene_sum(exposure_dates, 0.0) {}

  execution::MonteCarloAccumulator accumulator;
  std::vector<double> epe_sum;
  std::vector<double> ene_sum;
  execution::KernelTimingStats timing;
};

struct XvaRunResult {
  rates::XvaResult xva;
  double standard_error = 0.0;
  double average_tape_nodes = 0.0;
  execution::KernelTimingStats timing;
};

struct TimedXvaRunResult {
  XvaRunResult result;
  double median_seconds = 0.0;
  double best_seconds = 0.0;
  double worst_seconds = 0.0;
};

struct PreparedRunStats {
  double min_ms = 0.0;
  double median_ms = 0.0;
  double mean_ms = 0.0;
  double stddev_ms = 0.0;
  double p95_ms = 0.0;
  double p99_ms = 0.0;
  double max_ms = 0.0;
};

struct PreparedXvaRunResult {
  XvaRunResult result;
  double compile_ms = 0.0;
  double cold_total_ms = 0.0;
  bool prepared_includes_normals = true;
  PreparedRunStats prepared_stats;
  std::vector<double> prepared_samples_ms;
};

struct MixedXvaResult {
  execution::MonteCarloResult exposure;
  double positive_exposure_rate = 0.0;
  double average_net_value = 0.0;
  double average_abs_net_value = 0.0;
  double bermudan_exercise_rate = 0.0;
  double bermudan_near_boundary_rate = 0.0;
  execution::KernelTimingStats timing;
};

struct TimedMixedXvaResult {
  MixedXvaResult result;
  double median_seconds = 0.0;
  double best_seconds = 0.0;
  double worst_seconds = 0.0;
};

template <class Callable>
TimedXvaRunResult time_xva_repeated(int repeats, Callable&& callable) {
  TimedXvaRunResult output;
  std::vector<double> timings;
  timings.reserve(static_cast<std::size_t>(repeats));
  output.result = callable();
  for (int i = 0; i < repeats; ++i) {
    timings.push_back(time_call([&] { output.result = callable(); }));
  }
  std::sort(timings.begin(), timings.end());
  output.best_seconds = timings.front();
  output.worst_seconds = timings.back();
  output.median_seconds = timings[timings.size() / 2];
  return output;
}

}  // namespace xva_bench
