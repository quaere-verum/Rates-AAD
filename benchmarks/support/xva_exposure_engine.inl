#include "benchmarks/support/xva_exposure_engine.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <utility>

#include "rates/engines/compiled/compiled_xva_exposure.hpp"
#include "rates/engines/compiled/compiled_xva_plan.hpp"
#include "util/timer.hpp"

namespace xva_bench {

namespace {

rates::CompiledXvaExposureBook make_compiled_exposure_book(
    const MixedXvaBook& book) {
  rates::CompiledXvaExposureBook output;
  output.curve = book.curve;
  output.model = book.model;
  output.exposure_times = book.exposure_times;
  output.swaps = book.swaps;
  output.swaptions = book.swaptions;
  output.bermudans = book.bermudans;
  output.bermudan_policies = book.bermudan_policies;
  output.sparse_path = book.sparse_path;
  output.max_steps = book.max_steps;
  return output;
}

rates::CompiledXvaOptions make_compiled_xva_options(const MixedXvaSpec& spec,
                                                    std::size_t threads,
                                                    rates::CashflowCompressionPolicy
                                                        compression_policy,
                                                    rates::ThreadSchedulingPolicy
                                                        scheduling_policy =
                                                            rates::ThreadSchedulingPolicy::
                                                                StaticEqualPathRanges,
                                                    rates::ExposureWorkspacePolicy
                                                        exposure_workspace_policy =
                                                            rates::ExposureWorkspacePolicy::
                                                                Dense) {
  rates::CompiledXvaOptions output;
  output.paths = spec.paths;
  output.thread_count = threads;
  output.active_inputs = spec.active_inputs;
  output.seed = spec.seed;
  output.use_simd = true;
  output.collect_timing = true;
  output.materialize_path_gradient = spec.materialize_path_gradient;
  output.exp_mode = spec.exp_mode;
  output.cashflow_compression_policy = compression_policy;
  output.scheduling_policy = scheduling_policy;
  output.exposure_workspace_policy = exposure_workspace_policy;
  return output;
}

XvaRunResult make_benchmark_result(const rates::CompiledXvaRunResult& result) {
  XvaRunResult output;
  output.xva = result.xva;
  output.standard_error = result.standard_error;
  output.average_tape_nodes = result.average_tape_nodes;
  output.timing = result.timings.kernel;
  return output;
}

PreparedRunStats make_prepared_stats(std::vector<double> samples) {
  PreparedRunStats stats;
  if (samples.empty()) {
    return stats;
  }
  std::sort(samples.begin(), samples.end());
  const auto percentile = [&samples](double probability) {
    const double index =
        probability * static_cast<double>(samples.size() - 1);
    const std::size_t lower = static_cast<std::size_t>(index);
    const std::size_t upper = std::min(lower + 1, samples.size() - 1);
    const double fraction = index - static_cast<double>(lower);
    return samples[lower] * (1.0 - fraction) + samples[upper] * fraction;
  };
  stats.min_ms = samples.front();
  stats.median_ms = percentile(0.50);
  stats.p95_ms = percentile(0.95);
  stats.p99_ms = percentile(0.99);
  stats.max_ms = samples.back();
  stats.mean_ms = std::accumulate(samples.begin(), samples.end(), 0.0) /
                  static_cast<double>(samples.size());
  double variance = 0.0;
  for (double sample : samples) {
    const double diff = sample - stats.mean_ms;
    variance += diff * diff;
  }
  stats.stddev_ms =
      std::sqrt(variance / static_cast<double>(samples.size()));
  return stats;
}

}  // namespace

XvaRunResult run_optimized_xva_parallel(const MixedXvaBook& book,
                                        const MixedXvaSpec& spec,
                                        const rates::XvaConfig& xva_config,
                                        std::size_t requested_threads) {
  const rates::CompiledXvaPlan plan = rates::CompiledXvaPlan::compile(
      make_compiled_exposure_book(book),
      make_compiled_xva_options(
          spec, requested_threads,
          rates::CashflowCompressionPolicy::Conservative));
  rates::CompiledXvaRunInputs inputs;
  inputs.config = xva_config;
  inputs.paths = spec.paths;
  inputs.thread_count = requested_threads;
  inputs.seed = spec.seed;
  inputs.use_simd = true;
  inputs.calculate_gradients = true;
  return make_benchmark_result(plan.run(inputs));
}

PreparedXvaRunResult run_prepared_optimized_xva_benchmark(
    const MixedXvaBook& book,
    const MixedXvaSpec& spec,
    const rates::XvaConfig& xva_config,
    std::size_t requested_threads,
    std::size_t warmup_runs,
    std::size_t timed_runs,
    bool include_normal_generation,
    rates::CashflowCompressionPolicy compression_policy,
    rates::ThreadSchedulingPolicy scheduling_policy,
    rates::ExposureWorkspacePolicy exposure_workspace_policy) {
  PreparedXvaRunResult output;
  output.prepared_includes_normals = include_normal_generation;

  rates::CompiledXvaPlan plan;
  output.compile_ms = 1000.0 * time_call([&] {
    plan = rates::CompiledXvaPlan::compile(
        make_compiled_exposure_book(book),
        make_compiled_xva_options(spec, requested_threads,
                                  compression_policy, scheduling_policy,
                                  exposure_workspace_policy));
  });

  rates::CompiledXvaRunInputs inputs;
  inputs.config = xva_config;
  inputs.paths = spec.paths;
  inputs.thread_count = requested_threads;
  inputs.seed = spec.seed;
  inputs.use_simd = true;
  inputs.calculate_gradients = true;
  inputs.scheduling_policy = scheduling_policy;

  util::Timer cold_timer;
  rates::CompiledXvaRunResult run_result = plan.run(inputs);
  output.cold_total_ms = cold_timer.elapsed_seconds() * 1000.0;
  output.result = make_benchmark_result(run_result);

  for (std::size_t i = 0; i < warmup_runs; ++i) {
    run_result = plan.run(inputs);
  }

  output.prepared_samples_ms.reserve(timed_runs);
  for (std::size_t i = 0; i < timed_runs; ++i) {
    util::Timer timer;
    run_result = plan.run(inputs);
    double sample_ms = timer.elapsed_seconds() * 1000.0;
    if (!include_normal_generation) {
      sample_ms =
          std::max(0.0, sample_ms - run_result.timings.normal_generation_ms);
    }
    output.prepared_samples_ms.push_back(sample_ms);
    output.result = make_benchmark_result(run_result);
  }
  output.prepared_stats = make_prepared_stats(output.prepared_samples_ms);
  return output;
}

XvaRunResult run_public_compiled_xva_plan_parallel(
    const MixedXvaBook& book,
    const MixedXvaSpec& spec,
    const rates::XvaConfig& xva_config,
    std::size_t requested_threads) {
  if (!book.swaptions.empty() || !book.bermudans.empty()) {
    throw std::invalid_argument(
        "public compiled xVA plan benchmark currently supports swap-only books");
  }
  rates::XvaBookDefinition definition;
  definition.workloads = book.swaps;
  const rates::CompiledXvaPlan plan =
      rates::CompiledXvaPlan::compile(std::move(definition));
  const rates::XvaRunOptions run_options{
      xva_config, spec.paths, spec.seed, requested_threads, true};
  XvaRunResult output;
  output.xva = plan.run(run_options);
  return output;
}

MixedXvaBook bumped_book(const MixedXvaBook& book,
                         std::size_t zero_index,
                         double bump) {
  MixedXvaBook bumped = book;
  const auto bump_workload = [&](rates::CompiledRatesWorkload& workload) {
    if (zero_index < workload.curve.zero_rates.size()) {
      workload.curve.zero_rates[zero_index] += bump;
      workload.curve_steps = rates::make_curve_step_data(
          workload.curve, workload.active_inputs, workload.grid.dt,
          workload.grid.steps);
    }
  };
  for (rates::CompiledRatesWorkload& workload : bumped.swaps) {
    bump_workload(workload);
  }
  for (rates::CompiledRatesWorkload& workload : bumped.swaptions) {
    bump_workload(workload);
  }
  for (rates::CompiledRatesWorkload& workload : bumped.bermudans) {
    bump_workload(workload);
  }
  return bumped;
}


}  // namespace xva_bench
