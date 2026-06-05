#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include "execution/aggregator.hpp"
#include "execution/execution.hpp"
#include "execution/kernel_timing.hpp"
#include "rates/engines/dynamic_aad/path_runner.hpp"
#include "rng/sobol_normal.hpp"
#include "rates/engines/kernels/compiled_kernel_batch4.hpp"
#include "rates/engines/kernels/compiled_kernel_scalar.hpp"
#include "rates/engines/compiled/compiled_workload.hpp"

namespace rates {

namespace detail {

template <class Rng, class = void>
struct CompiledRunnerHasCapacityBytes : std::false_type {};

template <class Rng>
struct CompiledRunnerHasCapacityBytes<
    Rng,
    std::void_t<decltype(std::declval<const Rng&>().capacity_bytes())>>
    : std::true_type {};

template <class Rng>
inline std::size_t compiled_runner_rng_capacity_bytes(const Rng& rng) noexcept {
  if constexpr (CompiledRunnerHasCapacityBytes<Rng>::value) {
    return rng.capacity_bytes();
  } else {
    (void)rng;
    return 0;
  }
}

template <class Rng, class = void>
struct CompiledRunnerHasBatch4PathRangeApi : std::false_type {};

template <class Rng>
struct CompiledRunnerHasBatch4PathRangeApi<
    Rng,
    std::void_t<
        decltype(std::declval<Rng&>().reserve_dimension(std::declval<std::size_t>())),
        decltype(std::declval<Rng&>().begin_path_range(
            std::declval<std::uint64_t>(), std::declval<std::size_t>(),
            std::declval<std::size_t>(), std::declval<std::size_t>())),
        decltype(std::declval<Rng&>().next_path_normals(std::declval<double*>())),
        decltype(std::declval<Rng&>().next_4_path_normals_step_major(
            std::declval<double*>()))>>
    : std::true_type {};

template <class Rng>
inline constexpr bool compiled_runner_batch4_available() noexcept {
#if defined(RATES_AAD_ENABLE_AVX2)
  return CompiledRunnerHasBatch4PathRangeApi<Rng>::value;
#else
  return false;
#endif
}

template <class T>
inline std::size_t compiled_runner_vector_capacity_bytes(
    const std::vector<T>& values) noexcept {
  return values.capacity() * sizeof(T);
}

}  // namespace detail

class CompiledScalarWorkerWorkspace {
 public:
  explicit CompiledScalarWorkerWorkspace(const CompiledRatesWorkload& workload)
      : normals(workload.grid.steps, 0.0), path(workload) {}

  std::size_t capacity_bytes() const noexcept {
    return detail::compiled_runner_vector_capacity_bytes(normals) +
           detail::compiled_runner_vector_capacity_bytes(path.cashflow_dfs) +
           detail::compiled_runner_vector_capacity_bytes(path.gradient);
  }

  std::vector<double> normals;
  CompiledPathWorkspace path;
};

struct CompiledRatesWorkerConfig {
  std::size_t paths = 0;
  std::uint64_t seed = 0;
};

template <class Config, class Rng>
inline void compiled_rates_price_only_scalar_accumulate_into(
    const CompiledRatesWorkload& workload,
    const Config& config,
    std::size_t first_path,
    std::size_t path_count,
    Rng& rng,
    CompiledScalarWorkerWorkspace& workspace,
    CompiledPathBatch4Workspace& batch_workspace,
    execution::MonteCarloAccumulator& accumulator) {
  accumulator.reset(0);
  rng.reserve_dimension(workload.grid.steps);
  rng.begin_path_range(config.seed, first_path, path_count, workload.grid.steps);

#if defined(RATES_AAD_ENABLE_AVX2)
  if constexpr (detail::compiled_runner_batch4_available<Rng>()) {
    execution::add_current_paths(path_count);
    const std::size_t batches = path_count / 4;
    for (std::size_t batch = 0; batch < batches; ++batch) {
      {
        execution::CurrentKernelTimingScope timing(execution::KernelTimingBucket::RngFill);
        rng.next_4_path_normals_step_major(batch_workspace.normals.data());
      }
      if (workload.exercises.empty()) {
        compiled_swap_batch4_path_values(workload, batch_workspace);
      } else {
        compiled_european_swaption_batch4_path_values(workload, batch_workspace);
      }
      {
        execution::CurrentKernelTimingScope timing(execution::KernelTimingBucket::Accumulate);
        accumulator.add_values4(batch_workspace.pv.data());
      }
    }
    const std::size_t tail = path_count - batches * 4;
    for (std::size_t local = 0; local < tail; ++local) {
      {
        execution::CurrentKernelTimingScope timing(execution::KernelTimingBucket::RngFill);
        rng.next_path_normals(workspace.normals.data());
      }
      const double pv = workload.exercises.empty()
                            ? compiled_swap_path_value(
                                  workload, workspace.normals.data(), workspace.path)
                            : compiled_european_swaption_path_value(
                                  workload, workspace.normals.data(), workspace.path);
      {
        execution::CurrentKernelTimingScope timing(execution::KernelTimingBucket::Accumulate);
        accumulator.add_value(pv);
      }
    }
  } else
#endif
  {
    execution::add_current_paths(path_count);
    (void)batch_workspace;
    for (std::size_t local = 0; local < path_count; ++local) {
      {
        execution::CurrentKernelTimingScope timing(execution::KernelTimingBucket::RngFill);
        rng.next_path_normals(workspace.normals.data());
      }
      const double pv = workload.exercises.empty()
                            ? compiled_swap_path_value(
                                  workload, workspace.normals.data(), workspace.path)
                            : compiled_european_swaption_path_value(
                                  workload, workspace.normals.data(), workspace.path);
      {
        execution::CurrentKernelTimingScope timing(execution::KernelTimingBucket::Accumulate);
        accumulator.add_value(pv);
      }
    }
  }
}

template <class Config, class Rng>
inline void compiled_rates_aad_scalar_accumulate_into(
    const CompiledRatesWorkload& workload,
    const Config& config,
    std::size_t first_path,
    std::size_t path_count,
    Rng& rng,
    CompiledScalarWorkerWorkspace& workspace,
    CompiledPathBatch4Workspace& batch_workspace,
    execution::MonteCarloAccumulator& accumulator) {
  accumulator.reset(workload.active_inputs);
  rng.reserve_dimension(workload.grid.steps);
  rng.begin_path_range(config.seed, first_path, path_count, workload.grid.steps);

#if defined(RATES_AAD_ENABLE_AVX2)
  if constexpr (detail::compiled_runner_batch4_available<Rng>()) {
    execution::add_current_paths(path_count);
    const std::size_t batches = path_count / 4;
    for (std::size_t batch = 0; batch < batches; ++batch) {
      {
        execution::CurrentKernelTimingScope timing(execution::KernelTimingBucket::RngFill);
        rng.next_4_path_normals_step_major(batch_workspace.normals.data());
      }
      if (workload.exercises.empty()) {
        compiled_swap_batch4_path_values_and_gradients(workload, batch_workspace);
      } else {
        compiled_european_swaption_batch4_path_values_and_gradients(
            workload, batch_workspace);
      }
      {
        execution::CurrentKernelTimingScope timing(execution::KernelTimingBucket::Accumulate);
        accumulator.add_batch4_strided(batch_workspace.pv.data(),
                                       batch_workspace.gradient.data(),
                                       workload.active_inputs, 4);
      }
    }
    const std::size_t tail = path_count - batches * 4;
    for (std::size_t local = 0; local < tail; ++local) {
      {
        execution::CurrentKernelTimingScope timing(execution::KernelTimingBucket::RngFill);
        rng.next_path_normals(workspace.normals.data());
      }
      const double pv = workload.exercises.empty()
                            ? compiled_swap_path_value_and_gradient(
                                  workload, workspace.normals.data(), workspace.path)
                            : compiled_european_swaption_path_value_and_gradient(
                                  workload, workspace.normals.data(), workspace.path);
      {
        execution::CurrentKernelTimingScope timing(execution::KernelTimingBucket::Accumulate);
        accumulator.add(pv, workspace.path.gradient);
      }
    }
  } else
#endif
  {
    execution::add_current_paths(path_count);
    (void)batch_workspace;
    for (std::size_t local = 0; local < path_count; ++local) {
      {
        execution::CurrentKernelTimingScope timing(execution::KernelTimingBucket::RngFill);
        rng.next_path_normals(workspace.normals.data());
      }
      const double pv = workload.exercises.empty()
                            ? compiled_swap_path_value_and_gradient(
                                  workload, workspace.normals.data(), workspace.path)
                            : compiled_european_swaption_path_value_and_gradient(
                                  workload, workspace.normals.data(), workspace.path);
      {
        execution::CurrentKernelTimingScope timing(execution::KernelTimingBucket::Accumulate);
        accumulator.add(pv, workspace.path.gradient);
      }
    }
  }
}

template <class Rng = rng::SobolNormalGenerator>
class CompiledRatesMcRunner {
 public:
  CompiledRatesMcRunner(std::size_t requested_threads,
                        const CompiledRatesWorkload& workload,
                        Rng rng = Rng{})
      : workers_(requested_threads),
        path_steps_(workload.grid.steps),
        cashflows_(workload.cashflows.size()),
        active_inputs_(workload.active_inputs),
        rng_(rng) {
    if (!supports_compiled_swap_scalar(workload) &&
        !supports_compiled_european_swaption_scalar(workload)) {
      throw std::invalid_argument("CompiledRatesMcRunner requires compiled rates workload");
    }

    const std::size_t thread_count_resolved = workers_.thread_count();
    scalar_workspaces_.reserve(thread_count_resolved);
    batch4_workspaces_.reserve(thread_count_resolved);
    partials_.reserve(thread_count_resolved);
    rngs_.reserve(thread_count_resolved);
    timing_partials_.resize(thread_count_resolved);
    for (std::size_t i = 0; i < thread_count_resolved; ++i) {
      scalar_workspaces_.emplace_back(workload);
      batch4_workspaces_.emplace_back(workload);
      partials_.emplace_back(active_inputs_);
      rngs_.push_back(rng_);
    }
    workers_.start([this](std::size_t worker_index) { worker_task(worker_index); });
  }

  CompiledRatesMcRunner(const CompiledRatesMcRunner&) = delete;
  CompiledRatesMcRunner& operator=(const CompiledRatesMcRunner&) = delete;

  ~CompiledRatesMcRunner() = default;

  std::size_t thread_count() const noexcept { return workers_.thread_count(); }

  std::vector<std::thread::id> worker_ids() const {
    return workers_.worker_ids();
  }

  std::size_t workspace_capacity_bytes() const noexcept {
    std::size_t total = 0;
    for (const CompiledScalarWorkerWorkspace& workspace : scalar_workspaces_) {
      total += workspace.capacity_bytes();
    }
    for (const CompiledPathBatch4Workspace& workspace : batch4_workspaces_) {
      total += workspace.capacity_bytes();
    }
    for (const Rng& rng : rngs_) {
      total += detail::compiled_runner_rng_capacity_bytes(rng);
    }
    return total;
  }

  const execution::KernelTimingStats& last_timing() const noexcept {
    return last_timing_;
  }

  execution::MonteCarloResult price_only(const CompiledRatesWorkload& workload,
                          const execution::MonteCarloRunConfig& config) {
    run(workload, config, Mode::PriceOnly);
    return reduce(0);
  }

  execution::MonteCarloResult price_aad(const CompiledRatesWorkload& workload,
                         const execution::MonteCarloRunConfig& config) {
    run(workload, config, Mode::Aad);
    return reduce(active_inputs_);
  }

 private:
  enum class Mode { Idle, PriceOnly, Aad };

  void run(const CompiledRatesWorkload& workload,
           const execution::MonteCarloRunConfig& config,
           Mode mode) {
#ifndef NDEBUG
    if (workload.grid.steps != path_steps_ ||
        workload.cashflows.size() != cashflows_ ||
        workload.active_inputs != active_inputs_) {
      throw std::invalid_argument("CompiledRatesMcRunner workload shape mismatch");
    }
#endif
    if (!supports_compiled_swap_scalar(workload) &&
        !supports_compiled_european_swaption_scalar(workload)) {
      throw std::invalid_argument("compiled workload is not supported by scalar runner");
    }
#if defined(RATES_AAD_ENABLE_BENCH_TIMING_SPLITS)
    last_timing_.reset();
    for (execution::KernelTimingStats& timing : timing_partials_) {
      timing.reset();
    }
#endif
    workload_ = &workload;
    paths_ = config.paths;
    seed_ = config.seed;
    mode_ = mode;
    workers_.run();
#if defined(RATES_AAD_ENABLE_BENCH_TIMING_SPLITS)
    for (const execution::KernelTimingStats& timing : timing_partials_) {
      last_timing_.merge(timing);
    }
#endif
    mode_ = Mode::Idle;
  }

  execution::MonteCarloResult reduce(std::size_t gradient_size) {
    execution::MonteCarloAccumulator reduced(gradient_size);
    {
      execution::KernelTimingScope timing(last_timing_.merge_seconds);
      for (const execution::PaddedAccumulator& partial : partials_) {
        reduced.merge(partial.accumulator);
      }
    }
    return reduced.result();
  }

  void worker_task(std::size_t worker_index) {
    execution::KernelTimingContext timing_context(
        worker_index < timing_partials_.size() ? &timing_partials_[worker_index]
                                               : nullptr);
    const std::size_t active_threads =
        std::max<std::size_t>(1, std::min(workers_.thread_count(), paths_));
    if (worker_index < active_threads) {
      const execution::PathRange range =
          execution::range_for_worker(paths_, worker_index, active_threads);
      const CompiledRatesWorkerConfig config{paths_, seed_};
      if (mode_ == Mode::PriceOnly) {
        compiled_rates_price_only_scalar_accumulate_into(
            *workload_, config, range.begin, range.count, rngs_[worker_index],
            scalar_workspaces_[worker_index],
            batch4_workspaces_[worker_index],
            partials_[worker_index].accumulator);
      } else if (mode_ == Mode::Aad) {
        compiled_rates_aad_scalar_accumulate_into(
            *workload_, config, range.begin, range.count, rngs_[worker_index],
            scalar_workspaces_[worker_index],
            batch4_workspaces_[worker_index],
            partials_[worker_index].accumulator);
      }
    } else {
      partials_[worker_index].accumulator.reset(0);
    }
  }

  execution::PersistentWorkerGroup workers_;
  std::size_t path_steps_ = 0;
  std::size_t cashflows_ = 0;
  std::size_t active_inputs_ = 0;
  Rng rng_;
  std::vector<Rng> rngs_;
  std::vector<CompiledScalarWorkerWorkspace> scalar_workspaces_;
  std::vector<CompiledPathBatch4Workspace> batch4_workspaces_;
  std::vector<execution::PaddedAccumulator> partials_;
  std::vector<execution::KernelTimingStats> timing_partials_;
  execution::KernelTimingStats last_timing_;

  const CompiledRatesWorkload* workload_ = nullptr;
  std::size_t paths_ = 0;
  std::uint64_t seed_ = 0;
  Mode mode_ = Mode::Idle;
};

inline execution::MonteCarloResult compiled_rates_price_only_parallel(
    const CompiledRatesWorkload& workload,
    const execution::MonteCarloRunConfig& config,
    std::size_t requested_threads = 0) {
  const std::size_t threads =
      execution::resolve_thread_count(requested_threads, config.paths);
  CompiledRatesMcRunner<rng::SobolNormalGenerator> runner(threads, workload);
  return runner.price_only(workload, config);
}

inline execution::MonteCarloResult compiled_rates_aad_parallel(
    const CompiledRatesWorkload& workload,
    const execution::MonteCarloRunConfig& config,
    std::size_t requested_threads = 0) {
  const std::size_t threads =
      execution::resolve_thread_count(requested_threads, config.paths);
  CompiledRatesMcRunner<rng::SobolNormalGenerator> runner(threads, workload);
  return runner.price_aad(workload, config);
}

}  // namespace rates
