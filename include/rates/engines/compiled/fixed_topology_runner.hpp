#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <vector>

#include "execution/aggregator.hpp"
#include "execution/execution.hpp"
#include "execution/kernel_timing.hpp"
#include "rng/sobol_normal.hpp"
#include "rates/engines/compiled/fixed_topology_shape.hpp"
#include "rates/engines/kernels/fixed_topology_batch4.hpp"
#include "rates/engines/kernels/fixed_topology_scalar.hpp"
#include "rates/engines/workspaces/fixed_topology_workspace.hpp"
#include "rates/engines/workspaces/prepared_workload.hpp"

namespace rates {
template <class Config>
inline execution::MonteCarloResult fixed_topology_price_only_range(
    const PreparedSwapMcWorkload& workload,
    const PreparedSwapKernelShape& kernel_shape,
    const Config& config,
    std::size_t first_path,
    std::size_t path_count,
    rng::SobolNormalGenerator& rng,
    FixedSwapAadWorkspace& workspace) {
  execution::MonteCarloAccumulator accumulator(0);
  execution::add_current_paths(path_count);
  rng.reserve_dimension(workload.steps());
  rng.begin_path_range(config.seed, first_path, path_count, workload.steps());
  for (std::size_t local = 0; local < path_count; ++local) {
    {
      execution::CurrentKernelTimingScope timing(execution::KernelTimingBucket::RngFill);
      rng.next_path_normals(workspace.normals.data());
    }
    const double pv =
        fixed_topology_path_value(workload, kernel_shape, workspace.normals, workspace);
    {
      execution::CurrentKernelTimingScope timing(execution::KernelTimingBucket::Accumulate);
      accumulator.add_value(pv);
    }
  }
  return accumulator.result();
}

template <class Config>
inline execution::MonteCarloResult fixed_topology_aad_range(
    const PreparedSwapMcWorkload& workload,
    const PreparedSwapKernelShape& kernel_shape,
    const Config& config,
    std::size_t first_path,
    std::size_t path_count,
    rng::SobolNormalGenerator& rng,
    FixedSwapAadWorkspace& workspace) {
  execution::MonteCarloAccumulator accumulator(workload.active_inputs());
  execution::add_current_paths(path_count);
  rng.reserve_dimension(workload.steps());
  rng.begin_path_range(config.seed, first_path, path_count, workload.steps());
  for (std::size_t local = 0; local < path_count; ++local) {
    {
      execution::CurrentKernelTimingScope timing(execution::KernelTimingBucket::RngFill);
      rng.next_path_normals(workspace.normals.data());
    }
    const double pv =
        fixed_topology_path_value_and_gradient(
            workload, kernel_shape, workspace.normals, workspace);
    {
      execution::CurrentKernelTimingScope timing(execution::KernelTimingBucket::Accumulate);
      accumulator.add(pv, workspace.gradient);
    }
  }
  return accumulator.result();
}

namespace detail {

template <class Rng, class = void>
struct HasBatch4PathRangeApi : std::false_type {};

template <class Rng>
struct HasBatch4PathRangeApi<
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

template <class Rng, class = void>
struct HasCapacityBytes : std::false_type {};

template <class Rng>
struct HasCapacityBytes<
    Rng,
    std::void_t<decltype(std::declval<const Rng&>().capacity_bytes())>>
    : std::true_type {};

template <class Rng>
inline std::size_t rng_capacity_bytes(const Rng& rng) noexcept {
  if constexpr (HasCapacityBytes<Rng>::value) {
    return rng.capacity_bytes();
  } else {
    (void)rng;
    return 0;
  }
}

template <class T>
inline std::size_t vector_capacity_bytes(const std::vector<T>& values) noexcept {
  return values.capacity() * sizeof(T);
}

template <class Rng>
inline constexpr bool batch4_available() noexcept {
#if defined(RATES_AAD_ENABLE_AVX2)
  return HasBatch4PathRangeApi<Rng>::value;
#else
  return false;
#endif
}

}  // namespace detail

template <class Config, class Rng>
inline void fixed_topology_price_only_scalar_accumulate_into(
    const PreparedSwapMcWorkload& workload,
    const PreparedSwapKernelShape& kernel_shape,
    const Config& config,
    std::size_t first_path,
    std::size_t path_count,
    Rng& rng,
    FixedSwapAadWorkspace& workspace,
    execution::MonteCarloAccumulator& accumulator) {
  accumulator.reset(0);
  execution::add_current_paths(path_count);
  rng.reserve_dimension(workload.steps());
  rng.begin_path_range(config.seed, first_path, path_count, workload.steps());
  for (std::size_t local = 0; local < path_count; ++local) {
    {
      execution::CurrentKernelTimingScope timing(execution::KernelTimingBucket::RngFill);
      rng.next_path_normals(workspace.normals.data());
    }
    const double pv =
        fixed_topology_path_value(workload, kernel_shape, workspace.normals, workspace);
    {
      execution::CurrentKernelTimingScope timing(execution::KernelTimingBucket::Accumulate);
      accumulator.add_value(pv);
    }
  }
}

template <class Config, class Rng>
inline void fixed_topology_price_only_batch4_accumulate_into(
    const PreparedSwapMcWorkload& workload,
    const PreparedSwapKernelShape& kernel_shape,
    const Config& config,
    std::size_t first_path,
    std::size_t path_count,
    Rng& rng,
    FixedSwapAadWorkspace& scalar_workspace,
    FixedSwapAadBatch4Workspace& batch_workspace,
    execution::MonteCarloAccumulator& accumulator) {
  accumulator.reset(0);
  rng.reserve_dimension(workload.steps());
  rng.begin_path_range(config.seed, first_path, path_count, workload.steps());

#if defined(RATES_AAD_ENABLE_AVX2)
  if constexpr (detail::HasBatch4PathRangeApi<Rng>::value) {
    execution::add_current_paths(path_count);
    const std::size_t batches = path_count / 4;
    for (std::size_t batch = 0; batch < batches; ++batch) {
      {
        execution::CurrentKernelTimingScope timing(execution::KernelTimingBucket::RngFill);
        rng.next_4_path_normals_step_major(batch_workspace.normals.data());
      }
      fixed_topology_batch4_path_values(workload, kernel_shape, batch_workspace);
      {
        execution::CurrentKernelTimingScope timing(execution::KernelTimingBucket::Accumulate);
        accumulator.add_values4(batch_workspace.pv.data());
      }
    }
    const std::size_t tail = path_count - batches * 4;
    for (std::size_t local = 0; local < tail; ++local) {
      {
        execution::CurrentKernelTimingScope timing(execution::KernelTimingBucket::RngFill);
        rng.next_path_normals(scalar_workspace.normals.data());
      }
      const double pv = fixed_topology_path_value(
          workload, kernel_shape, scalar_workspace.normals, scalar_workspace);
      {
        execution::CurrentKernelTimingScope timing(execution::KernelTimingBucket::Accumulate);
        accumulator.add_value(pv);
      }
    }
  } else
#endif
  {
    fixed_topology_price_only_scalar_accumulate_into(
        workload, kernel_shape, config, first_path, path_count, rng,
        scalar_workspace, accumulator);
  }
}

template <class Config, class Rng>
inline void fixed_topology_aad_scalar_accumulate_into(
    const PreparedSwapMcWorkload& workload,
    const PreparedSwapKernelShape& kernel_shape,
    const Config& config,
    std::size_t first_path,
    std::size_t path_count,
    Rng& rng,
    FixedSwapAadWorkspace& workspace,
    execution::MonteCarloAccumulator& accumulator) {
  accumulator.reset(workload.active_inputs());
  execution::add_current_paths(path_count);
  rng.reserve_dimension(workload.steps());
  rng.begin_path_range(config.seed, first_path, path_count, workload.steps());
  for (std::size_t local = 0; local < path_count; ++local) {
    {
      execution::CurrentKernelTimingScope timing(execution::KernelTimingBucket::RngFill);
      rng.next_path_normals(workspace.normals.data());
    }
    const double pv =
        fixed_topology_path_value_and_gradient(
            workload, kernel_shape, workspace.normals, workspace);
    {
      execution::CurrentKernelTimingScope timing(execution::KernelTimingBucket::Accumulate);
      accumulator.add(pv, workspace.gradient);
    }
  }
}

template <class Config, class Rng>
inline void fixed_topology_aad_batch4_accumulate_into(
    const PreparedSwapMcWorkload& workload,
    const PreparedSwapKernelShape& kernel_shape,
    const Config& config,
    std::size_t first_path,
    std::size_t path_count,
    Rng& rng,
    FixedSwapAadWorkspace& scalar_workspace,
    FixedSwapAadBatch4Workspace& batch_workspace,
    execution::MonteCarloAccumulator& accumulator) {
  accumulator.reset(workload.active_inputs());
  rng.reserve_dimension(workload.steps());
  rng.begin_path_range(config.seed, first_path, path_count, workload.steps());

#if defined(RATES_AAD_ENABLE_AVX2)
  if constexpr (detail::HasBatch4PathRangeApi<Rng>::value) {
    execution::add_current_paths(path_count);
    const std::size_t batches = path_count / 4;
    for (std::size_t batch = 0; batch < batches; ++batch) {
      {
        execution::CurrentKernelTimingScope timing(execution::KernelTimingBucket::RngFill);
        rng.next_4_path_normals_step_major(batch_workspace.normals.data());
      }
      fixed_topology_batch4_path_values_and_gradients(
          workload, kernel_shape, batch_workspace);
      {
        execution::CurrentKernelTimingScope timing(execution::KernelTimingBucket::Accumulate);
        accumulator.add_batch4_strided(batch_workspace.pv.data(),
                                       batch_workspace.gradient.data(),
                                       workload.active_inputs(), 4);
      }
    }
    const std::size_t tail = path_count - batches * 4;
    for (std::size_t local = 0; local < tail; ++local) {
      {
        execution::CurrentKernelTimingScope timing(execution::KernelTimingBucket::RngFill);
        rng.next_path_normals(scalar_workspace.normals.data());
      }
      const double pv = fixed_topology_path_value_and_gradient(
          workload, kernel_shape, scalar_workspace.normals, scalar_workspace);
      {
        execution::CurrentKernelTimingScope timing(execution::KernelTimingBucket::Accumulate);
        accumulator.add(pv, scalar_workspace.gradient);
      }
    }
  } else
#endif
  {
    fixed_topology_aad_scalar_accumulate_into(
        workload, kernel_shape, config, first_path, path_count, rng, scalar_workspace,
        accumulator);
  }
}

struct FixedTopologyWorkerConfig {
  std::size_t paths = 0;
  std::uint64_t seed = 0;
};

template <class Rng = rng::SobolNormalGenerator>
class FixedTopologyMcRunner {
 public:
  FixedTopologyMcRunner(std::size_t requested_threads,
                        const PreparedSwapMcWorkload& workload,
                        const PreparedSwapKernelShape& kernel_shape,
                        Rng rng = Rng{})
      : workers_(requested_threads),
        path_steps_(workload.steps()),
        active_inputs_(workload.active_inputs()),
        estimated_equivalent_nodes_(kernel_shape.estimated_equivalent_nodes()),
        rng_(rng) {
    const std::size_t thread_count_resolved = workers_.thread_count();
    scalar_workspaces_.reserve(thread_count_resolved);
    batch4_workspaces_.reserve(thread_count_resolved);
    partials_.reserve(thread_count_resolved);
    rngs_.reserve(thread_count_resolved);
    timing_partials_.resize(thread_count_resolved);
    for (std::size_t i = 0; i < thread_count_resolved; ++i) {
      scalar_workspaces_.emplace_back(workload, kernel_shape);
      batch4_workspaces_.emplace_back(workload, kernel_shape);
      partials_.emplace_back(active_inputs_);
      rngs_.push_back(rng_);
    }
    workers_.start([this](std::size_t worker_index) { worker_task(worker_index); });
  }

  FixedTopologyMcRunner(const FixedTopologyMcRunner&) = delete;
  FixedTopologyMcRunner& operator=(const FixedTopologyMcRunner&) = delete;

  ~FixedTopologyMcRunner() = default;

  std::size_t thread_count() const noexcept { return workers_.thread_count(); }

  std::vector<std::thread::id> worker_ids() const {
    return workers_.worker_ids();
  }

  std::size_t workspace_capacity_bytes() const noexcept {
    std::size_t total = 0;
    for (const FixedSwapAadWorkspace& workspace : scalar_workspaces_) {
      total += detail::vector_capacity_bytes(workspace.normals);
      total += detail::vector_capacity_bytes(workspace.payment_dfs);
      total += detail::vector_capacity_bytes(workspace.gradient);
    }
    for (const FixedSwapAadBatch4Workspace& workspace : batch4_workspaces_) {
      total += workspace.capacity_bytes();
    }
    for (const Rng& rng : rngs_) {
      total += detail::rng_capacity_bytes(rng);
    }
    return total;
  }

  const execution::KernelTimingStats& last_timing() const noexcept { return last_timing_; }

  template <class Config>
  execution::MonteCarloResult price_only(const PreparedSwapMcWorkload& workload,
                          const PreparedSwapKernelShape& kernel_shape,
                          const Config& config) {
    run(workload, kernel_shape, config, Mode::PriceOnly);
    return reduce(0);
  }

  template <class Config>
  execution::MonteCarloResult price_aad(const PreparedSwapMcWorkload& workload,
                         const PreparedSwapKernelShape& kernel_shape,
                         const Config& config) {
    run(workload, kernel_shape, config, Mode::Aad);
    return reduce(active_inputs_);
  }

 private:
  enum class Mode { Idle, PriceOnly, Aad };

  template <class Config>
  void run(const PreparedSwapMcWorkload& workload,
           const PreparedSwapKernelShape& kernel_shape,
           const Config& config,
           Mode mode) {
#ifndef NDEBUG
    if (workload.steps() != path_steps_ || workload.active_inputs() != active_inputs_ ||
        kernel_shape.estimated_equivalent_nodes() != estimated_equivalent_nodes_) {
      throw std::invalid_argument("FixedTopologyMcRunner workload shape mismatch");
    }
#endif
#if defined(RATES_AAD_ENABLE_BENCH_TIMING_SPLITS)
    last_timing_.reset();
    for (execution::KernelTimingStats& timing : timing_partials_) {
      timing.reset();
    }
#endif
    workload_ = &workload;
    kernel_shape_ = &kernel_shape;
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
      FixedTopologyWorkerConfig config{paths_, seed_};
      if (mode_ == Mode::PriceOnly) {
        fixed_topology_price_only_batch4_accumulate_into(
            *workload_, *kernel_shape_, config, range.begin, range.count,
            rngs_[worker_index], scalar_workspaces_[worker_index],
            batch4_workspaces_[worker_index], partials_[worker_index].accumulator);
      } else if (mode_ == Mode::Aad) {
        fixed_topology_aad_batch4_accumulate_into(
            *workload_, *kernel_shape_, config, range.begin, range.count,
            rngs_[worker_index], scalar_workspaces_[worker_index],
            batch4_workspaces_[worker_index], partials_[worker_index].accumulator);
      }
    } else {
      partials_[worker_index].accumulator.reset(0);
    }
  }

  execution::PersistentWorkerGroup workers_;
  std::size_t path_steps_ = 0;
  std::size_t active_inputs_ = 0;
  std::size_t estimated_equivalent_nodes_ = 0;
  Rng rng_;
  std::vector<Rng> rngs_;
  std::vector<FixedSwapAadWorkspace> scalar_workspaces_;
  std::vector<FixedSwapAadBatch4Workspace> batch4_workspaces_;
  std::vector<execution::PaddedAccumulator> partials_;
  std::vector<execution::KernelTimingStats> timing_partials_;
  execution::KernelTimingStats last_timing_;

  const PreparedSwapMcWorkload* workload_ = nullptr;
  const PreparedSwapKernelShape* kernel_shape_ = nullptr;
  std::size_t paths_ = 0;
  std::uint64_t seed_ = 0;
  Mode mode_ = Mode::Idle;
};

template <class Config>
inline execution::MonteCarloResult fixed_topology_price_only_parallel(
    const PreparedSwapMcWorkload& workload,
    const PreparedSwapKernelShape& kernel_shape,
    const Config& config,
    std::size_t requested_threads = 0) {
  const std::size_t threads = execution::resolve_thread_count(requested_threads, config.paths);
  FixedTopologyMcRunner<rng::SobolNormalGenerator> runner(threads, workload, kernel_shape);
  return runner.price_only(workload, kernel_shape, config);
}

template <class Config>
inline execution::MonteCarloResult fixed_topology_aad_parallel(
    const PreparedSwapMcWorkload& workload,
    const PreparedSwapKernelShape& kernel_shape,
    const Config& config,
    std::size_t requested_threads = 0) {
  const std::size_t threads = execution::resolve_thread_count(requested_threads, config.paths);
  FixedTopologyMcRunner<rng::SobolNormalGenerator> runner(threads, workload, kernel_shape);
  return runner.price_aad(workload, kernel_shape, config);
}
}  // namespace rates
