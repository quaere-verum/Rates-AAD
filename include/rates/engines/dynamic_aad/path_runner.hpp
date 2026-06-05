#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include "aad/context.hpp"
#include "execution/aggregator.hpp"
#include "execution/execution.hpp"
#include "execution/kernel_timing.hpp"
#include "execution/mc_run_config.hpp"
#include "rng/sobol_normal.hpp"
#include "execution/workload_shape.hpp"
#include "rates/engines/workspaces/prepared_workload.hpp"
#include "rates/engines/dynamic_aad/prepared_swap_pricing.hpp"
#include "rates/engines/dynamic_aad/swap_path_workspace.hpp"

namespace execution {

namespace detail {

template <class Rng, class = void>
struct HasPathRangeApi : std::false_type {};

template <class Rng>
struct HasPathRangeApi<
    Rng,
    std::void_t<
        decltype(std::declval<Rng&>().reserve_dimension(std::declval<std::size_t>())),
        decltype(std::declval<Rng&>().begin_path_range(
            std::declval<std::uint64_t>(), std::declval<std::size_t>(),
            std::declval<std::size_t>(), std::declval<std::size_t>())),
        decltype(std::declval<Rng&>().next_path_normals(std::declval<double*>()))>>
    : std::true_type {};

template <class Rng, class = void>
struct HasCapacityBytes : std::false_type {};

template <class Rng>
struct HasCapacityBytes<
    Rng,
    std::void_t<decltype(std::declval<const Rng&>().capacity_bytes())>>
    : std::true_type {};

template <class Rng>
inline void prepare_rng_for_range(Rng& rng,
                                  std::uint64_t seed,
                                  std::size_t first_path,
                                  std::size_t path_count,
                                  std::size_t dimension) {
  if constexpr (HasPathRangeApi<Rng>::value) {
    rng.reserve_dimension(dimension);
    rng.begin_path_range(seed, first_path, path_count, dimension);
  } else {
    (void)rng;
    (void)seed;
    (void)first_path;
    (void)path_count;
    (void)dimension;
  }
}

template <class Rng>
inline void fill_rng_path(Rng& rng,
                          std::uint64_t seed,
                          std::size_t path_index,
                          double* out,
                          std::size_t count) {
  if constexpr (HasPathRangeApi<Rng>::value) {
    (void)seed;
    (void)path_index;
    (void)count;
    rng.next_path_normals(out);
  } else {
    rng.fill_path_normals(seed, path_index, out, count);
  }
}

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

}  // namespace detail


template <class Rng = rng::SobolNormalGenerator>
class ParallelMcRunner {
 public:
  ParallelMcRunner(std::size_t thread_count, WorkloadShape shape, Rng rng = Rng{})
      : workers_(thread_count),
        shape_(shape),
        rng_(rng) {
    const std::size_t thread_count_resolved = workers_.thread_count();
    passive_workspaces_.reserve(thread_count_resolved);
    aad_workspaces_.reserve(thread_count_resolved);
    partials_.reserve(thread_count_resolved);
    rngs_.reserve(thread_count_resolved);
    timing_partials_.resize(thread_count_resolved);
    for (std::size_t i = 0; i < thread_count_resolved; ++i) {
      passive_workspaces_.emplace_back(shape_);
      aad_workspaces_.emplace_back(shape_);
      partials_.emplace_back(shape_.active_inputs);
      rngs_.push_back(rng_);
    }
    workers_.start([this](std::size_t worker_index) { worker_task(worker_index); });
  }

  ParallelMcRunner(const ParallelMcRunner&) = delete;
  ParallelMcRunner& operator=(const ParallelMcRunner&) = delete;

  ~ParallelMcRunner() = default;

  std::size_t thread_count() const noexcept { return workers_.thread_count(); }
  const WorkloadShape& shape() const noexcept { return shape_; }

  McResult price_only(const rates::PreparedSwapMcWorkload& workload,
                      const McRunConfig& config) {
    run(workload, config, Mode::PriceOnly);
    McAccumulator reduced(0);
    {
      KernelTimingScope timing(last_timing_.merge_seconds);
      for (const PaddedAccumulator& partial : partials_) {
        reduced.merge(partial.accumulator);
      }
    }
    return reduced.result();
  }

  McResult price_aad(const rates::PreparedSwapMcWorkload& workload,
                     const McRunConfig& config) {
    run(workload, config, Mode::Aad);
    McAccumulator reduced(workload.active_inputs());
    {
      KernelTimingScope timing(last_timing_.merge_seconds);
      for (const PaddedAccumulator& partial : partials_) {
        reduced.merge(partial.accumulator);
      }
    }
    return reduced.result();
  }

  McResult bump_and_revalue(const rates::PreparedSwapMcWorkload& workload,
                            const McRunConfig& config,
                            double bump_size = 1.0e-5) {
    McResult result = price_only(workload, config);
    result.gradients.assign(workload.active_inputs(), 0.0);
    result.average_tape_nodes = 0.0;

    std::vector<rates::PreparedSwapMcWorkload> up_workloads;
    std::vector<rates::PreparedSwapMcWorkload> down_workloads;
    up_workloads.reserve(workload.active_inputs());
    down_workloads.reserve(workload.active_inputs());
    for (std::size_t i = 0; i < workload.active_inputs(); ++i) {
      rates::CurveDefinition up = workload.curve();
      rates::CurveDefinition down = workload.curve();
      up.zero_rates[i] += bump_size;
      down.zero_rates[i] -= bump_size;
      up_workloads.emplace_back(
          std::move(up), workload.swap(), workload.model(), workload.active_inputs());
      down_workloads.emplace_back(
          std::move(down), workload.swap(), workload.model(), workload.active_inputs());
    }

    for (std::size_t i = 0; i < workload.active_inputs(); ++i) {
      const double up_price = price_only(up_workloads[i], config).price;
      const double down_price = price_only(down_workloads[i], config).price;
      result.gradients[i] = (up_price - down_price) / (2.0 * bump_size);
    }
    return result;
  }

  std::vector<std::thread::id> worker_ids() const {
    return workers_.worker_ids();
  }

  std::size_t workspace_capacity_bytes() const noexcept {
    std::size_t total = 0;
    for (const PassiveThreadWorkspace& workspace : passive_workspaces_) {
      total += detail::vector_capacity_bytes(workspace.normals);
      total += detail::vector_capacity_bytes(workspace.discount_factors);
    }
    for (const AadThreadWorkspace& workspace : aad_workspaces_) {
      total += detail::vector_capacity_bytes(workspace.normals);
      total += detail::vector_capacity_bytes(workspace.zero_rates);
      total += detail::vector_capacity_bytes(workspace.discount_factors);
      total += detail::vector_capacity_bytes(workspace.gradient);
      total += detail::vector_capacity_bytes(workspace.topology_payment_steps);
      total += detail::vector_capacity_bytes(workspace.topology_scatter_first);
      total += detail::vector_capacity_bytes(workspace.topology_scatter_second);
      total += detail::vector_capacity_bytes(workspace.topology_scatter_count);
      total += workspace.context.tape().capacity_bytes();
    }
    for (const Rng& rng : rngs_) {
      total += detail::rng_capacity_bytes(rng);
    }
    return total;
  }

  const KernelTimingStats& last_timing() const noexcept { return last_timing_; }

 private:
  enum class Mode { Idle, PriceOnly, Aad };

  void run(const rates::PreparedSwapMcWorkload& workload,
           const McRunConfig& config,
           Mode mode) {
#ifndef NDEBUG
    if (workload.shape().path_steps != shape_.path_steps ||
        workload.shape().outputs != shape_.outputs ||
        workload.shape().active_inputs != shape_.active_inputs ||
        workload.shape().passive_inputs != shape_.passive_inputs) {
      throw std::invalid_argument("ParallelMcRunner workload shape mismatch");
    }
#endif
    workload_ = &workload;
    config_ = &config;
    mode_ = mode;
#if defined(RATES_AAD_ENABLE_BENCH_TIMING_SPLITS)
    last_timing_.reset();
    for (KernelTimingStats& timing : timing_partials_) {
      timing.reset();
    }
#endif
    workers_.run();
#if defined(RATES_AAD_ENABLE_BENCH_TIMING_SPLITS)
    for (const KernelTimingStats& timing : timing_partials_) {
      last_timing_.merge(timing);
    }
#endif
    mode_ = Mode::Idle;
  }

  void worker_task(std::size_t worker_index) {
    KernelTimingContext timing_context(
        worker_index < timing_partials_.size() ? &timing_partials_[worker_index]
                                               : nullptr);
    const PathRange range =
        range_for_worker(config_->paths, worker_index, workers_.thread_count());
    if (mode_ == Mode::PriceOnly) {
      price_only_mc_accumulate_into(*workload_, *config_, range.begin, range.count,
                                    passive_workspaces_[worker_index],
                                    rngs_[worker_index],
                                    partials_[worker_index].accumulator);
    } else if (mode_ == Mode::Aad) {
      price_aad_mc_accumulate_into(*workload_, *config_, range.begin, range.count,
                                   aad_workspaces_[worker_index],
                                   rngs_[worker_index],
                                   partials_[worker_index].accumulator);
    }
  }

  PersistentWorkerGroup workers_;
  WorkloadShape shape_;
  Rng rng_;
  std::vector<Rng> rngs_;
  std::vector<PassiveThreadWorkspace> passive_workspaces_;
  std::vector<AadThreadWorkspace> aad_workspaces_;
  std::vector<PaddedAccumulator> partials_;
  std::vector<KernelTimingStats> timing_partials_;
  KernelTimingStats last_timing_;

  const rates::PreparedSwapMcWorkload* workload_ = nullptr;
  const McRunConfig* config_ = nullptr;
  Mode mode_ = Mode::Idle;
};

template <class Rng = rng::SobolNormalGenerator>
using DynamicTapeMcRunner = ParallelMcRunner<Rng>;

inline rates::PreparedSwapMcWorkload prepare_swap_mc_workload(
    rates::CurveDefinition curve_definition,
    rates::FixedFloatSwap swap,
    rates::ShortRateModel model,
    const McRunConfig& config) {
  return rates::PreparedSwapMcWorkload(
      std::move(curve_definition), swap, model, config.active_inputs,
      config.tape_reserve_nodes);
}

template <class Rng>
void price_only_mc_accumulate_into(const rates::PreparedSwapMcWorkload& workload,
                                   const McRunConfig& config,
                                   std::size_t first_path,
                                   std::size_t path_count,
                                   PassiveThreadWorkspace& workspace,
                                   Rng& rng,
                                   McAccumulator& accumulator) {
  accumulator.reset(0);
  add_current_paths(path_count);
  detail::prepare_rng_for_range(
      rng, config.seed, first_path, path_count, workload.steps());
  const std::vector<double>& zero_rates = workload.curve().zero_rates;
  for (std::size_t local = 0; local < path_count; ++local) {
    const std::size_t path = first_path + local;
    {
      CurrentKernelTimingScope timing(KernelTimingBucket::RngFill);
      detail::fill_rng_path(
          rng, config.seed, path, workspace.normals.data(), workload.steps());
    }
    double pv = 0.0;
    {
      CurrentKernelTimingScope timing(KernelTimingBucket::Forward);
      pv = rates::pathwise_swap_pv_prepared(
          workload, zero_rates, workspace.normals, workspace.discount_factors);
    }
    {
      CurrentKernelTimingScope timing(KernelTimingBucket::Accumulate);
      accumulator.add_value(pv);
    }
  }
}

template <class Rng>
McAccumulator price_only_mc_accumulate(const rates::PreparedSwapMcWorkload& workload,
                                       const McRunConfig& config,
                                       std::size_t first_path,
                                       std::size_t path_count,
                                       PassiveThreadWorkspace& workspace,
                                       Rng& rng) {
  McAccumulator accumulator(0);
  price_only_mc_accumulate_into(
      workload, config, first_path, path_count, workspace, rng, accumulator);
  return accumulator;
}

template <class Rng>
McResult price_only_mc_range(const rates::PreparedSwapMcWorkload& workload,
                             const McRunConfig& config,
                             std::size_t first_path,
                             std::size_t path_count,
                             PassiveThreadWorkspace& workspace,
                             Rng& rng) {
  return price_only_mc_accumulate(
             workload, config, first_path, path_count, workspace, rng)
      .result();
}

inline McResult price_only_mc_range(const rates::PreparedSwapMcWorkload& workload,
                                    const McRunConfig& config,
                                    std::size_t first_path,
                                    std::size_t path_count,
                                    PassiveThreadWorkspace& workspace) {
  rng::SobolNormalGenerator rng;
  return price_only_mc_range(workload, config, first_path, path_count, workspace, rng);
}

template <class Rng>
void price_aad_mc_accumulate_into(const rates::PreparedSwapMcWorkload& workload,
                                  const McRunConfig& config,
                                  std::size_t first_path,
                                  std::size_t path_count,
                                  AadThreadWorkspace& workspace,
                                  Rng& rng,
                                  McAccumulator& accumulator) {
  accumulator.reset(workload.active_inputs());
  add_current_paths(path_count);
  workspace.prepare_for_workload(
      workload, std::max(workload.shape().tape_nodes, config.tape_reserve_nodes));
  detail::prepare_rng_for_range(
      rng, config.seed, first_path, path_count, workload.steps());
  for (std::size_t local = 0; local < path_count; ++local) {
    const std::size_t path = first_path + local;
    {
      CurrentKernelTimingScope timing(KernelTimingBucket::RngFill);
      detail::fill_rng_path(
          rng, config.seed, path, workspace.normals.data(), workload.steps());
    }
    aad::FastActive pv;
    {
      CurrentKernelTimingScope timing(KernelTimingBucket::Forward);
      workspace.context.reset();
      const aad::TapeMath math(workspace.context.tape());

      for (std::size_t i = 0; i < workload.active_inputs(); ++i) {
        workspace.zero_rates[i] = math.variable(workload.curve().zero_rates[i]);
      }

      pv = rates::pathwise_swap_pv_prepared_fast(
          workload, workspace.zero_rates, workspace.normals,
          workspace.discount_factors, math);
    }
    {
      CurrentKernelTimingScope timing(KernelTimingBucket::Reverse);
      workspace.context.mark_output_and_reverse_fresh(pv);
      for (std::size_t i = 0; i < workload.active_inputs(); ++i) {
        workspace.gradient[i] =
            workspace.context.tape().derivative(
                AadThreadWorkspace::active_leaf_node(i));
      }
    }
    {
      CurrentKernelTimingScope timing(KernelTimingBucket::Accumulate);
      accumulator.add(
          pv.value, workspace.gradient, workspace.context.tape().node_count());
    }
    workspace.mark_topology_recorded(workload);
  }
}

template <class Rng>
McAccumulator price_aad_mc_accumulate(const rates::PreparedSwapMcWorkload& workload,
                                      const McRunConfig& config,
                                      std::size_t first_path,
                                      std::size_t path_count,
                                      AadThreadWorkspace& workspace,
                                      Rng& rng) {
  McAccumulator accumulator(workload.active_inputs());
  price_aad_mc_accumulate_into(
      workload, config, first_path, path_count, workspace, rng, accumulator);
  return accumulator;
}

template <class Rng>
McResult price_aad_mc_range(const rates::PreparedSwapMcWorkload& workload,
                            const McRunConfig& config,
                            std::size_t first_path,
                            std::size_t path_count,
                            AadThreadWorkspace& workspace,
                            Rng& rng) {
  return price_aad_mc_accumulate(
             workload, config, first_path, path_count, workspace, rng)
      .result();
}

inline McResult price_aad_mc_range(const rates::PreparedSwapMcWorkload& workload,
                                   const McRunConfig& config,
                                   std::size_t first_path,
                                   std::size_t path_count,
                                   AadThreadWorkspace& workspace) {
  rng::SobolNormalGenerator rng;
  return price_aad_mc_range(workload, config, first_path, path_count, workspace, rng);
}

template <class Rng>
McResult price_only_mc_parallel_one_shot(const rates::PreparedSwapMcWorkload& workload,
                                         const McRunConfig& config,
                                         std::size_t thread_count,
                                         const Rng& rng) {
  ParallelMcRunner<Rng> runner(thread_count, workload.shape(), rng);
  return runner.price_only(workload, config);
}

template <class Rng>
McResult price_only_mc_parallel(const rates::PreparedSwapMcWorkload& workload,
                                const McRunConfig& config,
                                std::size_t thread_count,
                                const Rng& rng) {
  return price_only_mc_parallel_one_shot(workload, config, thread_count, rng);
}

inline McResult price_only_mc_parallel(const rates::PreparedSwapMcWorkload& workload,
                                       const McRunConfig& config,
                                       std::size_t thread_count = 0) {
  return price_only_mc_parallel_one_shot(
      workload, config, thread_count, rng::SobolNormalGenerator{});
}

template <class Rng>
McResult price_aad_mc_parallel_one_shot(const rates::PreparedSwapMcWorkload& workload,
                                        const McRunConfig& config,
                                        std::size_t thread_count,
                                        const Rng& rng) {
  ParallelMcRunner<Rng> runner(thread_count, workload.shape(), rng);
  return runner.price_aad(workload, config);
}

template <class Rng>
McResult price_aad_mc_parallel(const rates::PreparedSwapMcWorkload& workload,
                               const McRunConfig& config,
                               std::size_t thread_count,
                               const Rng& rng) {
  return price_aad_mc_parallel_one_shot(workload, config, thread_count, rng);
}

inline McResult price_aad_mc_parallel(const rates::PreparedSwapMcWorkload& workload,
                                      const McRunConfig& config,
                                      std::size_t thread_count = 0) {
  return price_aad_mc_parallel_one_shot(
      workload, config, thread_count, rng::SobolNormalGenerator{});
}

template <class Rng>
McResult bump_and_revalue_mc_parallel_one_shot(const rates::PreparedSwapMcWorkload& workload,
                                               const McRunConfig& config,
                                               std::size_t thread_count,
                                               const Rng& rng,
                                               double bump_size = 1.0e-5) {
  ParallelMcRunner<Rng> runner(thread_count, workload.shape(), rng);
  return runner.bump_and_revalue(workload, config, bump_size);
}

template <class Rng>
McResult bump_and_revalue_mc_parallel(const rates::PreparedSwapMcWorkload& workload,
                                      const McRunConfig& config,
                                      std::size_t thread_count,
                                      const Rng& rng,
                                      double bump_size = 1.0e-5) {
  return bump_and_revalue_mc_parallel_one_shot(
      workload, config, thread_count, rng, bump_size);
}

inline McResult bump_and_revalue_mc_parallel(const rates::PreparedSwapMcWorkload& workload,
                                             const McRunConfig& config,
                                             std::size_t thread_count = 0,
                                             double bump_size = 1.0e-5) {
  return bump_and_revalue_mc_parallel_one_shot(
      workload, config, thread_count, rng::SobolNormalGenerator{}, bump_size);
}

inline McResult price_only_mc(const rates::CurveDefinition& curve_definition,
                              const rates::FixedFloatSwap& swap,
                              const rates::ShortRateModel& model,
                              const McRunConfig& config) {
  const rates::PreparedSwapMcWorkload workload =
      prepare_swap_mc_workload(curve_definition, swap, model, config);
  PassiveThreadWorkspace workspace(workload);
  return price_only_mc_range(workload, config, 0, config.paths, workspace);
}

inline McResult price_aad_mc(const rates::CurveDefinition& curve_definition,
                             const rates::FixedFloatSwap& swap,
                             const rates::ShortRateModel& model,
                             const McRunConfig& config) {
  const rates::PreparedSwapMcWorkload workload =
      prepare_swap_mc_workload(curve_definition, swap, model, config);
  AadThreadWorkspace workspace(workload);
  return price_aad_mc_range(workload, config, 0, config.paths, workspace);
}

inline McResult bump_and_revalue_mc(const rates::CurveDefinition& curve_definition,
                                    const rates::FixedFloatSwap& swap,
                                    const rates::ShortRateModel& model,
                                    const McRunConfig& config,
                                    double bump_size = 1.0e-5) {
  const rates::PreparedSwapMcWorkload workload =
      prepare_swap_mc_workload(curve_definition, swap, model, config);
  return bump_and_revalue_mc_parallel(workload, config, 1, bump_size);
}

inline McResult price_only_mc_range(const rates::CurveDefinition& curve_definition,
                                    const rates::FixedFloatSwap& swap,
                                    const rates::ShortRateModel& model,
                                    std::uint64_t seed,
                                    std::size_t first_path,
                                    std::size_t path_count) {
  McRunConfig config{path_count, seed, 0, 0};
  const rates::PreparedSwapMcWorkload workload =
      prepare_swap_mc_workload(curve_definition, swap, model, config);
  PassiveThreadWorkspace workspace(workload);
  return price_only_mc_range(workload, config, first_path, path_count, workspace);
}

}  // namespace execution

namespace mc {

template <class Rng = rng::SobolNormalGenerator>
using ParallelMcRunner = execution::ParallelMcRunner<Rng>;
using execution::bump_and_revalue_mc;
using execution::bump_and_revalue_mc_parallel;
using execution::bump_and_revalue_mc_parallel_one_shot;
using execution::prepare_swap_mc_workload;
using execution::price_aad_mc;
using execution::price_aad_mc_accumulate;
using execution::price_aad_mc_accumulate_into;
using execution::price_aad_mc_parallel;
using execution::price_aad_mc_parallel_one_shot;
using execution::price_aad_mc_range;
using execution::price_only_mc;
using execution::price_only_mc_accumulate;
using execution::price_only_mc_accumulate_into;
using execution::price_only_mc_parallel;
using execution::price_only_mc_parallel_one_shot;
using execution::price_only_mc_range;

template <class Rng = rng::SobolNormalGenerator>
using DynamicTapeMcRunner = execution::ParallelMcRunner<Rng>;

}  // namespace mc
