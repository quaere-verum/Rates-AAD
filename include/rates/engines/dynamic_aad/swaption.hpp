#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <thread>
#include <vector>

#include "aad/context.hpp"
#include "execution/aggregator.hpp"
#include "execution/execution.hpp"
#include "execution/kernel_timing.hpp"
#include "execution/mc_run_config.hpp"
#include "rng/sobol_normal.hpp"
#include "rates/engines/dynamic_aad/swaption_workload.hpp"

namespace rates {

inline double fixed_swaption_path_value_and_gradient(
    const PreparedEuropeanSwaptionMcWorkload& workload,
    const std::vector<double>& normals,
    FixedSwaptionAadWorkspace& workspace) {
  std::fill(workspace.gradient.begin(), workspace.gradient.end(), 0.0);

  double intrinsic = 0.0;
  {
    execution::CurrentKernelTimingScope timing(execution::KernelTimingBucket::Forward);
    double factor = 0.0;
    double log_df = 0.0;
    const double* const step_zero_rates = workload.step_zero_rates().data();
    const std::size_t* const run_start = workload.observation_run_start().data();
    const std::size_t* const run_count = workload.observation_run_count().data();
    double* const dfs = workspace.observation_dfs.data();
    for (std::size_t step = 0; step < workload.steps(); ++step) {
      factor = workload.phi() * factor + workload.shock_scale() * normals[step];
      log_df -= workload.dt() * (step_zero_rates[step] + factor);
      const std::size_t begin = run_start[step];
      const std::size_t end = begin + run_count[step];
      for (std::size_t observation = begin; observation < end; ++observation) {
        dfs[observation] = std::exp(log_df);
      }
    }
    for (std::size_t observation = 0; observation < workload.observations();
         ++observation) {
      intrinsic += workload.df_adjoints()[observation] * dfs[observation];
    }
  }

  const double exercise_indicator = intrinsic > 0.0 ? 1.0 : 0.0;
  {
    execution::CurrentKernelTimingScope timing(execution::KernelTimingBucket::Reverse);
    double log_adjoint_carry = 0.0;
    const std::size_t* const run_start = workload.observation_run_start().data();
    const std::size_t* const run_count = workload.observation_run_count().data();
    const std::size_t* const scatter_count = workload.scatter_count().data();
    const std::size_t* const first_idx = workload.scatter_first_idx().data();
    const std::size_t* const second_idx = workload.scatter_second_idx().data();
    const double* const first_weight = workload.scatter_first_weight().data();
    const double* const second_weight = workload.scatter_second_weight().data();
    const double* const dfs = workspace.observation_dfs.data();
    double* const gradient = workspace.gradient.data();
    for (std::size_t step = workload.steps(); step > 0; --step) {
      const std::size_t step_index = step - 1;
      const std::size_t begin = run_start[step_index];
      const std::size_t end = begin + run_count[step_index];
      for (std::size_t observation = end; observation > begin; --observation) {
        const std::size_t index = observation - 1;
        log_adjoint_carry += exercise_indicator *
                             workload.df_adjoints()[index] * dfs[index];
      }
      const double zero_adjoint = -workload.dt() * log_adjoint_carry;
      if (scatter_count[step_index] >= 1) {
        gradient[first_idx[step_index]] +=
            first_weight[step_index] * zero_adjoint;
        if (scatter_count[step_index] == 2) {
          gradient[second_idx[step_index]] +=
              second_weight[step_index] * zero_adjoint;
        }
      }
    }
  }

  return intrinsic * exercise_indicator;
}

#if defined(RATES_AAD_ENABLE_AVX2)
inline void fixed_swaption_batch4_values_and_gradients(
    const PreparedEuropeanSwaptionMcWorkload& workload,
    FixedSwaptionAadBatch4Workspace& workspace) {
  using util::simd::Vec4d;

  Vec4d intrinsic(0.0);
  Vec4d indicator(0.0);
  {
    execution::CurrentKernelTimingScope timing(execution::KernelTimingBucket::Forward);
    Vec4d factor(0.0);
    Vec4d log_df(0.0);
    const Vec4d dt(workload.dt());
    const Vec4d phi(workload.phi());
    const Vec4d shock_scale(workload.shock_scale());
    const double* const step_zero_rates = workload.step_zero_rates().data();
    const std::size_t* const run_start = workload.observation_run_start().data();
    const std::size_t* const run_count = workload.observation_run_count().data();
    for (std::size_t step = 0; step < workload.steps(); ++step) {
      const Vec4d normal = Vec4d::loadu(workspace.normals.data() + step * 4);
      factor = phi * factor + shock_scale * normal;
      log_df = log_df - dt * (Vec4d(step_zero_rates[step]) + factor);
      const std::size_t begin = run_start[step];
      const std::size_t end = begin + run_count[step];
      for (std::size_t observation = begin; observation < end; ++observation) {
        workspace.observation_dfs[observation] = exp_approx(log_df);
      }
    }
    for (std::size_t observation = 0; observation < workload.observations();
         ++observation) {
      intrinsic = intrinsic +
                  Vec4d(workload.df_adjoints()[observation]) *
                      workspace.observation_dfs[observation];
    }
    indicator = util::simd::blend(
        Vec4d(0.0), Vec4d(1.0), util::simd::cmp_gt(intrinsic, Vec4d(0.0)));
    (intrinsic * indicator).storeu(workspace.pv.data());
  }

  {
    execution::CurrentKernelTimingScope reverse_timing(execution::KernelTimingBucket::Reverse);
    std::fill(workspace.gradient.begin(), workspace.gradient.end(), 0.0);
    Vec4d log_adjoint_carry(0.0);
    const Vec4d dt(workload.dt());
    const std::size_t* const run_start = workload.observation_run_start().data();
    const std::size_t* const run_count = workload.observation_run_count().data();
    const std::size_t* const scatter_count = workload.scatter_count().data();
    const std::size_t* const first_idx = workload.scatter_first_idx().data();
    const std::size_t* const second_idx = workload.scatter_second_idx().data();
    const double* const first_weight = workload.scatter_first_weight().data();
    const double* const second_weight = workload.scatter_second_weight().data();
    double* const gradient = workspace.gradient.data();
    for (std::size_t step = workload.steps(); step > 0; --step) {
      const std::size_t step_index = step - 1;
      const std::size_t begin = run_start[step_index];
      const std::size_t end = begin + run_count[step_index];
      for (std::size_t observation = end; observation > begin; --observation) {
        const std::size_t index = observation - 1;
        log_adjoint_carry =
            log_adjoint_carry +
            indicator * Vec4d(workload.df_adjoints()[index]) *
                workspace.observation_dfs[index];
      }
      const Vec4d zero_adjoint = (Vec4d(0.0) - dt) * log_adjoint_carry;
      if (scatter_count[step_index] >= 1) {
        const std::size_t first = first_idx[step_index];
        const Vec4d current = Vec4d::loadu(gradient + first * 4);
        (current + Vec4d(first_weight[step_index]) * zero_adjoint)
            .storeu(gradient + first * 4);
        if (scatter_count[step_index] == 2) {
          const std::size_t second = second_idx[step_index];
          const Vec4d current_second = Vec4d::loadu(gradient + second * 4);
          (current_second + Vec4d(second_weight[step_index]) * zero_adjoint)
              .storeu(gradient + second * 4);
        }
      }
    }
  }
}
#endif

inline aad::FastActive fastactive_swaption_path_value(
    const PreparedEuropeanSwaptionMcWorkload& workload,
    const aad::TapeMath& math,
    FastActiveSwaptionWorkspace& workspace) {
  aad::FastActive log_df = math.constant(0.0);
  double factor = 0.0;
  std::size_t observation = 0;
  for (std::size_t step = 0; step < workload.steps(); ++step) {
    factor = workload.phi() * factor + workload.shock_scale() * workspace.normals[step];
    const std::size_t left = workload.interp_left()[step];
    const std::size_t right = workload.interp_right()[step];
    aad::FastActive zero_rate = workspace.zero_rates[left];
    if (left != right) {
      zero_rate = math.linear_combination_2(
          workload.interp_w_left()[step], workspace.zero_rates[left],
          workload.interp_w_right()[step], workspace.zero_rates[right]);
    }
    log_df = math.linear_combination_2(
        1.0, log_df, -workload.dt(), zero_rate, -workload.dt() * factor);

    while (observation < workload.observations() &&
           workload.observation_step_indices()[observation] == step) {
      workspace.observation_dfs[observation] = math.exp(log_df);
      ++observation;
    }
  }

  aad::FastActive intrinsic = math.constant(0.0);
  for (std::size_t i = 0; i < workload.observations(); ++i) {
    intrinsic = math.add_scaled(
        intrinsic, workload.df_adjoints()[i], workspace.observation_dfs[i]);
  }
  const double indicator = intrinsic.value > 0.0 ? 1.0 : 0.0;
  return math.mul(intrinsic, indicator);
}

template <class Rng>
inline void fixed_swaption_aad_accumulate_into(
    const PreparedEuropeanSwaptionMcWorkload& workload,
    const execution::MonteCarloRunConfig& config,
    std::size_t first_path,
    std::size_t path_count,
    Rng& rng,
    FixedSwaptionAadWorkspace& scalar_workspace,
#if defined(RATES_AAD_ENABLE_AVX2)
    FixedSwaptionAadBatch4Workspace& batch_workspace,
#endif
    execution::MonteCarloAccumulator& accumulator) {
  accumulator.reset(workload.active_inputs());
  execution::add_current_paths(path_count);
  rng.reserve_dimension(workload.steps());
  rng.begin_path_range(config.seed, first_path, path_count, workload.steps());

#if defined(RATES_AAD_ENABLE_AVX2)
  const std::size_t batches = path_count / 4;
  for (std::size_t batch = 0; batch < batches; ++batch) {
    {
      execution::CurrentKernelTimingScope timing(execution::KernelTimingBucket::RngFill);
      rng.next_4_path_normals_step_major(batch_workspace.normals.data());
    }
    fixed_swaption_batch4_values_and_gradients(workload, batch_workspace);
    {
      execution::CurrentKernelTimingScope timing(execution::KernelTimingBucket::Accumulate);
      accumulator.add_batch4_strided(batch_workspace.pv.data(),
                                     batch_workspace.gradient.data(),
                                     workload.active_inputs(), 4);
    }
  }
  const std::size_t tail = path_count - batches * 4;
#else
  const std::size_t batches = 0;
  const std::size_t tail = path_count;
#endif

  for (std::size_t local = 0; local < tail; ++local) {
    {
      execution::CurrentKernelTimingScope timing(execution::KernelTimingBucket::RngFill);
      rng.next_path_normals(scalar_workspace.normals.data());
    }
    const double pv = fixed_swaption_path_value_and_gradient(
        workload, scalar_workspace.normals, scalar_workspace);
    {
      execution::CurrentKernelTimingScope timing(execution::KernelTimingBucket::Accumulate);
      accumulator.add(pv, scalar_workspace.gradient);
    }
  }
  (void)batches;
}

template <class Rng>
inline void fastactive_swaption_aad_accumulate_into(
    const PreparedEuropeanSwaptionMcWorkload& workload,
    const execution::MonteCarloRunConfig& config,
    std::size_t first_path,
    std::size_t path_count,
    Rng& rng,
    FastActiveSwaptionWorkspace& workspace,
    execution::MonteCarloAccumulator& accumulator) {
  accumulator.reset(workload.active_inputs());
  execution::add_current_paths(path_count);
  workspace.prepare_for_workload(workload);
  rng.reserve_dimension(workload.steps());
  rng.begin_path_range(config.seed, first_path, path_count, workload.steps());

  for (std::size_t local = 0; local < path_count; ++local) {
    {
      execution::CurrentKernelTimingScope timing(execution::KernelTimingBucket::RngFill);
      rng.next_path_normals(workspace.normals.data());
    }
    aad::FastActive pv;
    {
      execution::CurrentKernelTimingScope timing(execution::KernelTimingBucket::Forward);
      workspace.context.reset();
      const aad::TapeMath math(workspace.context.tape());
      for (std::size_t i = 0; i < workload.active_inputs(); ++i) {
        workspace.zero_rates[i] = math.variable(workload.curve().zero_rates[i]);
      }
      pv = fastactive_swaption_path_value(workload, math, workspace);
    }
    {
      execution::CurrentKernelTimingScope timing(execution::KernelTimingBucket::Reverse);
      workspace.context.mark_output_and_reverse_fresh(pv);
      for (std::size_t i = 0; i < workload.active_inputs(); ++i) {
        workspace.gradient[i] = workspace.context.tape().derivative(
            FastActiveSwaptionWorkspace::active_leaf_node(i));
      }
    }
    {
      execution::CurrentKernelTimingScope timing(execution::KernelTimingBucket::Accumulate);
      accumulator.add(pv.value, workspace.gradient,
                      workspace.context.tape().node_count());
    }
    workspace.context.tape().enable_topology_replay();
  }
}

template <class AccumulateFn>
inline execution::MonteCarloResult run_swaption_parallel(std::size_t requested_threads,
                                          std::size_t paths,
                                          std::size_t active_inputs,
                                          AccumulateFn&& accumulate_fn) {
  const std::size_t threads = execution::resolve_thread_count(requested_threads, paths);
  std::vector<execution::PaddedAccumulator> partials;
  partials.reserve(threads);
  for (std::size_t i = 0; i < threads; ++i) {
    partials.emplace_back(active_inputs);
  }
  std::vector<std::thread> workers;
  workers.reserve(threads);
  for (std::size_t i = 0; i < threads; ++i) {
    const execution::PathRange range = execution::range_for_worker(paths, i, threads);
    workers.emplace_back([&, i, range] {
      accumulate_fn(i, range, partials[i].accumulator);
    });
  }
  for (std::thread& worker : workers) {
    worker.join();
  }
  execution::MonteCarloAccumulator reduced(active_inputs);
  for (const execution::PaddedAccumulator& partial : partials) {
    reduced.merge(partial.accumulator);
  }
  return reduced.result();
}

inline execution::MonteCarloResult fixed_swaption_aad_parallel(
    const PreparedEuropeanSwaptionMcWorkload& workload,
    const execution::MonteCarloRunConfig& config,
    std::size_t requested_threads) {
  const std::size_t threads = execution::resolve_thread_count(requested_threads, config.paths);
  std::vector<rng::SobolNormalGenerator> rngs(threads);
  std::vector<FixedSwaptionAadWorkspace> scalar_workspaces;
  scalar_workspaces.reserve(threads);
#if defined(RATES_AAD_ENABLE_AVX2)
  std::vector<FixedSwaptionAadBatch4Workspace> batch_workspaces;
  batch_workspaces.reserve(threads);
#endif
  for (std::size_t i = 0; i < threads; ++i) {
    scalar_workspaces.emplace_back(workload);
#if defined(RATES_AAD_ENABLE_AVX2)
    batch_workspaces.emplace_back(workload);
#endif
  }
  return run_swaption_parallel(
      threads, config.paths, workload.active_inputs(),
      [&](std::size_t worker, execution::PathRange range, execution::MonteCarloAccumulator& accumulator) {
        fixed_swaption_aad_accumulate_into(
            workload, config, range.begin, range.count, rngs[worker],
            scalar_workspaces[worker],
#if defined(RATES_AAD_ENABLE_AVX2)
            batch_workspaces[worker],
#endif
            accumulator);
      });
}

inline execution::MonteCarloResult fastactive_swaption_aad_parallel(
    const PreparedEuropeanSwaptionMcWorkload& workload,
    const execution::MonteCarloRunConfig& config,
    std::size_t requested_threads) {
  const std::size_t threads = execution::resolve_thread_count(requested_threads, config.paths);
  std::vector<rng::SobolNormalGenerator> rngs(threads);
  std::vector<FastActiveSwaptionWorkspace> workspaces;
  workspaces.reserve(threads);
  for (std::size_t i = 0; i < threads; ++i) {
    workspaces.emplace_back(workload);
  }
  return run_swaption_parallel(
      threads, config.paths, workload.active_inputs(),
      [&](std::size_t worker, execution::PathRange range, execution::MonteCarloAccumulator& accumulator) {
        fastactive_swaption_aad_accumulate_into(
            workload, config, range.begin, range.count, rngs[worker],
            workspaces[worker], accumulator);
      });
}

}  // namespace rates
