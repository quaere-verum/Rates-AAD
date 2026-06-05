#include "rates/engines/compiled/detail/compiled_xva_exposure_detail.hpp"

#include <algorithm>
#include <stdexcept>
#include <thread>

#include "execution/execution.hpp"
#include "rates/engines/kernels/compiled_kernel_batch4.hpp"
#include "rates/xva/default_weights.hpp"
#include "rng/sobol_normal.hpp"

namespace rates {

#if defined(RATES_AAD_ENABLE_AVX2) && defined(RATES_AAD_ENABLE_AVX512)
util::simd::Vec8d xva_continuation_value8(
    const rates::FrozenExercisePolicy& policy,
    std::size_t exercise_index,
    util::simd::Vec8d intrinsic) {
  using util::simd::Vec8d;
  const std::size_t required = rates::lsm_basis_size(policy.basis);
  if (policy.coefficients_per_exercise < required) {
    throw std::invalid_argument("frozen policy coefficient stride is too small");
  }
  const std::size_t offset = exercise_index * policy.coefficients_per_exercise;
  if (offset + required > policy.coefficients.size()) {
    throw std::invalid_argument("frozen policy coefficient vector is too small");
  }
  const double* const c = policy.coefficients.data() + offset;
  switch (policy.basis) {
    case rates::LsmBasis::Constant:
      return Vec8d(c[0]);
    case rates::LsmBasis::Intrinsic:
      return Vec8d(c[0]) + Vec8d(c[1]) * intrinsic;
  }
  return Vec8d(c[0]);
}

void add_swap_profile_to_net_batch8(const XvaTradeExposureSchedule& schedule,
                                    const XvaBatch8TradeWorkspace& workspace,
                                    std::vector<util::simd::Vec8d>& net_values) {
  using util::simd::Vec8d;
  Vec8d running_cashflow_value(0.0);
  const std::vector<std::uint32_t>& cashflow_event_steps =
      schedule.cashflow_run_event_steps.empty()
          ? schedule.cashflow_event_steps
          : schedule.cashflow_run_event_steps;
  const std::vector<std::uint32_t>& cashflow_event_indices =
      schedule.cashflow_run_event_indices.empty()
          ? schedule.cashflow_event_indices
          : schedule.cashflow_run_event_indices;
  const std::vector<double>& cashflow_amounts =
      schedule.cashflow_run_amounts.empty() ? schedule.cashflow_amounts
                                            : schedule.cashflow_run_amounts;
  std::size_t cashflow_cursor = cashflow_amounts.size();
  for (std::size_t exposure = schedule.event_indices.size(); exposure > 0;) {
    --exposure;
    const std::uint32_t exposure_step = schedule.event_steps[exposure];
    while (cashflow_cursor > 0 &&
           cashflow_event_steps[cashflow_cursor - 1] > exposure_step) {
      running_cashflow_value =
          running_cashflow_value +
          Vec8d(cashflow_amounts[cashflow_cursor - 1]) *
              workspace.event_dfs[cashflow_event_indices[cashflow_cursor - 1]];
      --cashflow_cursor;
    }
    if (exposure_step < schedule.maturity_step) {
      net_values[exposure] =
          net_values[exposure] +
          Vec8d(schedule.value_offset) *
              workspace.event_dfs[schedule.event_indices[exposure]] +
          running_cashflow_value;
    }
  }
}

void add_swap_profile_adjoints_batch8(
    const XvaTradeExposureSchedule& schedule,
    const std::vector<util::simd::Vec8d>& exposure_coefficients,
    XvaBatch8TradeWorkspace& workspace) {
  using util::simd::Vec8d;
  Vec8d prefix_coeff(0.0);
  std::size_t exposure_cursor = 0;
  const std::vector<std::uint32_t>& cashflow_event_steps =
      schedule.cashflow_run_event_steps.empty()
          ? schedule.cashflow_event_steps
          : schedule.cashflow_run_event_steps;
  const std::vector<std::uint32_t>& cashflow_event_indices =
      schedule.cashflow_run_event_indices.empty()
          ? schedule.cashflow_event_indices
          : schedule.cashflow_run_event_indices;
  const std::vector<double>& cashflow_amounts =
      schedule.cashflow_run_amounts.empty() ? schedule.cashflow_amounts
                                            : schedule.cashflow_run_amounts;
  for (std::size_t cashflow = 0; cashflow < cashflow_amounts.size(); ++cashflow) {
    while (exposure_cursor < schedule.event_steps.size() &&
           schedule.event_steps[exposure_cursor] <
               cashflow_event_steps[cashflow]) {
      if (schedule.event_steps[exposure_cursor] < schedule.maturity_step) {
        prefix_coeff = prefix_coeff + exposure_coefficients[exposure_cursor];
      }
      ++exposure_cursor;
    }
    workspace.event_df_adjoints[cashflow_event_indices[cashflow]] =
        workspace.event_df_adjoints[cashflow_event_indices[cashflow]] +
        prefix_coeff * Vec8d(cashflow_amounts[cashflow]);
  }

  for (std::size_t exposure = 0; exposure < schedule.event_indices.size();
       ++exposure) {
    if (schedule.event_steps[exposure] < schedule.maturity_step) {
      workspace.event_df_adjoints[schedule.event_indices[exposure]] =
          workspace.event_df_adjoints[schedule.event_indices[exposure]] +
          exposure_coefficients[exposure] * Vec8d(schedule.value_offset);
    }
  }
}

util::simd::Vec8d european_exercise_intrinsic_batch8(
    const XvaTradeExposureSchedule& schedule,
    const XvaBatch8TradeWorkspace& workspace) {
  using util::simd::Vec8d;
  Vec8d intrinsic(0.0);
  const bool has_runs = !schedule.exercise_first_run.empty();
  const std::size_t begin = has_runs ? schedule.exercise_first_run.front()
                                     : schedule.exercise_first_cashflow.front();
  const std::size_t end =
      begin + (has_runs ? schedule.exercise_run_count.front()
                        : schedule.exercise_cashflow_count.front());
  const std::vector<std::uint32_t>& cashflow_event_indices =
      has_runs ? schedule.cashflow_run_event_indices
               : schedule.cashflow_event_indices;
  const std::vector<double>& cashflow_amounts =
      has_runs ? schedule.cashflow_run_amounts : schedule.cashflow_amounts;
  for (std::size_t cashflow = begin; cashflow < end; ++cashflow) {
    intrinsic =
        intrinsic + Vec8d(cashflow_amounts[cashflow]) *
                        workspace.event_dfs[cashflow_event_indices[cashflow]];
  }
  return intrinsic;
}

void add_european_profile_to_net_batch8(
    const XvaTradeExposureSchedule& schedule,
    util::simd::Vec8d intrinsic,
    std::vector<util::simd::Vec8d>& net_values) {
  using util::simd::Vec8d;
  const std::size_t exposures = schedule.event_indices.size();
  const std::size_t net_offset =
      net_values.size() == exposures ? 0 : schedule.netting_set_id * exposures;
  const Vec8d positive_intrinsic = util::simd::blend(
      Vec8d(0.0), intrinsic, util::simd::cmp_gt(intrinsic, Vec8d(0.0)));
  for (std::size_t exposure = 0;
       exposure < schedule.first_exercise_live_exposure_count;
       ++exposure) {
    net_values[net_offset + exposure] =
        net_values[net_offset + exposure] + positive_intrinsic;
  }
}

void add_european_profile_adjoints_batch8(
    const XvaTradeExposureSchedule& schedule,
    const std::vector<util::simd::Vec8d>& exposure_coefficients,
    util::simd::Vec8d intrinsic,
    XvaBatch8TradeWorkspace& workspace) {
  using util::simd::Vec8d;
  const std::size_t exposures = schedule.event_indices.size();
  const std::size_t net_offset = exposure_coefficients.size() == exposures
                                     ? 0
                                     : schedule.netting_set_id * exposures;
  const Vec8d active = util::simd::blend(
      Vec8d(0.0), Vec8d(1.0), util::simd::cmp_gt(intrinsic, Vec8d(0.0)));
  Vec8d coeff_sum(0.0);
  for (std::size_t exposure = 0;
       exposure < schedule.first_exercise_live_exposure_count;
       ++exposure) {
    coeff_sum = coeff_sum + exposure_coefficients[net_offset + exposure];
  }
  coeff_sum = coeff_sum * active;
  const bool has_runs = !schedule.exercise_first_run.empty();
  const std::size_t begin = has_runs ? schedule.exercise_first_run.front()
                                     : schedule.exercise_first_cashflow.front();
  const std::size_t end =
      begin + (has_runs ? schedule.exercise_run_count.front()
                        : schedule.exercise_cashflow_count.front());
  const std::vector<std::uint32_t>& cashflow_event_indices =
      has_runs ? schedule.cashflow_run_event_indices
               : schedule.cashflow_event_indices;
  const std::vector<double>& cashflow_amounts =
      has_runs ? schedule.cashflow_run_amounts : schedule.cashflow_amounts;
  for (std::size_t cashflow = begin; cashflow < end; ++cashflow) {
    workspace.event_df_adjoints[cashflow_event_indices[cashflow]] =
        workspace.event_df_adjoints[cashflow_event_indices[cashflow]] +
        coeff_sum * Vec8d(cashflow_amounts[cashflow]);
  }
}

void fill_bermudan_intrinsics_batch8(
    const XvaTradeExposureSchedule& schedule,
    const XvaBatch8TradeWorkspace& workspace,
    std::vector<util::simd::Vec8d>& intrinsics) {
  using util::simd::Vec8d;
  std::fill(intrinsics.begin(), intrinsics.end(), Vec8d(0.0));
  const bool has_runs = !schedule.exercise_first_run.empty();
  const std::vector<std::uint32_t>& cashflow_event_indices =
      has_runs ? schedule.cashflow_run_event_indices
               : schedule.cashflow_event_indices;
  const std::vector<double>& cashflow_amounts =
      has_runs ? schedule.cashflow_run_amounts : schedule.cashflow_amounts;
  for (std::size_t exercise = 0; exercise < schedule.exercise_event_steps.size();
       ++exercise) {
    Vec8d intrinsic(0.0);
    const std::size_t begin = has_runs
                                  ? schedule.exercise_first_run[exercise]
                                  : schedule.exercise_first_cashflow[exercise];
    const std::size_t end =
        begin + (has_runs ? schedule.exercise_run_count[exercise]
                          : schedule.exercise_cashflow_count[exercise]);
    for (std::size_t cashflow = begin; cashflow < end; ++cashflow) {
      intrinsic =
          intrinsic + Vec8d(cashflow_amounts[cashflow]) *
                          workspace.event_dfs[cashflow_event_indices[cashflow]];
    }
    intrinsics[exercise] = intrinsic;
  }
}

util::simd::Vec8d selected_bermudan_intrinsic_batch8(
    const XvaTradeExposureSchedule& schedule,
    const rates::FrozenExercisePolicy& policy,
    std::size_t first_future_exercise,
    const std::vector<util::simd::Vec8d>& intrinsics) {
  using util::simd::Vec8d;
  Vec8d selected(0.0);
  Vec8d unselected(1.0);
  for (std::size_t exercise = first_future_exercise;
       exercise < schedule.exercise_event_steps.size(); ++exercise) {
    const Vec8d intrinsic = intrinsics[exercise];
    const Vec8d continuation =
        xva_continuation_value8(policy, exercise, intrinsic);
    const __mmask8 exercise_mask =
        util::simd::cmp_gt(intrinsic, Vec8d(0.0)) &
        util::simd::cmp_gt(intrinsic, continuation);
    const Vec8d take = util::simd::blend(Vec8d(0.0), unselected, exercise_mask);
    selected = util::simd::blend(selected, intrinsic,
                                 util::simd::cmp_gt(take, Vec8d(0.0)));
    unselected = unselected - take;
    if (util::simd::movemask(util::simd::cmp_gt(unselected, Vec8d(0.0))) == 0) {
      break;
    }
  }
  return selected;
}

void add_bermudan_profile_to_net_batch8(
    const rates::FrozenExercisePolicy& policy,
    const XvaTradeExposureSchedule& schedule,
    const std::vector<util::simd::Vec8d>& intrinsics,
    std::vector<util::simd::Vec8d>& net_values) {
  const std::size_t exposures = schedule.event_indices.size();
  const std::size_t net_offset =
      net_values.size() == exposures ? 0 : schedule.netting_set_id * exposures;
  for (std::size_t exposure = 0; exposure < schedule.event_steps.size();
       ++exposure) {
    const std::uint32_t first_future =
        schedule.first_future_exercise_by_exposure[exposure];
    if (first_future >= schedule.exercise_event_steps.size()) {
      continue;
    }
    net_values[net_offset + exposure] =
        net_values[net_offset + exposure] +
        selected_bermudan_intrinsic_batch8(schedule, policy, first_future,
                                           intrinsics);
  }
}

void add_bermudan_profile_adjoints_batch8(
    const rates::FrozenExercisePolicy& policy,
    const XvaTradeExposureSchedule& schedule,
    const std::vector<util::simd::Vec8d>& exposure_coefficients,
    const std::vector<util::simd::Vec8d>& intrinsics,
    std::vector<util::simd::Vec8d>& exercise_coefficients,
    XvaBatch8TradeWorkspace& workspace) {
  using util::simd::Vec8d;
  const std::size_t exposures = schedule.event_indices.size();
  const std::size_t net_offset = exposure_coefficients.size() == exposures
                                     ? 0
                                     : schedule.netting_set_id * exposures;
  std::fill(exercise_coefficients.begin(), exercise_coefficients.end(),
            Vec8d(0.0));
  for (std::size_t exposure = 0; exposure < schedule.event_steps.size();
       ++exposure) {
    const std::uint32_t first_future =
        schedule.first_future_exercise_by_exposure[exposure];
    if (first_future >= schedule.exercise_event_steps.size()) {
      continue;
    }
    Vec8d unselected(1.0);
    for (std::size_t exercise = first_future;
         exercise < schedule.exercise_event_steps.size(); ++exercise) {
      const Vec8d intrinsic = intrinsics[exercise];
      const Vec8d continuation =
          xva_continuation_value8(policy, exercise, intrinsic);
      const __mmask8 exercise_mask =
          util::simd::cmp_gt(intrinsic, Vec8d(0.0)) &
          util::simd::cmp_gt(intrinsic, continuation);
      const Vec8d take =
          util::simd::blend(Vec8d(0.0), unselected, exercise_mask);
      exercise_coefficients[exercise] =
          exercise_coefficients[exercise] +
          take * exposure_coefficients[net_offset + exposure];
      unselected = unselected - take;
      if (util::simd::movemask(util::simd::cmp_gt(unselected, Vec8d(0.0))) == 0) {
        break;
      }
    }
  }

  const bool has_runs = !schedule.exercise_first_run.empty();
  const std::vector<std::uint32_t>& cashflow_event_indices =
      has_runs ? schedule.cashflow_run_event_indices
               : schedule.cashflow_event_indices;
  const std::vector<double>& cashflow_amounts =
      has_runs ? schedule.cashflow_run_amounts : schedule.cashflow_amounts;
  for (std::size_t exercise = 0; exercise < schedule.exercise_event_steps.size();
       ++exercise) {
    const Vec8d coeff = exercise_coefficients[exercise];
    const std::size_t begin = has_runs
                                  ? schedule.exercise_first_run[exercise]
                                  : schedule.exercise_first_cashflow[exercise];
    const std::size_t end =
        begin + (has_runs ? schedule.exercise_run_count[exercise]
                          : schedule.exercise_cashflow_count[exercise]);
    for (std::size_t cashflow = begin; cashflow < end; ++cashflow) {
      workspace.event_df_adjoints[cashflow_event_indices[cashflow]] =
          workspace.event_df_adjoints[cashflow_event_indices[cashflow]] +
          coeff * Vec8d(cashflow_amounts[cashflow]);
    }
  }
}

void event_time_forward_dfs_batch8(const rates::SparsePathData& path,
                                   rng::SobolNormalGenerator& rng,
                                   XvaBatch8TradeWorkspace& workspace) {
  using util::simd::Vec8d;
  workspace.event_dfs[0] = Vec8d(1.0);
  Vec8d x(0.0);
  Vec8d log_df(0.0);
  for (std::size_t interval = 0; interval < path.intervals.size(); ++interval) {
    const rates::SparsePathIntervalData& step = path.intervals[interval];
    const Vec8d z1 = rng.current_8_path_normal(2 * interval);
    const Vec8d z2 = rng.current_8_path_normal(2 * interval + 1);
    const Vec8d integral_x = Vec8d(step.beta) * x +
                             Vec8d(step.integral_z1) * z1 +
                             Vec8d(step.integral_z2) * z2;
    x = Vec8d(step.phi) * x + Vec8d(step.eta_z1) * z1;
    log_df = log_df + Vec8d(step.deterministic_log_df_increment) - integral_x;
    workspace.event_dfs[interval + 1] = rates::compiled_exp_exact(log_df);
  }
  rng.advance_8_paths();
}

void event_time_reverse_zero_rate_adjoints_batch8(
    const rates::SparsePathData& path,
    XvaBatch8TradeWorkspace& workspace) {
  using util::simd::Vec8d;
  std::fill(workspace.gradient.begin(), workspace.gradient.end(), 0.0);

  auto scatter_point = [&](std::size_t point, const Vec8d& coeff) {
    const rates::SparsePathPointData& p = path.points[point];
    const double t = path.grid.times[point];
    double* const gradient = workspace.gradient.data();
    if (p.left < path.active_inputs) {
      const Vec8d current = Vec8d::loadu(gradient + p.left * 8);
      (current + Vec8d(-t * p.w_left) * coeff).storeu(gradient + p.left * 8);
    }
    if (p.right != p.left && p.right < path.active_inputs) {
      const Vec8d current = Vec8d::loadu(gradient + p.right * 8);
      (current + Vec8d(-t * p.w_right) * coeff).storeu(gradient + p.right * 8);
    }
  };

  Vec8d carry(0.0);
  for (std::size_t i = path.grid.times.size(); i > 1; --i) {
    const std::size_t point = i - 1;
    carry = carry +
            workspace.event_df_adjoints[point] * workspace.event_dfs[point];
    scatter_point(point, carry);
    scatter_point(point - 1, Vec8d(0.0) - carry);
  }
}

void run_event_time_xva_batch8_worker_range(
    const CompiledXvaExposureBook& book,
    const CompiledXvaExposureRunConfig& spec,
    const rates::XvaConfig& xva_config,
    const rates::XvaDefaultWeights& default_weights,
    const XvaCompiledExposureSchedules& schedules,
    std::size_t first_path,
    std::size_t path_count,
    XvaWorkerPartial& partial) {
  const std::size_t batches = path_count / 8;
  const std::size_t batch_paths = batches * 8;
  const XvaExposureWorkspacePlan batch4_workspace_plan =
      make_xva_exposure_workspace_plan(
          schedules, xva_config.exposure_times.size(),
          ExposureWorkspacePolicy::Dense,
          !xva_config.csa_by_netting_set.empty());
  if (batches == 0) {
    run_event_time_xva_batch4_worker_range(book, spec, xva_config,
                                           default_weights, schedules,
                                           batch4_workspace_plan, first_path,
                                           path_count, partial);
    return;
  }

  execution::KernelTimingContext timing_context(&partial.timing);
  rng::SobolNormalGenerator rng;
  const std::size_t sobol_dimension = book.sparse_path.grid.sobol_dimension();
  rng.reserve_dimension(sobol_dimension);
  rng.begin_path_range(spec.seed, first_path, batch_paths, sobol_dimension);

  XvaBatch8TradeWorkspace workspace(book.sparse_path.grid.times.size(),
                                    spec.active_inputs);
  std::vector<util::simd::Vec8d> net_values(xva_config.exposure_times.size(),
                                            util::simd::Vec8d(0.0));
  std::vector<util::simd::Vec8d> exposure_coefficients(
      xva_config.exposure_times.size(), util::simd::Vec8d(0.0));
  std::vector<util::simd::Vec8d> swaption_intrinsics(
      book.swaptions.size(), util::simd::Vec8d(0.0));
  std::vector<std::vector<util::simd::Vec8d>> bermudan_exercise_intrinsics;
  std::vector<std::vector<util::simd::Vec8d>> bermudan_exercise_coefficients;
  bermudan_exercise_intrinsics.reserve(book.bermudans.size());
  bermudan_exercise_coefficients.reserve(book.bermudans.size());
  for (const XvaTradeExposureSchedule& schedule : schedules.bermudans) {
    bermudan_exercise_intrinsics.emplace_back(
        schedule.exercise_event_steps.size(), util::simd::Vec8d(0.0));
    bermudan_exercise_coefficients.emplace_back(
        schedule.exercise_event_steps.size(), util::simd::Vec8d(0.0));
  }

  const double lgd_c = 1.0 - xva_config.counterparty.recovery;
  const double lgd_o = 1.0 - xva_config.own.recovery;
  partial.timing.paths += batch_paths;

  alignas(64) double net_lanes[8];
  alignas(64) double path_objective_lanes[8];
  for (std::size_t batch = 0; batch < batches; ++batch) {
    {
      execution::CurrentKernelTimingScope timing(execution::KernelTimingBucket::DiscountFactor);
      std::fill(workspace.event_df_adjoints.begin(),
                workspace.event_df_adjoints.end(), util::simd::Vec8d(0.0));
      event_time_forward_dfs_batch8(book.sparse_path, rng, workspace);
    }

    {
      execution::CurrentKernelTimingScope timing(execution::KernelTimingBucket::Exposure);
      std::fill(net_values.begin(), net_values.end(), util::simd::Vec8d(0.0));
      std::fill(exposure_coefficients.begin(), exposure_coefficients.end(),
                util::simd::Vec8d(0.0));

      for (std::size_t trade = 0; trade < schedules.swaps.size(); ++trade) {
        add_swap_profile_to_net_batch8(schedules.swaps[trade], workspace,
                                       net_values);
      }
      for (std::size_t trade = 0; trade < schedules.swaptions.size(); ++trade) {
        const util::simd::Vec8d intrinsic =
            european_exercise_intrinsic_batch8(schedules.swaptions[trade],
                                               workspace);
        swaption_intrinsics[trade] = intrinsic;
        add_european_profile_to_net_batch8(schedules.swaptions[trade],
                                           intrinsic, net_values);
      }
      for (std::size_t trade = 0; trade < schedules.bermudans.size(); ++trade) {
        fill_bermudan_intrinsics_batch8(schedules.bermudans[trade], workspace,
                                        bermudan_exercise_intrinsics[trade]);
        add_bermudan_profile_to_net_batch8(
            book.bermudan_policies[trade], schedules.bermudans[trade],
            bermudan_exercise_intrinsics[trade], net_values);
      }

      util::simd::Vec8d path_objective(0.0);
      for (std::size_t exposure = 0; exposure < net_values.size(); ++exposure) {
        const util::simd::Vec8d net_value = net_values[exposure];
        net_value.storeu(net_lanes);
        for (std::size_t lane = 0; lane < 8; ++lane) {
          partial.epe_sum[exposure] += std::max(net_lanes[lane], 0.0);
          partial.ene_sum[exposure] += std::max(-net_lanes[lane], 0.0);
        }
        const util::simd::Vec8d cva_coeff(
            lgd_c * default_weights.cva_default_weights[exposure]);
        const util::simd::Vec8d dva_coeff(
            lgd_o * default_weights.dva_default_weights[exposure]);
        const util::simd::Vec8d coeff =
            util::simd::blend(util::simd::Vec8d(0.0), cva_coeff,
                              util::simd::cmp_gt(
                                  net_value, util::simd::Vec8d(0.0))) +
            util::simd::blend(util::simd::Vec8d(0.0), dva_coeff,
                              util::simd::cmp_lt(
                                  net_value, util::simd::Vec8d(0.0)));
        exposure_coefficients[exposure] = coeff;
        path_objective = path_objective + coeff * net_value;
      }
      path_objective.storeu(path_objective_lanes);

      for (std::size_t trade = 0; trade < schedules.swaps.size(); ++trade) {
        add_swap_profile_adjoints_batch8(schedules.swaps[trade],
                                         exposure_coefficients, workspace);
      }
      for (std::size_t trade = 0; trade < schedules.swaptions.size(); ++trade) {
        add_european_profile_adjoints_batch8(
            schedules.swaptions[trade], exposure_coefficients,
            swaption_intrinsics[trade], workspace);
      }
      for (std::size_t trade = 0; trade < schedules.bermudans.size(); ++trade) {
        add_bermudan_profile_adjoints_batch8(
            book.bermudan_policies[trade], schedules.bermudans[trade],
            exposure_coefficients, bermudan_exercise_intrinsics[trade],
            bermudan_exercise_coefficients[trade], workspace);
      }
    }

    {
      execution::CurrentKernelTimingScope timing(execution::KernelTimingBucket::Reverse);
      event_time_reverse_zero_rate_adjoints_batch8(book.sparse_path, workspace);
    }
    {
      execution::CurrentKernelTimingScope timing(execution::KernelTimingBucket::Accumulate);
      partial.accumulator.add_batch4_strided(path_objective_lanes,
                                            workspace.gradient.data(),
                                            spec.active_inputs, 8);
      partial.accumulator.add_batch4_strided(path_objective_lanes + 4,
                                            workspace.gradient.data() + 4,
                                            spec.active_inputs, 8);
    }
  }

  const std::size_t tail = path_count - batch_paths;
  if (tail != 0) {
    run_event_time_xva_batch4_worker_range(book, spec, xva_config,
                                           default_weights, schedules,
                                           batch4_workspace_plan,
                                           first_path + batch_paths, tail,
                                           partial);
  }
}

CompiledXvaExposureRunResult run_event_time_xva_avx512_batch8_parallel(
    const CompiledXvaExposureBook& book,
    const CompiledXvaExposureRunConfig& spec,
    const rates::XvaConfig& xva_config,
    std::size_t requested_threads) {
  const XvaCompiledExposureSchedules schedules =
    make_sparse_xva_exposure_schedules(book, xva_config.exposure_times);
  const rates::XvaDefaultWeights default_weights =
      rates::make_xva_default_weights(xva_config);
  const std::size_t threads =
      execution::resolve_thread_count(requested_threads, spec.paths);
  std::vector<XvaWorkerPartial> partials;
  partials.reserve(threads);
  for (std::size_t i = 0; i < threads; ++i) {
    partials.emplace_back(spec.active_inputs, xva_config.exposure_times.size());
  }

  std::vector<std::thread> workers;
  workers.reserve(threads);
  for (std::size_t worker = 0; worker < threads; ++worker) {
    const execution::PathRange range = execution::range_for_worker(spec.paths, worker, threads);
    workers.emplace_back([&, worker, range] {
      run_event_time_xva_batch8_worker_range(
          book, spec, xva_config, default_weights, schedules, range.begin,
          range.count, partials[worker]);
    });
  }
  for (std::thread& worker : workers) {
    worker.join();
  }
  return reduce_xva_partials(xva_config, spec, partials);
}
#endif

}  // namespace rates

