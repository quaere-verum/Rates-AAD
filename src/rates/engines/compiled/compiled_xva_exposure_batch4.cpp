#include "rates/engines/compiled/detail/compiled_xva_exposure_detail.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <thread>

#include "execution/execution.hpp"
#include "rates/engines/kernels/compiled_kernel_batch4.hpp"
#include "rates/xva/csa_exposure.hpp"
#include "rates/xva/default_weights.hpp"
#include "rng/sobol_normal.hpp"

namespace rates {

#if defined(RATES_AAD_ENABLE_AVX2)
constexpr std::uint32_t kInvalidExposurePair =
    std::numeric_limits<std::uint32_t>::max();

std::uint32_t exposure_pair_index(const XvaExposureWorkspacePlan& plan,
                                  std::uint32_t netting_set,
                                  std::size_t exposure) {
  const std::size_t dense_index =
      static_cast<std::size_t>(netting_set) * plan.exposures + exposure;
  return dense_index < plan.dense_pair_to_active_pair.size()
             ? plan.dense_pair_to_active_pair[dense_index]
             : kInvalidExposurePair;
}

void add_net_value(const XvaExposureWorkspacePlan& plan,
                   std::uint32_t netting_set,
                   std::size_t exposure,
                   util::simd::Vec4d value,
                   std::vector<util::simd::Vec4d>& net_values) {
  const std::uint32_t pair = exposure_pair_index(plan, netting_set, exposure);
  if (pair != kInvalidExposurePair) {
    net_values[pair] = net_values[pair] + value;
  }
}

util::simd::Vec4d exposure_coefficient(
    const XvaExposureWorkspacePlan& plan,
    const std::vector<util::simd::Vec4d>& exposure_coefficients,
    std::uint32_t netting_set,
    std::size_t exposure) {
  const std::uint32_t pair = exposure_pair_index(plan, netting_set, exposure);
  return pair == kInvalidExposurePair ? util::simd::Vec4d(0.0)
                                      : exposure_coefficients[pair];
}

util::simd::Vec4d xva_continuation_value4(
    const rates::FrozenExercisePolicy& policy,
    std::size_t exercise_index,
    util::simd::Vec4d intrinsic) {
  using util::simd::Vec4d;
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
      return Vec4d(c[0]);
    case rates::LsmBasis::Intrinsic:
      return Vec4d(c[0]) + Vec4d(c[1]) * intrinsic;
  }
  return Vec4d(c[0]);
}


void xva_forward_event_dfs_batch4(
    const rates::CompiledRatesWorkload& workload,
    const double* normals,
    XvaBatchTradeWorkspace& workspace) {
  using util::simd::Vec4d;
  const Vec4d dt(workload.grid.dt);
  const Vec4d phi(std::exp(-workload.model.mean_reversion * workload.grid.dt));
  const Vec4d shock_scale(workload.model.sigma * std::sqrt(workload.grid.dt));
  Vec4d factor(0.0);
  Vec4d log_df(0.0);
  const double* const step_zero_rates = workload.curve_steps.zero_rate.data();
  const std::uint32_t* const event_run_start =
      workload.grid.first_event_at_step.data();
  const std::uint32_t* const event_run_count =
      workload.grid.event_count_at_step.data();
  for (std::size_t step = 0; step < workload.grid.steps; ++step) {
    const Vec4d normal = Vec4d::loadu(normals + step * 4);
    factor = phi * factor + shock_scale * normal;
    log_df = log_df - dt * (Vec4d(step_zero_rates[step]) + factor);
    const std::size_t begin = event_run_start[step];
    const std::size_t end = begin + event_run_count[step];
    for (std::size_t event = begin; event < end; ++event) {
      workspace.event_dfs[event] = rates::compiled_exp_approx(log_df);
    }
  }
}

template <rates::CompiledExpMode ExpMode, class Rng>
void xva_forward_book_event_dfs_batch4_stream(
    const CompiledXvaExposureBook& book,
    Rng& rng,
    XvaBatchWorkerWorkspace& workspace) {
  using util::simd::Vec4d;
  const double dt_scalar = compiled_xva_exposure_book_dt(book);
  const Vec4d dt(dt_scalar);
  const Vec4d phi(std::exp(-book.model.mean_reversion * dt_scalar));
  const Vec4d shock_scale(book.model.sigma * std::sqrt(dt_scalar));
  Vec4d factor(0.0);
  Vec4d log_df(0.0);

  for (std::size_t step = 0; step < book.max_steps; ++step) {
    const Vec4d normal = rng.current_4_path_normal(step);
    factor = phi * factor + shock_scale * normal;
    log_df = log_df - dt * (Vec4d(workspace.shared_zero_rates[step]) + factor);
    const Vec4d df = rates::compiled_exp<ExpMode>(log_df);

    const std::size_t run_begin = workspace.shared_df_run_start[step];
    const std::size_t run_end =
        run_begin + workspace.shared_df_run_count[step];
    for (std::size_t run = run_begin; run < run_end; ++run) {
      const XvaBatchEventDfRun& df_run = workspace.shared_df_runs[run];
      util::simd::Vec4d* const values = df_run.values;
      for (std::size_t event = 0; event < df_run.count; ++event) {
        values[event] = df;
      }
    }
  }
  rng.advance_4_paths();
}

void xva_reverse_event_adjoints_batch4(
    const rates::CompiledRatesWorkload& workload,
    XvaBatchTradeWorkspace& workspace) {
  using util::simd::Vec4d;
  std::fill(workspace.gradient.begin(), workspace.gradient.end(), 0.0);
  Vec4d log_adjoint_carry(0.0);
  const Vec4d dt(workload.grid.dt);
  const std::uint32_t* const event_run_start =
      workload.grid.first_event_at_step.data();
  const std::uint32_t* const event_run_count =
      workload.grid.event_count_at_step.data();
  const std::uint8_t* const scatter_count =
      workload.curve_steps.scatter_count.data();
  const std::uint32_t* const first_idx =
      workload.curve_steps.scatter_first_idx.data();
  const std::uint32_t* const second_idx =
      workload.curve_steps.scatter_second_idx.data();
  const double* const first_weight =
      workload.curve_steps.scatter_first_weight.data();
  const double* const second_weight =
      workload.curve_steps.scatter_second_weight.data();
  double* const gradient = workspace.gradient.data();

  for (std::size_t step = workload.grid.steps; step > 0; --step) {
    const std::size_t step_index = step - 1;
    const std::size_t begin = event_run_start[step_index];
    const std::size_t end = begin + event_run_count[step_index];
    for (std::size_t event = end; event > begin; --event) {
      const std::size_t index = event - 1;
      log_adjoint_carry =
          log_adjoint_carry +
          workspace.event_df_adjoints[index] * workspace.event_dfs[index];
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

void add_swap_profile_to_net_batch4(const XvaTradeExposureSchedule& schedule,
                                    const XvaBatchTradeWorkspace& workspace,
                                    const XvaExposureWorkspacePlan& workspace_plan,
                                    std::vector<util::simd::Vec4d>& net_values) {
  using util::simd::Vec4d;
  Vec4d running_cashflow_value(0.0);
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
          Vec4d(cashflow_amounts[cashflow_cursor - 1]) *
              workspace.event_dfs[cashflow_event_indices[cashflow_cursor - 1]];
      --cashflow_cursor;
    }
    const double value_offset =
        schedule.exposure_value_offsets.empty()
            ? schedule.value_offset
            : schedule.exposure_value_offsets[exposure];
    if (!schedule.exposure_value_offsets.empty() ||
        exposure_step < schedule.maturity_step) {
      add_net_value(workspace_plan, schedule.netting_set_id, exposure,
                    Vec4d(value_offset) *
                            workspace.event_dfs[schedule.event_indices[exposure]] +
                        running_cashflow_value,
                    net_values);
    }
  }
}

void add_swap_profile_adjoints_batch4(
    const XvaTradeExposureSchedule& schedule,
    const std::vector<util::simd::Vec4d>& exposure_coefficients,
    const XvaExposureWorkspacePlan& workspace_plan,
    XvaBatchTradeWorkspace& workspace) {
  using util::simd::Vec4d;
  Vec4d prefix_coeff(0.0);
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
        prefix_coeff =
            prefix_coeff +
            exposure_coefficient(workspace_plan, exposure_coefficients,
                                 schedule.netting_set_id, exposure_cursor);
      }
      ++exposure_cursor;
    }
    workspace.event_df_adjoints[cashflow_event_indices[cashflow]] =
        workspace.event_df_adjoints[cashflow_event_indices[cashflow]] +
        prefix_coeff * Vec4d(cashflow_amounts[cashflow]);
  }

  for (std::size_t exposure = 0; exposure < schedule.event_indices.size();
       ++exposure) {
    const double value_offset =
        schedule.exposure_value_offsets.empty()
            ? schedule.value_offset
            : schedule.exposure_value_offsets[exposure];
    if (!schedule.exposure_value_offsets.empty() ||
        schedule.event_steps[exposure] < schedule.maturity_step) {
      workspace.event_df_adjoints[schedule.event_indices[exposure]] =
          workspace.event_df_adjoints[schedule.event_indices[exposure]] +
          exposure_coefficient(workspace_plan, exposure_coefficients,
                               schedule.netting_set_id, exposure) *
              Vec4d(value_offset);
    }
  }
}

util::simd::Vec4d european_exercise_intrinsic_batch4(
    const XvaTradeExposureSchedule& schedule,
    const XvaBatchTradeWorkspace& workspace) {
  using util::simd::Vec4d;
  Vec4d intrinsic(0.0);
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
        intrinsic + Vec4d(cashflow_amounts[cashflow]) *
                        workspace.event_dfs[cashflow_event_indices[cashflow]];
  }
  return intrinsic;
}

void add_european_profile_to_net_batch4(
    const XvaTradeExposureSchedule& schedule,
    util::simd::Vec4d intrinsic,
    const XvaExposureWorkspacePlan& workspace_plan,
    std::vector<util::simd::Vec4d>& net_values) {
  using util::simd::Vec4d;
  const Vec4d positive_intrinsic = util::simd::blend(
      Vec4d(0.0), intrinsic, util::simd::cmp_gt(intrinsic, Vec4d(0.0)));
  for (std::size_t exposure = 0;
       exposure < schedule.first_exercise_live_exposure_count;
       ++exposure) {
    add_net_value(workspace_plan, schedule.netting_set_id, exposure,
                  positive_intrinsic, net_values);
  }
}

void add_european_profile_adjoints_batch4(
    const XvaTradeExposureSchedule& schedule,
    const std::vector<util::simd::Vec4d>& exposure_coefficients,
    const XvaExposureWorkspacePlan& workspace_plan,
    util::simd::Vec4d intrinsic,
    XvaBatchTradeWorkspace& workspace) {
  using util::simd::Vec4d;
  const Vec4d active = util::simd::blend(
      Vec4d(0.0), Vec4d(1.0), util::simd::cmp_gt(intrinsic, Vec4d(0.0)));
  Vec4d coeff_sum(0.0);
  for (std::size_t exposure = 0;
       exposure < schedule.first_exercise_live_exposure_count;
       ++exposure) {
    coeff_sum =
        coeff_sum + exposure_coefficient(workspace_plan, exposure_coefficients,
                                         schedule.netting_set_id, exposure);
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
        coeff_sum * Vec4d(cashflow_amounts[cashflow]);
  }
}

void fill_bermudan_intrinsics_batch4(
    const XvaTradeExposureSchedule& schedule,
    const XvaBatchTradeWorkspace& workspace,
    std::vector<util::simd::Vec4d>& intrinsics) {
  using util::simd::Vec4d;
  std::fill(intrinsics.begin(), intrinsics.end(), Vec4d(0.0));
  const bool has_runs = !schedule.exercise_first_run.empty();
  const std::vector<std::uint32_t>& cashflow_event_indices =
      has_runs ? schedule.cashflow_run_event_indices
               : schedule.cashflow_event_indices;
  const std::vector<double>& cashflow_amounts =
      has_runs ? schedule.cashflow_run_amounts : schedule.cashflow_amounts;
  for (std::size_t exercise = 0; exercise < schedule.exercise_event_steps.size();
       ++exercise) {
    Vec4d intrinsic(0.0);
    const std::size_t begin = has_runs
                                  ? schedule.exercise_first_run[exercise]
                                  : schedule.exercise_first_cashflow[exercise];
    const std::size_t end =
        begin + (has_runs ? schedule.exercise_run_count[exercise]
                          : schedule.exercise_cashflow_count[exercise]);
    for (std::size_t cashflow = begin; cashflow < end; ++cashflow) {
      intrinsic =
          intrinsic + Vec4d(cashflow_amounts[cashflow]) *
                          workspace.event_dfs[cashflow_event_indices[cashflow]];
    }
    intrinsics[exercise] = intrinsic;
  }
}

util::simd::Vec4d selected_bermudan_intrinsic_batch4(
    const XvaTradeExposureSchedule& schedule,
    const rates::FrozenExercisePolicy& policy,
    std::size_t first_future_exercise,
    const std::vector<util::simd::Vec4d>& intrinsics) {
  using util::simd::Vec4d;
  Vec4d selected(0.0);
  Vec4d unselected(1.0);
  for (std::size_t exercise = first_future_exercise;
       exercise < schedule.exercise_event_steps.size(); ++exercise) {
    const Vec4d intrinsic = intrinsics[exercise];
    const Vec4d continuation =
        xva_continuation_value4(policy, exercise, intrinsic);
    const __m256d exercise_mask = _mm256_and_pd(
        util::simd::cmp_gt(intrinsic, Vec4d(0.0)),
        util::simd::cmp_gt(intrinsic, continuation));
    const Vec4d take = util::simd::blend(Vec4d(0.0), unselected, exercise_mask);
    selected = util::simd::blend(selected, intrinsic,
                                 util::simd::cmp_gt(take, Vec4d(0.0)));
    unselected = unselected - take;
    if (util::simd::movemask(util::simd::cmp_gt(unselected, Vec4d(0.0))) == 0) {
      break;
    }
  }
  return selected;
}

void add_bermudan_profile_to_net_batch4(
    const rates::FrozenExercisePolicy& policy,
    const XvaTradeExposureSchedule& schedule,
    const std::vector<util::simd::Vec4d>& intrinsics,
    const XvaExposureWorkspacePlan& workspace_plan,
    std::vector<util::simd::Vec4d>& net_values) {
  for (std::size_t exposure = 0; exposure < schedule.event_steps.size();
       ++exposure) {
    const std::uint32_t first_future =
        schedule.first_future_exercise_by_exposure[exposure];
    if (first_future >= schedule.exercise_event_steps.size()) {
      continue;
    }
    add_net_value(workspace_plan, schedule.netting_set_id, exposure,
                  selected_bermudan_intrinsic_batch4(schedule, policy,
                                                     first_future, intrinsics),
                  net_values);
  }
}

void add_bermudan_profile_adjoints_batch4(
    const rates::FrozenExercisePolicy& policy,
    const XvaTradeExposureSchedule& schedule,
    const std::vector<util::simd::Vec4d>& exposure_coefficients,
    const XvaExposureWorkspacePlan& workspace_plan,
    const std::vector<util::simd::Vec4d>& intrinsics,
    std::vector<util::simd::Vec4d>& exercise_coefficients,
    XvaBatchTradeWorkspace& workspace) {
  using util::simd::Vec4d;
  std::fill(exercise_coefficients.begin(), exercise_coefficients.end(),
            Vec4d(0.0));
  for (std::size_t exposure = 0; exposure < schedule.event_steps.size();
       ++exposure) {
    const std::uint32_t first_future =
        schedule.first_future_exercise_by_exposure[exposure];
    if (first_future >= schedule.exercise_event_steps.size()) {
      continue;
    }
    Vec4d unselected(1.0);
    for (std::size_t exercise = first_future;
         exercise < schedule.exercise_event_steps.size(); ++exercise) {
      const Vec4d intrinsic = intrinsics[exercise];
      const Vec4d continuation =
          xva_continuation_value4(policy, exercise, intrinsic);
      const __m256d exercise_mask = _mm256_and_pd(
          util::simd::cmp_gt(intrinsic, Vec4d(0.0)),
          util::simd::cmp_gt(intrinsic, continuation));
      const Vec4d take =
          util::simd::blend(Vec4d(0.0), unselected, exercise_mask);
      exercise_coefficients[exercise] =
          exercise_coefficients[exercise] +
          take * exposure_coefficient(workspace_plan, exposure_coefficients,
                                      schedule.netting_set_id, exposure);
      unselected = unselected - take;
      if (util::simd::movemask(util::simd::cmp_gt(unselected, Vec4d(0.0))) == 0) {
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
    const Vec4d coeff = exercise_coefficients[exercise];
    const std::size_t begin = has_runs
                                  ? schedule.exercise_first_run[exercise]
                                  : schedule.exercise_first_cashflow[exercise];
    const std::size_t end =
        begin + (has_runs ? schedule.exercise_run_count[exercise]
                          : schedule.exercise_cashflow_count[exercise]);
    for (std::size_t cashflow = begin; cashflow < end; ++cashflow) {
      workspace.event_df_adjoints[cashflow_event_indices[cashflow]] =
          workspace.event_df_adjoints[cashflow_event_indices[cashflow]] +
          coeff * Vec4d(cashflow_amounts[cashflow]);
    }
  }
}

#endif

#if defined(RATES_AAD_ENABLE_AVX2)
void event_time_forward_dfs_batch4(const rates::SparsePathData& path,
                                   rng::SobolNormalGenerator& rng,
                                   XvaBatchTradeWorkspace& workspace) {
  using util::simd::Vec4d;
  workspace.event_dfs[0] = Vec4d(1.0);
  Vec4d x(0.0);
  Vec4d log_df(0.0);
  for (std::size_t interval = 0; interval < path.intervals.size(); ++interval) {
    const rates::SparsePathIntervalData& step = path.intervals[interval];
    const Vec4d z1 = rng.current_4_path_normal(2 * interval);
    const Vec4d z2 = rng.current_4_path_normal(2 * interval + 1);
    const Vec4d integral_x = Vec4d(step.beta) * x +
                             Vec4d(step.integral_z1) * z1 +
                             Vec4d(step.integral_z2) * z2;
    x = Vec4d(step.phi) * x + Vec4d(step.eta_z1) * z1;
    log_df = log_df + Vec4d(step.deterministic_log_df_increment) - integral_x;
    workspace.event_dfs[interval + 1] = rates::compiled_exp_exact(log_df);
  }
  rng.advance_4_paths();
}

void event_time_reverse_zero_rate_adjoints_batch4(
    const rates::SparsePathData& path,
    XvaBatchTradeWorkspace& workspace) {
  using util::simd::Vec4d;
  std::fill(workspace.gradient.begin(), workspace.gradient.end(), 0.0);

  auto scatter_point = [&](std::size_t point, const Vec4d& coeff) {
    const rates::SparsePathPointData& p = path.points[point];
    const double t = path.grid.times[point];
    double* const gradient = workspace.gradient.data();
    if (p.left < path.active_inputs) {
      const Vec4d current = Vec4d::loadu(gradient + p.left * 4);
      (current + Vec4d(-t * p.w_left) * coeff).storeu(gradient + p.left * 4);
    }
    if (p.right != p.left && p.right < path.active_inputs) {
      const Vec4d current = Vec4d::loadu(gradient + p.right * 4);
      (current + Vec4d(-t * p.w_right) * coeff).storeu(gradient + p.right * 4);
    }
  };

  Vec4d carry(0.0);
  for (std::size_t i = path.grid.times.size(); i > 1; --i) {
    const std::size_t point = i - 1;
    carry = carry +
            workspace.event_df_adjoints[point] * workspace.event_dfs[point];
    scatter_point(point, carry);
    scatter_point(point - 1, Vec4d(0.0) - carry);
  }
}

void run_event_time_xva_batch4_worker_range(
    const CompiledXvaExposureBook& book,
    const CompiledXvaExposureRunConfig& spec,
    const rates::XvaConfig& xva_config,
    const rates::XvaDefaultWeights& default_weights,
    const XvaCompiledExposureSchedules& schedules,
    const XvaExposureWorkspacePlan& workspace_plan,
    std::size_t first_path,
    std::size_t path_count,
    XvaWorkerPartial& partial) {
  const std::size_t batches = path_count / 4;
  const std::size_t batch_paths = batches * 4;
  if (batches == 0) {
    run_event_time_xva_worker_range(book, spec, xva_config, default_weights,
                                    schedules, workspace_plan, first_path,
                                    path_count, partial);
    return;
  }

  execution::KernelTimingContext timing_context(&partial.timing);
  rng::SobolNormalGenerator rng;
  const std::size_t sobol_dimension = book.sparse_path.grid.sobol_dimension();
  rng.reserve_dimension(sobol_dimension);
  rng.begin_path_range(spec.seed, first_path, batch_paths, sobol_dimension);

  XvaBatchTradeWorkspace workspace(book.sparse_path.grid.times.size(),
                                   spec.active_inputs);
  const std::size_t exposures = xva_config.exposure_times.size();
  const std::size_t netting_sets = schedule_netting_set_count(schedules);
  rates::validate_csa_terms_for_netting_sets(xva_config, netting_sets);
  const bool has_csa = !xva_config.csa_by_netting_set.empty();
  const std::size_t workspace_size =
      workspace_plan.policy == ExposureWorkspacePolicy::Dense
          ? netting_sets * exposures
          : workspace_plan.active_netting_exposure_pairs.size();
  std::vector<util::simd::Vec4d> net_values(workspace_size,
                                            util::simd::Vec4d(0.0));
  std::vector<util::simd::Vec4d> exposure_coefficients(
      workspace_size, util::simd::Vec4d(0.0));
  std::vector<util::simd::Vec4d> swaption_intrinsics(
      book.swaptions.size(), util::simd::Vec4d(0.0));
  std::vector<std::vector<util::simd::Vec4d>> bermudan_exercise_intrinsics;
  std::vector<std::vector<util::simd::Vec4d>> bermudan_exercise_coefficients;
  bermudan_exercise_intrinsics.reserve(book.bermudans.size());
  bermudan_exercise_coefficients.reserve(book.bermudans.size());
  for (const XvaTradeExposureSchedule& schedule : schedules.bermudans) {
    bermudan_exercise_intrinsics.emplace_back(
        schedule.exercise_event_steps.size(), util::simd::Vec4d(0.0));
    bermudan_exercise_coefficients.emplace_back(
        schedule.exercise_event_steps.size(), util::simd::Vec4d(0.0));
  }

  const double lgd_c = 1.0 - xva_config.counterparty.recovery;
  const double lgd_o = 1.0 - xva_config.own.recovery;
  partial.timing.paths += batch_paths;

  alignas(32) double net_lanes[4];
  alignas(32) double coeff_lanes[4];
  alignas(32) double path_objective_lanes[4];
  std::array<std::vector<double>, 4> csa_raw_values;
  std::array<std::vector<double>, 4> csa_coefficients;
  std::array<CsaExposurePathScratch, 4> csa_scratch;
  if (has_csa) {
    for (std::size_t lane = 0; lane < 4; ++lane) {
      csa_raw_values[lane].assign(exposures, 0.0);
      csa_coefficients[lane].assign(exposures, 0.0);
      csa_scratch[lane].resize(exposures);
    }
  }
  for (std::size_t batch = 0; batch < batches; ++batch) {
    {
      execution::CurrentKernelTimingScope timing(execution::KernelTimingBucket::DiscountFactor);
      std::fill(workspace.event_df_adjoints.begin(),
                workspace.event_df_adjoints.end(), util::simd::Vec4d(0.0));
      event_time_forward_dfs_batch4(book.sparse_path, rng, workspace);
    }

    {
      execution::CurrentKernelTimingScope timing(execution::KernelTimingBucket::Exposure);
      std::fill(net_values.begin(), net_values.end(), util::simd::Vec4d(0.0));
      std::fill(exposure_coefficients.begin(), exposure_coefficients.end(),
                util::simd::Vec4d(0.0));

      for (std::size_t trade = 0; trade < schedules.swaps.size(); ++trade) {
        add_swap_profile_to_net_batch4(schedules.swaps[trade], workspace,
                                       workspace_plan, net_values);
      }
      for (std::size_t trade = 0; trade < schedules.swaptions.size(); ++trade) {
        const util::simd::Vec4d intrinsic =
            european_exercise_intrinsic_batch4(schedules.swaptions[trade],
                                               workspace);
        swaption_intrinsics[trade] = intrinsic;
        add_european_profile_to_net_batch4(schedules.swaptions[trade],
                                           intrinsic, workspace_plan,
                                           net_values);
      }
      for (std::size_t trade = 0; trade < schedules.bermudans.size(); ++trade) {
        fill_bermudan_intrinsics_batch4(schedules.bermudans[trade], workspace,
                                        bermudan_exercise_intrinsics[trade]);
        add_bermudan_profile_to_net_batch4(
            book.bermudan_policies[trade], schedules.bermudans[trade],
            bermudan_exercise_intrinsics[trade], workspace_plan, net_values);
      }

      if (!has_csa) {
        util::simd::Vec4d path_objective(0.0);
        for (std::size_t pair_index = 0;
             pair_index < workspace_plan.active_netting_exposure_pairs.size();
             ++pair_index) {
            const XvaNettingExposurePair& pair =
                workspace_plan.active_netting_exposure_pairs[pair_index];
            const std::size_t exposure = pair.exposure_index;
            const util::simd::Vec4d net_value = net_values[pair_index];
            net_value.storeu(net_lanes);
            for (std::size_t lane = 0; lane < 4; ++lane) {
              partial.epe_sum[exposure] += std::max(net_lanes[lane], 0.0);
              partial.ene_sum[exposure] += std::max(-net_lanes[lane], 0.0);
            }
            const util::simd::Vec4d cva_coeff(
                lgd_c * default_weights.cva_default_weights[exposure]);
            const util::simd::Vec4d dva_coeff(
                lgd_o * default_weights.dva_default_weights[exposure]);
            const util::simd::Vec4d coeff =
                util::simd::blend(util::simd::Vec4d(0.0), cva_coeff,
                                  util::simd::cmp_gt(
                                      net_value, util::simd::Vec4d(0.0))) +
                util::simd::blend(util::simd::Vec4d(0.0), dva_coeff,
                                  util::simd::cmp_lt(
                                      net_value, util::simd::Vec4d(0.0)));
            exposure_coefficients[pair_index] = coeff;
            path_objective = path_objective + coeff * net_value;
        }
        path_objective.storeu(path_objective_lanes);
      } else {
        std::fill(path_objective_lanes, path_objective_lanes + 4, 0.0);
        for (std::uint32_t netting_set : workspace_plan.active_netting_sets) {
          const CsaTerms& csa_terms =
              csa_terms_for_netting_set(xva_config, netting_set, netting_sets);
          for (std::size_t lane = 0; lane < 4; ++lane) {
            std::fill(csa_raw_values[lane].begin(), csa_raw_values[lane].end(),
                      0.0);
          }
          for (std::size_t exposure = 0; exposure < exposures; ++exposure) {
            const std::uint32_t pair_index =
                exposure_pair_index(workspace_plan, netting_set, exposure);
            if (pair_index == kInvalidExposurePair) {
              continue;
            }
            net_values[pair_index].storeu(net_lanes);
            for (std::size_t lane = 0; lane < 4; ++lane) {
              csa_raw_values[lane][exposure] = net_lanes[lane];
            }
          }
          for (std::size_t lane = 0; lane < 4; ++lane) {
            apply_csa_exposure_path(csa_terms, xva_config.exposure_times,
                                    csa_raw_values[lane], default_weights,
                                    lgd_c, lgd_o, partial.epe_sum,
                                    partial.ene_sum,
                                    path_objective_lanes[lane],
                                    csa_coefficients[lane],
                                    csa_scratch[lane]);
          }
          for (std::size_t exposure = 0; exposure < exposures; ++exposure) {
            for (std::size_t lane = 0; lane < 4; ++lane) {
              coeff_lanes[lane] = csa_coefficients[lane][exposure];
            }
            const std::uint32_t pair_index =
                exposure_pair_index(workspace_plan, netting_set, exposure);
            if (pair_index != kInvalidExposurePair) {
              exposure_coefficients[pair_index] =
                  util::simd::Vec4d::loadu(coeff_lanes);
            }
          }
        }
      }

      for (std::size_t trade = 0; trade < schedules.swaps.size(); ++trade) {
        add_swap_profile_adjoints_batch4(schedules.swaps[trade],
                                         exposure_coefficients, workspace_plan,
                                         workspace);
      }
      for (std::size_t trade = 0; trade < schedules.swaptions.size(); ++trade) {
        add_european_profile_adjoints_batch4(
            schedules.swaptions[trade], exposure_coefficients,
            workspace_plan, swaption_intrinsics[trade], workspace);
      }
      for (std::size_t trade = 0; trade < schedules.bermudans.size(); ++trade) {
        add_bermudan_profile_adjoints_batch4(
            book.bermudan_policies[trade], schedules.bermudans[trade],
            exposure_coefficients, workspace_plan,
            bermudan_exercise_intrinsics[trade],
            bermudan_exercise_coefficients[trade], workspace);
      }
    }

    {
      execution::CurrentKernelTimingScope timing(execution::KernelTimingBucket::Reverse);
      event_time_reverse_zero_rate_adjoints_batch4(book.sparse_path, workspace);
    }
    {
      execution::CurrentKernelTimingScope timing(execution::KernelTimingBucket::Accumulate);
      partial.accumulator.add_batch4_strided(path_objective_lanes,
                                            workspace.gradient.data(),
                                            spec.active_inputs, 4);
    }
  }

  const std::size_t tail = path_count - batch_paths;
  if (tail != 0) {
    run_event_time_xva_worker_range(book, spec, xva_config, default_weights,
                                    schedules, workspace_plan,
                                    first_path + batch_paths, tail, partial);
  }
}

#endif

#if defined(RATES_AAD_ENABLE_AVX2)
void run_xva_batch4_worker_range(const CompiledXvaExposureBook& book,
                                 const CompiledXvaExposureRunConfig& spec,
                                 const rates::XvaConfig& xva_config,
                                 const rates::XvaDefaultWeights& default_weights,
                                 std::size_t first_path,
                                 std::size_t path_count,
                                 XvaWorkerPartial& partial) {
  const std::size_t batches = path_count / 4;
  const std::size_t batch_paths = batches * 4;
  if (batches == 0) {
    run_xva_profile_worker_range(book, spec, xva_config, default_weights,
                                 first_path, path_count, partial);
    return;
  }
  if (!compiled_xva_exposure_book_has_shared_path_dynamics(book)) {
    run_xva_profile_worker_range(book, spec, xva_config, default_weights,
                                 first_path, path_count, partial);
    return;
  }

  execution::KernelTimingContext timing_context(&partial.timing);
  rng::SobolNormalGenerator rng;
  rng.reserve_dimension(book.max_steps);
  rng.begin_path_range(spec.seed, first_path, batch_paths, book.max_steps);
  XvaBatchWorkerWorkspace workspace(book);
  const XvaCompiledExposureSchedules schedules =
      make_xva_exposure_schedules(book, xva_config.exposure_times);
  XvaExposureWorkspacePlan workspace_plan;
  workspace_plan.policy = ExposureWorkspacePolicy::Dense;
  workspace_plan.exposures = xva_config.exposure_times.size();
  workspace_plan.netting_sets = schedule_netting_set_count(schedules);
  workspace_plan.active_netting_sets = {0};
  workspace_plan.active_exposure_dates_by_netting_set.assign(
      workspace_plan.netting_sets, {});
  workspace_plan.active_netting_exposure_pairs.reserve(
      workspace_plan.exposures);
  workspace_plan.first_active_pair_by_netting_set.assign(
      workspace_plan.netting_sets, 0);
  workspace_plan.active_pair_count_by_netting_set.assign(
      workspace_plan.netting_sets,
      static_cast<std::uint32_t>(workspace_plan.exposures));
  workspace_plan.dense_pair_to_active_pair.assign(
      workspace_plan.netting_sets * workspace_plan.exposures,
      kInvalidExposurePair);
  for (std::size_t netting_set = 0; netting_set < workspace_plan.netting_sets;
       ++netting_set) {
    auto& active_dates =
        workspace_plan.active_exposure_dates_by_netting_set[netting_set];
    active_dates.reserve(workspace_plan.exposures);
    for (std::size_t exposure = 0; exposure < workspace_plan.exposures;
         ++exposure) {
      if (netting_set == 0) {
        workspace_plan.active_netting_exposure_pairs.push_back(
            XvaNettingExposurePair{0, static_cast<std::uint32_t>(exposure)});
      }
      active_dates.push_back(static_cast<std::uint32_t>(exposure));
      workspace_plan.dense_pair_to_active_pair
          [netting_set * workspace_plan.exposures + exposure] =
              static_cast<std::uint32_t>(exposure);
    }
  }
  const double lgd_c = 1.0 - xva_config.counterparty.recovery;
  const double lgd_o = 1.0 - xva_config.own.recovery;
  partial.timing.paths += batch_paths;

  for (std::size_t batch = 0; batch < batches; ++batch) {
    {
      execution::CurrentKernelTimingScope timing(execution::KernelTimingBucket::DiscountFactor);
      for (std::size_t trade = 0; trade < book.swaps.size(); ++trade) {
        std::fill(workspace.swap_workspaces[trade].event_df_adjoints.begin(),
                  workspace.swap_workspaces[trade].event_df_adjoints.end(),
                  util::simd::Vec4d(0.0));
      }
      for (std::size_t trade = 0; trade < book.swaptions.size(); ++trade) {
        std::fill(workspace.swaption_workspaces[trade].event_df_adjoints.begin(),
                  workspace.swaption_workspaces[trade].event_df_adjoints.end(),
                  util::simd::Vec4d(0.0));
      }
      for (std::size_t trade = 0; trade < book.bermudans.size(); ++trade) {
        std::fill(workspace.bermudan_workspaces[trade].event_df_adjoints.begin(),
                  workspace.bermudan_workspaces[trade].event_df_adjoints.end(),
                  util::simd::Vec4d(0.0));
      }
      if (spec.exp_mode == rates::CompiledExpMode::Exact) {
        xva_forward_book_event_dfs_batch4_stream<rates::CompiledExpMode::Exact>(
            book, rng, workspace);
      } else {
        xva_forward_book_event_dfs_batch4_stream<rates::CompiledExpMode::Fast>(
            book, rng, workspace);
      }
    }

    {
      execution::CurrentKernelTimingScope timing(execution::KernelTimingBucket::Exposure);
      std::fill(workspace.net_values.begin(), workspace.net_values.end(),
                util::simd::Vec4d(0.0));
      std::fill(workspace.exposure_coefficients.begin(),
                workspace.exposure_coefficients.end(),
                util::simd::Vec4d(0.0));

      for (std::size_t trade = 0; trade < book.swaps.size(); ++trade) {
        add_swap_profile_to_net_batch4(schedules.swaps[trade],
                                       workspace.swap_workspaces[trade],
                                       workspace_plan,
                                       workspace.net_values);
      }
      for (std::size_t trade = 0; trade < book.swaptions.size(); ++trade) {
        const util::simd::Vec4d intrinsic =
            european_exercise_intrinsic_batch4(
                schedules.swaptions[trade],
                workspace.swaption_workspaces[trade]);
        workspace.swaption_intrinsics[trade] = intrinsic;
        add_european_profile_to_net_batch4(
            schedules.swaptions[trade], intrinsic, workspace_plan,
            workspace.net_values);
      }
      for (std::size_t trade = 0; trade < book.bermudans.size(); ++trade) {
        fill_bermudan_intrinsics_batch4(
            schedules.bermudans[trade], workspace.bermudan_workspaces[trade],
            workspace.bermudan_exercise_intrinsics[trade]);
        add_bermudan_profile_to_net_batch4(
            book.bermudan_policies[trade], schedules.bermudans[trade],
            workspace.bermudan_exercise_intrinsics[trade],
            workspace_plan,
            workspace.net_values);
      }

      util::simd::Vec4d path_objective(0.0);
      alignas(32) double net_lanes[4];
      for (std::size_t exposure = 0; exposure < workspace.net_values.size();
           ++exposure) {
        const util::simd::Vec4d net_value = workspace.net_values[exposure];
        net_value.storeu(net_lanes);
        for (std::size_t lane = 0; lane < 4; ++lane) {
          partial.epe_sum[exposure] += std::max(net_lanes[lane], 0.0);
          partial.ene_sum[exposure] += std::max(-net_lanes[lane], 0.0);
        }
        const util::simd::Vec4d cva_coeff(
            lgd_c * default_weights.cva_default_weights[exposure]);
        const util::simd::Vec4d dva_coeff(
            lgd_o * default_weights.dva_default_weights[exposure]);
        const util::simd::Vec4d coeff =
            util::simd::blend(util::simd::Vec4d(0.0), cva_coeff,
                              util::simd::cmp_gt(net_value,
                                                 util::simd::Vec4d(0.0))) +
            util::simd::blend(util::simd::Vec4d(0.0), dva_coeff,
                              util::simd::cmp_lt(net_value,
                                                 util::simd::Vec4d(0.0)));
        workspace.exposure_coefficients[exposure] = coeff;
        path_objective = path_objective + coeff * net_value;
      }
      path_objective.storeu(workspace.path_objective.data());

      for (std::size_t trade = 0; trade < book.swaps.size(); ++trade) {
        add_swap_profile_adjoints_batch4(
            schedules.swaps[trade], workspace.exposure_coefficients,
            workspace_plan,
            workspace.swap_workspaces[trade]);
      }
      for (std::size_t trade = 0; trade < book.swaptions.size(); ++trade) {
        add_european_profile_adjoints_batch4(
            schedules.swaptions[trade], workspace.exposure_coefficients,
            workspace_plan,
            workspace.swaption_intrinsics[trade],
            workspace.swaption_workspaces[trade]);
      }
      for (std::size_t trade = 0; trade < book.bermudans.size(); ++trade) {
        add_bermudan_profile_adjoints_batch4(
            book.bermudan_policies[trade], schedules.bermudans[trade],
            workspace.exposure_coefficients,
            workspace_plan,
            workspace.bermudan_exercise_intrinsics[trade],
            workspace.bermudan_exercise_coefficients[trade],
            workspace.bermudan_workspaces[trade]);
      }
    }

    if (spec.materialize_path_gradient) {
      std::fill(workspace.net_gradient.begin(), workspace.net_gradient.end(),
                0.0);
    }
    {
      execution::CurrentKernelTimingScope timing(execution::KernelTimingBucket::Accumulate);
      partial.accumulator.add_values4(workspace.path_objective.data());
    }
    {
      execution::CurrentKernelTimingScope timing(execution::KernelTimingBucket::Reverse);
      for (std::size_t trade = 0; trade < book.swaps.size(); ++trade) {
        xva_reverse_event_adjoints_batch4(book.swaps[trade],
                                          workspace.swap_workspaces[trade]);
        if (spec.materialize_path_gradient) {
          for (std::size_t i = 0; i < spec.active_inputs; ++i) {
            for (std::size_t lane = 0; lane < 4; ++lane) {
              workspace.net_gradient[i * 4 + lane] +=
              workspace.swap_workspaces[trade].gradient[i * 4 + lane];
            }
          }
        } else {
          partial.accumulator.add_gradient_batch4_strided(
              workspace.swap_workspaces[trade].gradient.data(),
              spec.active_inputs, 4);
        }
      }
      for (std::size_t trade = 0; trade < book.swaptions.size(); ++trade) {
        xva_reverse_event_adjoints_batch4(
            book.swaptions[trade], workspace.swaption_workspaces[trade]);
        if (spec.materialize_path_gradient) {
          for (std::size_t i = 0; i < spec.active_inputs; ++i) {
            for (std::size_t lane = 0; lane < 4; ++lane) {
              workspace.net_gradient[i * 4 + lane] +=
              workspace.swaption_workspaces[trade].gradient[i * 4 + lane];
            }
          }
        } else {
          partial.accumulator.add_gradient_batch4_strided(
              workspace.swaption_workspaces[trade].gradient.data(),
              spec.active_inputs, 4);
        }
      }
      for (std::size_t trade = 0; trade < book.bermudans.size(); ++trade) {
        xva_reverse_event_adjoints_batch4(
            book.bermudans[trade], workspace.bermudan_workspaces[trade]);
        if (spec.materialize_path_gradient) {
          for (std::size_t i = 0; i < spec.active_inputs; ++i) {
            for (std::size_t lane = 0; lane < 4; ++lane) {
              workspace.net_gradient[i * 4 + lane] +=
              workspace.bermudan_workspaces[trade].gradient[i * 4 + lane];
            }
          }
        } else {
          partial.accumulator.add_gradient_batch4_strided(
              workspace.bermudan_workspaces[trade].gradient.data(),
              spec.active_inputs, 4);
        }
      }
    }
    if (spec.materialize_path_gradient) {
      execution::CurrentKernelTimingScope timing(execution::KernelTimingBucket::Accumulate);
      partial.accumulator.add_gradient_batch4_strided(
          workspace.net_gradient.data(), spec.active_inputs, 4);
    }
  }

  const std::size_t tail = path_count - batch_paths;
  if (tail != 0) {
    run_xva_profile_worker_range(book, spec, xva_config, default_weights,
                                 first_path + batch_paths, tail, partial);
  }
}
#endif

CompiledXvaExposureRunResult run_event_time_xva_avx2_batch4_parallel(
    const CompiledXvaExposureBook& book,
    const CompiledXvaExposureRunConfig& spec,
    const rates::XvaConfig& xva_config,
    std::size_t requested_threads) {
#if defined(RATES_AAD_ENABLE_AVX2)
  const XvaCompiledExposureSchedules schedules =
    make_sparse_xva_exposure_schedules(book, xva_config.exposure_times);
  const XvaExposureWorkspacePlan workspace_plan =
      make_xva_exposure_workspace_plan(
          schedules, xva_config.exposure_times.size(),
          spec.exposure_workspace_policy,
          !xva_config.csa_by_netting_set.empty());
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
      run_event_time_xva_batch4_worker_range(
          book, spec, xva_config, default_weights, schedules, workspace_plan,
          range.begin, range.count, partials[worker]);
    });
  }
  for (std::thread& worker : workers) {
    worker.join();
  }
  return reduce_xva_partials(xva_config, spec, partials);
#else
  return run_event_time_xva_scalar_parallel(book, spec, xva_config,
                                            requested_threads);
#endif
}

CompiledXvaExposureRunResult run_event_time_xva_avx2_batch4_multi_netting_parallel(
    const CompiledXvaExposureBook& book,
    const CompiledXvaExposureRunConfig& spec,
    const rates::XvaConfig& xva_config,
    std::size_t requested_threads) {
#if defined(RATES_AAD_ENABLE_AVX2)
  const XvaCompiledExposureSchedules schedules =
    make_sparse_xva_exposure_schedules_multi_netting(
        book, xva_config.exposure_times);
  const XvaExposureWorkspacePlan workspace_plan =
      make_xva_exposure_workspace_plan(
          schedules, xva_config.exposure_times.size(),
          spec.exposure_workspace_policy,
          !xva_config.csa_by_netting_set.empty());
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
      run_event_time_xva_batch4_worker_range(
          book, spec, xva_config, default_weights, schedules, workspace_plan,
          range.begin, range.count, partials[worker]);
    });
  }
  for (std::thread& worker : workers) {
    worker.join();
  }
  return reduce_xva_partials(xva_config, spec, partials);
#else
  return run_event_time_xva_scalar_parallel(book, spec, xva_config,
                                            requested_threads);
#endif
}

}  // namespace rates

