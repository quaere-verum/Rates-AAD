#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include "execution/aggregator.hpp"
#include "execution/kernel_timing.hpp"
#include "rates/engines/dynamic_aad/path_runner.hpp"
#include "rng/sobol_normal.hpp"
#include "rates/engines/compiled/compiled_workload.hpp"
#include "rates/instruments/bermudan.hpp"

namespace rates {

struct BermudanDiagnostics {
  std::size_t paths = 0;
  std::size_t exercised_paths = 0;
  std::size_t near_boundary_paths = 0;
  std::vector<std::size_t> exercise_counts;
  std::vector<std::size_t> near_boundary_counts;
  std::vector<double> intrinsic_sums;
  std::vector<double> continuation_sums;

  double exercise_rate() const noexcept {
    return paths == 0 ? 0.0 : static_cast<double>(exercised_paths) /
                             static_cast<double>(paths);
  }

  double near_boundary_rate() const noexcept {
    return paths == 0 ? 0.0 : static_cast<double>(near_boundary_paths) /
                             static_cast<double>(paths);
  }

  void ensure_exercise_count(std::size_t exercise_count) {
    if (exercise_counts.size() == exercise_count) {
      return;
    }
    exercise_counts.assign(exercise_count, 0);
    near_boundary_counts.assign(exercise_count, 0);
    intrinsic_sums.assign(exercise_count, 0.0);
    continuation_sums.assign(exercise_count, 0.0);
  }
};

class BermudanPathWorkspace {
 public:
  explicit BermudanPathWorkspace(const CompiledRatesWorkload& workload)
      : event_dfs(workload.grid.times.size(), 0.0),
        gradient(workload.active_inputs, 0.0) {}

  std::vector<double> event_dfs;
  std::vector<double> gradient;
  std::size_t selected_exercise = invalid_exercise();
  double selected_intrinsic = 0.0;
  double selected_continuation = 0.0;
  double min_abs_boundary = std::numeric_limits<double>::infinity();
  bool exercised = false;
  bool near_boundary = false;
  std::vector<double> intrinsic_by_exercise;
  std::vector<double> continuation_by_exercise;
  std::vector<std::uint8_t> near_boundary_by_exercise;

  static constexpr std::size_t invalid_exercise() noexcept {
    return static_cast<std::size_t>(-1);
  }
};

namespace detail {

inline std::uint32_t bermudan_event_index_for_time(
    const std::vector<double>& times,
    double t) {
  const auto it = std::lower_bound(times.begin(), times.end(), t - 1.0e-12);
  if (it == times.end() || std::fabs(*it - t) > 1.0e-10) {
    throw std::invalid_argument("Bermudan event time missing from event grid");
  }
  return checked_u32(static_cast<std::size_t>(it - times.begin()),
                     "Bermudan event index exceeds uint32 range");
}

}  // namespace detail

inline CompiledRatesWorkload compile_bermudan_swaption_workload(
    CurveDefinition curve,
    BermudanSwaption swaption,
    ShortRateModel model,
    std::size_t active_inputs,
    const std::vector<double>& exposure_times = {}) {
  validate_curve_definition(curve);
  validate_bermudan_swaption(swaption);

  const FixedFloatSwap& swap = swaption.underlying;
  const SwapSchedule full_schedule = make_swap_schedule(swap);
  std::vector<double> event_times = swaption.exercise_times;
  event_times.insert(event_times.end(), full_schedule.payment_times.begin(),
                     full_schedule.payment_times.end());
  std::sort(event_times.begin(), event_times.end());
  event_times.erase(std::unique(event_times.begin(), event_times.end(),
                                [](double lhs, double rhs) {
                                  return std::fabs(lhs - rhs) <= 1.0e-12;
                                }),
                    event_times.end());
  detail::append_unique_event_times(event_times, exposure_times);

  CompiledRatesWorkload workload;
  workload.curve = std::move(curve);
  workload.model = model;
  workload.active_inputs =
      std::min(active_inputs, workload.curve.zero_rates.size());

  const std::size_t steps = workload.model.step_count(swap.maturity);
  const double dt = swap.maturity / static_cast<double>(steps);
  workload.grid = make_event_grid(std::move(event_times), dt, steps);
  workload.curve_steps =
      make_curve_step_data(workload.curve, workload.active_inputs, dt, steps);

  const double sign = swap.receive_float ? 1.0 : -1.0;
  for (std::size_t exercise_index = 0;
       exercise_index < swaption.exercise_times.size(); ++exercise_index) {
    const double exercise_time = swaption.exercise_times[exercise_index];
    const std::uint32_t first_cashflow =
        static_cast<std::uint32_t>(workload.cashflows.size());
    const std::uint32_t exercise_event_index =
        detail::bermudan_event_index_for_time(workload.grid.times, exercise_time);

    workload.cashflows.push_back(CashflowEvent{
        0, 0, workload.grid.step_index[exercise_event_index],
        sign * swap.notional, exercise_event_index});

    double previous = exercise_time;
    for (std::size_t payment = 0; payment < full_schedule.payment_times.size();
         ++payment) {
      const double payment_time = full_schedule.payment_times[payment];
      if (payment_time <= exercise_time + 1.0e-12) {
        continue;
      }
      const double accrual = payment_time - previous;
      previous = payment_time;
      const double coupon = swap.notional * swap.fixed_rate * accrual;
      double amount = -sign * coupon;
      if (std::fabs(payment_time - swap.maturity) <= 1.0e-10) {
        amount -= sign * swap.notional;
      }
      const std::uint32_t payment_event_index =
          detail::bermudan_event_index_for_time(workload.grid.times, payment_time);
      workload.cashflows.push_back(CashflowEvent{
          0, 0, workload.grid.step_index[payment_event_index],
          amount, payment_event_index});
    }

    const std::uint32_t cashflow_count =
        static_cast<std::uint32_t>(workload.cashflows.size() - first_cashflow);
    workload.exercises.push_back(ExerciseEvent{
        0, 0, workload.grid.step_index[exercise_event_index], first_cashflow,
        cashflow_count,
        static_cast<std::uint32_t>(
            exercise_index * swaption.policy.coefficients_per_exercise),
        static_cast<std::uint32_t>(swaption.policy.coefficients_per_exercise)});
  }

  const std::uint32_t maturity_event_index =
      detail::compiled_event_index_for_time(workload.grid.times, swap.maturity);
  workload.products.push_back(ProductDefinition{
      0, 0, ProductType::EuropeanSwaption, 0,
      static_cast<std::uint32_t>(workload.cashflows.size()),
      workload.grid.step_index[maturity_event_index], 0.0});
  workload.netting_sets.push_back(NettingSetDefinition{0, 0, 1});
  workload.shape = execution::WorkloadShape{
      steps, workload.grid.times.size(), workload.active_inputs,
      workload.curve.zero_rates.size() - workload.active_inputs, 0};
  return workload;
}

inline bool supports_compiled_bermudan_swaption(
    const CompiledRatesWorkload& workload) noexcept {
  return workload.grid.steps != 0 && !workload.exercises.empty() &&
         !workload.cashflows.empty();
}

inline void bermudan_forward_event_dfs(
    const CompiledRatesWorkload& workload,
    const double* normals,
    BermudanPathWorkspace& workspace) {
  const std::size_t steps = workload.grid.steps;
  const double dt = workload.grid.dt;
  const double phi = std::exp(-workload.model.mean_reversion * dt);
  const double shock_scale = workload.model.sigma * std::sqrt(dt);
  double factor = 0.0;
  double log_df = 0.0;
  const double* const step_zero_rates = workload.curve_steps.zero_rate.data();
  const std::uint32_t* const event_run_start =
      workload.grid.first_event_at_step.data();
  const std::uint32_t* const event_run_count =
      workload.grid.event_count_at_step.data();
  double* const event_dfs = workspace.event_dfs.data();

  for (std::size_t step = 0; step < steps; ++step) {
    factor = phi * factor + shock_scale * normals[step];
    log_df -= dt * (step_zero_rates[step] + factor);
    const std::size_t begin = event_run_start[step];
    const std::size_t end = begin + event_run_count[step];
    for (std::size_t event = begin; event < end; ++event) {
      event_dfs[event] = std::exp(log_df);
    }
  }
}

inline double bermudan_intrinsic_value(
    const CompiledRatesWorkload& workload,
    const ExerciseEvent& exercise,
    const BermudanPathWorkspace& workspace) {
  const std::size_t begin = exercise.first_underlying_cashflow;
  const std::size_t end = begin + exercise.underlying_cashflow_count;
  double intrinsic = 0.0;
  for (std::size_t cashflow = begin; cashflow < end; ++cashflow) {
    intrinsic += workload.cashflows[cashflow].amount *
                 workspace.event_dfs[workload.cashflows[cashflow].event_index];
  }
  return intrinsic;
}

inline double compiled_bermudan_swaption_path_value(
    const CompiledRatesWorkload& workload,
    const FrozenExercisePolicy& policy,
    const double* normals,
    BermudanPathWorkspace& workspace) {
  if (!supports_compiled_bermudan_swaption(workload)) {
    throw std::invalid_argument("compiled Bermudan workload has invalid shape");
  }

  execution::CurrentKernelTimingScope timing(execution::KernelTimingBucket::Forward);
  bermudan_forward_event_dfs(workload, normals, workspace);
  workspace.selected_exercise = BermudanPathWorkspace::invalid_exercise();
  workspace.selected_intrinsic = 0.0;
  workspace.selected_continuation = 0.0;
  workspace.min_abs_boundary = std::numeric_limits<double>::infinity();
  workspace.exercised = false;
  workspace.near_boundary = false;
  workspace.intrinsic_by_exercise.assign(workload.exercises.size(), 0.0);
  workspace.continuation_by_exercise.assign(workload.exercises.size(), 0.0);
  workspace.near_boundary_by_exercise.assign(workload.exercises.size(), 0);

  for (std::size_t exercise_index = 0;
       exercise_index < workload.exercises.size(); ++exercise_index) {
    const double intrinsic = bermudan_intrinsic_value(
        workload, workload.exercises[exercise_index], workspace);
    const double continuation =
        continuation_value(policy, exercise_index, intrinsic);
    const double boundary = intrinsic - continuation;
    workspace.intrinsic_by_exercise[exercise_index] = intrinsic;
    workspace.continuation_by_exercise[exercise_index] = continuation;
    workspace.min_abs_boundary =
        std::min(workspace.min_abs_boundary, std::fabs(boundary));
    if (std::fabs(boundary) <= policy.boundary_tolerance) {
      workspace.near_boundary = true;
      workspace.near_boundary_by_exercise[exercise_index] = 1;
    }
    if (intrinsic > 0.0 && boundary > 0.0) {
      workspace.selected_exercise = exercise_index;
      workspace.selected_intrinsic = intrinsic;
      workspace.selected_continuation = continuation;
      workspace.exercised = true;
      return intrinsic;
    }
  }
  return 0.0;
}

inline void bermudan_reverse_selected_branch(
    const CompiledRatesWorkload& workload,
    const BermudanPathWorkspace& workspace,
    double* gradient) {
  std::fill(gradient, gradient + workload.active_inputs, 0.0);
  if (!workspace.exercised) {
    return;
  }

  double log_adjoint_carry = 0.0;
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
  const ExerciseEvent& selected =
      workload.exercises[workspace.selected_exercise];

  for (std::size_t step = workload.grid.steps; step > 0; --step) {
    const std::size_t step_index = step - 1;
    const std::size_t begin = event_run_start[step_index];
    const std::size_t end = begin + event_run_count[step_index];
    for (std::size_t event = end; event > begin; --event) {
      const std::size_t event_index = event - 1;
      const std::size_t cf_begin = selected.first_underlying_cashflow;
      const std::size_t cf_end = cf_begin + selected.underlying_cashflow_count;
      for (std::size_t cashflow = cf_begin; cashflow < cf_end; ++cashflow) {
        if (workload.cashflows[cashflow].event_index == event_index) {
          log_adjoint_carry += workload.cashflows[cashflow].amount *
                               workspace.event_dfs[event_index];
        }
      }
    }

    const double zero_adjoint = -workload.grid.dt * log_adjoint_carry;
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

inline double compiled_bermudan_swaption_path_value_and_gradient(
    const CompiledRatesWorkload& workload,
    const FrozenExercisePolicy& policy,
    const double* normals,
    BermudanPathWorkspace& workspace) {
  const double pv =
      compiled_bermudan_swaption_path_value(workload, policy, normals, workspace);
  {
    execution::CurrentKernelTimingScope timing(execution::KernelTimingBucket::Reverse);
    bermudan_reverse_selected_branch(
        workload, workspace, workspace.gradient.data());
  }
  return pv;
}

inline execution::MonteCarloResult compiled_bermudan_swaption_aad_range(
    const CompiledRatesWorkload& workload,
    const FrozenExercisePolicy& policy,
    const execution::MonteCarloRunConfig& config,
    std::size_t first_path,
    std::size_t path_count,
    BermudanDiagnostics* diagnostics = nullptr) {
  execution::MonteCarloAccumulator accumulator(workload.active_inputs);
  rng::SobolNormalGenerator rng;
  rng.reserve_dimension(workload.grid.steps);
  rng.begin_path_range(config.seed, first_path, path_count, workload.grid.steps);
  std::vector<double> normals(workload.grid.steps, 0.0);
  BermudanPathWorkspace workspace(workload);
  for (std::size_t local = 0; local < path_count; ++local) {
    rng.next_path_normals(normals.data());
    const double pv = compiled_bermudan_swaption_path_value_and_gradient(
        workload, policy, normals.data(), workspace);
    accumulator.add(pv, workspace.gradient);
    if (diagnostics != nullptr) {
      diagnostics->ensure_exercise_count(workload.exercises.size());
      ++diagnostics->paths;
      diagnostics->exercised_paths += workspace.exercised ? 1 : 0;
      diagnostics->near_boundary_paths += workspace.near_boundary ? 1 : 0;
      if (workspace.exercised &&
          workspace.selected_exercise < diagnostics->exercise_counts.size()) {
        ++diagnostics->exercise_counts[workspace.selected_exercise];
      }
      for (std::size_t exercise = 0;
           exercise < diagnostics->intrinsic_sums.size(); ++exercise) {
        diagnostics->intrinsic_sums[exercise] +=
            workspace.intrinsic_by_exercise[exercise];
        diagnostics->continuation_sums[exercise] +=
            workspace.continuation_by_exercise[exercise];
        diagnostics->near_boundary_counts[exercise] +=
            workspace.near_boundary_by_exercise[exercise] != 0 ? 1 : 0;
      }
    }
  }
  return accumulator.result();
}

}  // namespace rates
