#include "benchmarks/support/xva_exposure_bermudan.hpp"
#include "benchmarks/support/xva_mixed_mc_methods.hpp"

namespace xva_bench {

std::size_t bermudan_selected_future_exercise(
    const rates::CompiledRatesWorkload& workload,
    const rates::FrozenExercisePolicy& policy,
    std::uint32_t exposure_event,
    const XvaTradeWorkspace& workspace) {
  const std::uint32_t exposure_step = workload.grid.step_index[exposure_event];
  for (std::size_t exercise_index = 0;
       exercise_index < workload.exercises.size(); ++exercise_index) {
    const rates::ExerciseEvent& exercise = workload.exercises[exercise_index];
    if (exercise.event_step <= exposure_step) {
      continue;
    }
    double intrinsic = 0.0;
    const std::size_t begin = exercise.first_underlying_cashflow;
    const std::size_t end = begin + exercise.underlying_cashflow_count;
    for (std::size_t cashflow = begin; cashflow < end; ++cashflow) {
      const rates::CashflowEvent& event = workload.cashflows[cashflow];
      intrinsic += event.amount * workspace.event_dfs[event.event_index];
    }
    const double continuation =
        rates::continuation_value(policy, exercise_index, intrinsic);
    if (intrinsic > 0.0 && intrinsic > continuation) {
      return exercise_index;
    }
  }
  return static_cast<std::size_t>(-1);
}

double bermudan_future_mtm(const rates::CompiledRatesWorkload& workload,
                           const rates::FrozenExercisePolicy& policy,
                           std::uint32_t exposure_event,
                           const XvaTradeWorkspace& workspace) {
  const std::size_t selected =
      bermudan_selected_future_exercise(workload, policy, exposure_event,
                                        workspace);
  if (selected == static_cast<std::size_t>(-1)) {
    return 0.0;
  }
  const rates::ExerciseEvent& exercise = workload.exercises[selected];
  double intrinsic = 0.0;
  const std::size_t begin = exercise.first_underlying_cashflow;
  const std::size_t end = begin + exercise.underlying_cashflow_count;
  for (std::size_t cashflow = begin; cashflow < end; ++cashflow) {
    const rates::CashflowEvent& event = workload.cashflows[cashflow];
    intrinsic += event.amount * workspace.event_dfs[event.event_index];
  }
  return intrinsic;
}

void add_bermudan_future_adjoints(const rates::CompiledRatesWorkload& workload,
                                  const rates::FrozenExercisePolicy& policy,
                                  std::uint32_t exposure_event,
                                  double coeff,
                                  const XvaTradeWorkspace& read_workspace,
                                  XvaTradeWorkspace& workspace) {
  const std::size_t selected =
      bermudan_selected_future_exercise(workload, policy, exposure_event,
                                        read_workspace);
  if (selected == static_cast<std::size_t>(-1)) {
    return;
  }
  const rates::ExerciseEvent& exercise = workload.exercises[selected];
  const std::size_t begin = exercise.first_underlying_cashflow;
  const std::size_t end = begin + exercise.underlying_cashflow_count;
  for (std::size_t cashflow = begin; cashflow < end; ++cashflow) {
    const rates::CashflowEvent& event = workload.cashflows[cashflow];
    workspace.event_df_adjoints[event.event_index] += coeff * event.amount;
  }
}

void fill_bermudan_intrinsics(const XvaTradeExposureSchedule& schedule,
                              const XvaTradeWorkspace& workspace,
                              std::vector<double>& intrinsics) {
  intrinsics.assign(schedule.exercise_event_steps.size(), 0.0);
  const std::uint32_t* const cashflow_event_indices =
      schedule.cashflow_event_indices.data();
  const double* const cashflow_amounts = schedule.cashflow_amounts.data();
  for (std::size_t exercise_index = 0;
       exercise_index < schedule.exercise_event_steps.size(); ++exercise_index) {
    double intrinsic = 0.0;
    if (!schedule.exercise_first_run.empty()) {
      const std::size_t begin = schedule.exercise_first_run[exercise_index];
      const std::size_t end = begin + schedule.exercise_run_count[exercise_index];
      for (std::size_t run = begin; run < end; ++run) {
        intrinsic += schedule.cashflow_run_amounts[run] *
                     workspace.event_dfs[schedule.cashflow_run_event_indices[run]];
      }
    } else {
      const std::size_t begin = schedule.exercise_first_cashflow[exercise_index];
      const std::size_t end =
          begin + schedule.exercise_cashflow_count[exercise_index];
      for (std::size_t cashflow = begin; cashflow < end; ++cashflow) {
        intrinsic += cashflow_amounts[cashflow] *
                     workspace.event_dfs[cashflow_event_indices[cashflow]];
      }
    }
    intrinsics[exercise_index] = intrinsic;
  }
}

std::size_t selected_bermudan_exercise_from_intrinsics(
    const XvaTradeExposureSchedule& schedule,
    const rates::FrozenExercisePolicy& policy,
    std::uint32_t first_future_exercise,
    const std::vector<double>& intrinsics) {
  for (std::size_t exercise_index = first_future_exercise;
       exercise_index < schedule.exercise_event_steps.size(); ++exercise_index) {
    const double intrinsic = intrinsics[exercise_index];
    const double continuation =
        rates::continuation_value(policy, exercise_index, intrinsic);
    if (intrinsic > 0.0 && intrinsic > continuation) {
      return exercise_index;
    }
  }
  return static_cast<std::size_t>(-1);
}

void add_bermudan_profile_to_net(
    const rates::FrozenExercisePolicy& policy,
    const XvaTradeExposureSchedule& schedule,
    const std::vector<double>& intrinsics,
    std::vector<double>& net_values) {
  const std::size_t exposures = schedule.event_indices.size();
  const std::size_t net_offset =
      net_values.size() == exposures ? 0 : schedule.netting_set_id * exposures;
  for (std::size_t exposure = 0; exposure < schedule.event_steps.size();
       ++exposure) {
    const std::uint32_t first_future_exercise =
        schedule.first_future_exercise_by_exposure[exposure];
    if (first_future_exercise >= schedule.exercise_event_steps.size()) {
      continue;
    }
    const std::size_t selected = selected_bermudan_exercise_from_intrinsics(
        schedule, policy, first_future_exercise, intrinsics);
    if (selected != static_cast<std::size_t>(-1)) {
      net_values[net_offset + exposure] += intrinsics[selected];
    }
  }
}

void add_bermudan_profile_adjoints(
    const rates::FrozenExercisePolicy& policy,
    const XvaTradeExposureSchedule& schedule,
    const std::vector<double>& exposure_coefficients,
    const std::vector<double>& intrinsics,
    std::vector<double>& exercise_coefficients,
    XvaTradeWorkspace& workspace) {
  const std::size_t exposures = schedule.event_indices.size();
  const std::size_t net_offset = exposure_coefficients.size() == exposures
                                     ? 0
                                     : schedule.netting_set_id * exposures;
  std::fill(exercise_coefficients.begin(), exercise_coefficients.end(), 0.0);
  for (std::size_t exposure = 0; exposure < schedule.event_steps.size();
       ++exposure) {
    const double coeff = exposure_coefficients[net_offset + exposure];
    if (coeff == 0.0) {
      continue;
    }
    const std::uint32_t first_future_exercise =
        schedule.first_future_exercise_by_exposure[exposure];
    if (first_future_exercise >= schedule.exercise_event_steps.size()) {
      continue;
    }
    const std::size_t selected = selected_bermudan_exercise_from_intrinsics(
        schedule, policy, first_future_exercise, intrinsics);
    if (selected != static_cast<std::size_t>(-1)) {
      exercise_coefficients[selected] += coeff;
    }
  }

  for (std::size_t exercise_index = 0;
       exercise_index < schedule.exercise_event_steps.size(); ++exercise_index) {
    const double coeff = exercise_coefficients[exercise_index];
    if (coeff == 0.0) {
      continue;
    }
    if (!schedule.exercise_first_run.empty()) {
      const std::size_t begin = schedule.exercise_first_run[exercise_index];
      const std::size_t end = begin + schedule.exercise_run_count[exercise_index];
      for (std::size_t run = begin; run < end; ++run) {
        workspace.event_df_adjoints[schedule.cashflow_run_event_indices[run]] +=
            coeff * schedule.cashflow_run_amounts[run];
      }
    } else {
      const std::size_t begin = schedule.exercise_first_cashflow[exercise_index];
      const std::size_t end =
          begin + schedule.exercise_cashflow_count[exercise_index];
      const std::uint32_t* const cashflow_event_indices =
          schedule.cashflow_event_indices.data();
      const double* const cashflow_amounts = schedule.cashflow_amounts.data();
      for (std::size_t cashflow = begin; cashflow < end; ++cashflow) {
        workspace.event_df_adjoints[cashflow_event_indices[cashflow]] +=
            coeff * cashflow_amounts[cashflow];
      }
    }
  }
}

void active_fill_bermudan_intrinsics(
    const XvaTradeExposureSchedule& schedule,
    const std::vector<aad::FastActive>& dfs,
    std::vector<aad::FastActive>& intrinsics,
    const aad::TapeMath& math) {
  for (std::size_t exercise = 0; exercise < schedule.exercise_event_steps.size();
       ++exercise) {
    aad::FastActive intrinsic = math.constant(0.0);
    const std::size_t begin = schedule.exercise_first_run[exercise];
    const std::size_t end = begin + schedule.exercise_run_count[exercise];
    for (std::size_t run = begin; run < end; ++run) {
      intrinsic = math.add_scaled(
          intrinsic, schedule.cashflow_run_amounts[run],
          dfs[schedule.cashflow_run_event_indices[run]]);
    }
    intrinsics[exercise] = intrinsic;
  }
}

void active_add_bermudan_profile_to_net(
    const rates::FrozenExercisePolicy& policy,
    const XvaTradeExposureSchedule& schedule,
    const std::vector<aad::FastActive>& intrinsics,
    std::vector<aad::FastActive>& net_values,
    const aad::TapeMath& math) {
  for (std::size_t exposure = 0; exposure < schedule.event_steps.size();
       ++exposure) {
    const std::uint32_t first_future =
        schedule.first_future_exercise_by_exposure[exposure];
    if (first_future >= schedule.exercise_event_steps.size()) {
      continue;
    }
    for (std::size_t exercise = first_future;
         exercise < schedule.exercise_event_steps.size(); ++exercise) {
      const aad::FastActive& intrinsic = intrinsics[exercise];
      const double continuation =
          rates::continuation_value(policy, exercise, intrinsic.value);
      if (intrinsic.value > 0.0 && intrinsic.value > continuation) {
        net_values[exposure] = math.add(net_values[exposure], intrinsic);
        break;
      }
    }
  }
}

aad::FastActive naive_bermudan_future_mtm_active(
    const rates::CompiledRatesWorkload& workload,
    const rates::FrozenExercisePolicy& policy,
    std::uint32_t exposure_event,
    NaiveTradeWorkspace& workspace,
    const aad::TapeMath& math) {
  const std::uint32_t exposure_step = workload.grid.step_index[exposure_event];
  for (std::size_t exercise_index = 0;
       exercise_index < workload.exercises.size(); ++exercise_index) {
    const rates::ExerciseEvent& exercise = workload.exercises[exercise_index];
    if (exercise.event_step <= exposure_step) {
      continue;
    }
    aad::FastActive intrinsic = math.constant(0.0);
    const std::size_t begin = exercise.first_underlying_cashflow;
    const std::size_t end = begin + exercise.underlying_cashflow_count;
    for (std::size_t cashflow = begin; cashflow < end; ++cashflow) {
      const rates::CashflowEvent& event = workload.cashflows[cashflow];
      intrinsic = math.add_scaled(
          intrinsic, event.amount, workspace.event_dfs[event.event_index]);
    }
    const double continuation =
        rates::continuation_value(policy, exercise_index, intrinsic.value);
    if (intrinsic.value > 0.0 && intrinsic.value > continuation) {
      return intrinsic;
    }
  }
  return math.constant(0.0);
}

}  // namespace xva_bench
