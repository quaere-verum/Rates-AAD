#include "benchmarks/support/xva_exposure_workspaces.hpp"

#include <limits>

namespace xva_bench {


std::uint32_t event_index_for_time(const rates::CompiledRatesWorkload& workload,
                                   double t) {
  return rates::detail::compiled_event_index_for_time(workload.grid.times, t);
}

std::vector<std::uint32_t> exposure_event_indices(
    const rates::CompiledRatesWorkload& workload,
    const std::vector<double>& exposure_times) {
  std::vector<std::uint32_t> indices;
  indices.reserve(exposure_times.size());
  for (double t : exposure_times) {
    indices.push_back(event_index_for_time(workload, t));
  }
  return indices;
}

std::uint32_t workload_netting_set_id(
    const rates::CompiledRatesWorkload& workload);

XvaTradeExposureSchedule make_trade_exposure_schedule(
    const rates::CompiledRatesWorkload& workload,
    const std::vector<double>& exposure_times) {
  XvaTradeExposureSchedule schedule;
  schedule.netting_set_id = workload_netting_set_id(workload);
  schedule.event_indices.reserve(exposure_times.size());
  schedule.event_steps.reserve(exposure_times.size());
  if (!workload.products.empty()) {
    schedule.maturity_step = workload.products.front().maturity_step;
    schedule.value_offset = workload.products.front().value_offset;
  }
  for (double t : exposure_times) {
    const std::uint32_t event_index = event_index_for_time(workload, t);
    schedule.event_indices.push_back(event_index);
    schedule.event_steps.push_back(workload.grid.step_index[event_index]);
  }
  schedule.cashflow_event_indices.reserve(workload.cashflows.size());
  schedule.cashflow_event_steps.reserve(workload.cashflows.size());
  schedule.cashflow_amounts.reserve(workload.cashflows.size());
  for (const rates::CashflowEvent& cashflow : workload.cashflows) {
    schedule.cashflow_event_indices.push_back(cashflow.event_index);
    schedule.cashflow_event_steps.push_back(cashflow.event_step);
    schedule.cashflow_amounts.push_back(cashflow.amount);
  }
  schedule.exercise_event_steps.reserve(workload.exercises.size());
  schedule.exercise_first_cashflow.reserve(workload.exercises.size());
  schedule.exercise_cashflow_count.reserve(workload.exercises.size());
  for (const rates::ExerciseEvent& exercise : workload.exercises) {
    schedule.exercise_event_steps.push_back(exercise.event_step);
    schedule.exercise_first_cashflow.push_back(
        exercise.first_underlying_cashflow);
    schedule.exercise_cashflow_count.push_back(
        exercise.underlying_cashflow_count);
  }
  schedule.first_future_exercise_by_exposure.reserve(schedule.event_steps.size());
  std::size_t exercise_cursor = 0;
  for (std::uint32_t exposure_step : schedule.event_steps) {
    while (exercise_cursor < schedule.exercise_event_steps.size() &&
           schedule.exercise_event_steps[exercise_cursor] <= exposure_step) {
      ++exercise_cursor;
    }
    schedule.first_future_exercise_by_exposure.push_back(
        static_cast<std::uint32_t>(exercise_cursor));
  }
  if (!schedule.exercise_event_steps.empty()) {
    const auto first_expired = std::lower_bound(
        schedule.event_steps.begin(), schedule.event_steps.end(),
        schedule.exercise_event_steps.front());
    schedule.first_exercise_live_exposure_count =
        static_cast<std::uint32_t>(first_expired - schedule.event_steps.begin());
  }
  return schedule;
}

void append_sparse_cashflow_runs(const rates::CompiledRatesWorkload& workload,
                                 const rates::SparsePathData& path,
                                 std::size_t first_cashflow,
                                 std::size_t cashflow_count,
                                 XvaTradeExposureSchedule& schedule) {
  const std::size_t end = first_cashflow + cashflow_count;
  std::size_t cashflow = first_cashflow;
  while (cashflow < end) {
    const rates::CashflowEvent& first = workload.cashflows[cashflow];
    const std::uint32_t path_index = rates::sparse_path_time_index(
        path.grid, workload.grid.times[first.event_index]);
    double amount = first.amount;
    std::size_t next = cashflow + 1;
    while (next < end &&
           std::fabs(workload.grid.times[workload.cashflows[next].event_index] -
                     workload.grid.times[first.event_index]) <= 1.0e-12) {
      amount += workload.cashflows[next].amount;
      ++next;
    }
    schedule.cashflow_run_event_indices.push_back(path_index);
    schedule.cashflow_run_event_steps.push_back(path_index);
    schedule.cashflow_run_amounts.push_back(amount);
    cashflow = next;
  }
}

XvaTradeExposureSchedule make_sparse_trade_exposure_schedule(
    const rates::CompiledRatesWorkload& workload,
    const rates::SparsePathData& path,
    const std::vector<double>& exposure_times) {
  XvaTradeExposureSchedule schedule;
  schedule.netting_set_id = workload_netting_set_id(workload);
  schedule.event_indices.reserve(exposure_times.size());
  schedule.event_steps.reserve(exposure_times.size());
  if (!workload.products.empty()) {
    schedule.value_offset = workload.products.front().value_offset;
  }
  for (double t : exposure_times) {
    const std::uint32_t path_index =
        rates::sparse_path_time_index(path.grid, t);
    schedule.event_indices.push_back(path_index);
    schedule.event_steps.push_back(path_index);
  }

  schedule.cashflow_event_indices.reserve(workload.cashflows.size());
  schedule.cashflow_event_steps.reserve(workload.cashflows.size());
  schedule.cashflow_amounts.reserve(workload.cashflows.size());
  for (const rates::CashflowEvent& cashflow : workload.cashflows) {
    const std::uint32_t path_index = rates::sparse_path_time_index(
        path.grid, workload.grid.times[cashflow.event_index]);
    schedule.cashflow_event_indices.push_back(path_index);
    schedule.cashflow_event_steps.push_back(path_index);
    schedule.cashflow_amounts.push_back(cashflow.amount);
  }

  if (workload.exercises.empty()) {
    append_sparse_cashflow_runs(workload, path, 0, workload.cashflows.size(),
                                schedule);
  }

  schedule.exercise_event_steps.reserve(workload.exercises.size());
  schedule.exercise_first_cashflow.reserve(workload.exercises.size());
  schedule.exercise_cashflow_count.reserve(workload.exercises.size());
  schedule.exercise_first_run.reserve(workload.exercises.size());
  schedule.exercise_run_count.reserve(workload.exercises.size());
  for (const rates::ExerciseEvent& exercise : workload.exercises) {
    schedule.exercise_event_steps.push_back(rates::sparse_path_time_index(
        path.grid,
        workload.grid.times[workload.cashflows[exercise.first_underlying_cashflow]
                                .event_index]));
    schedule.exercise_first_cashflow.push_back(
        exercise.first_underlying_cashflow);
    schedule.exercise_cashflow_count.push_back(
        exercise.underlying_cashflow_count);
    const std::uint32_t first_run =
        static_cast<std::uint32_t>(schedule.cashflow_run_amounts.size());
    append_sparse_cashflow_runs(workload, path, exercise.first_underlying_cashflow,
                                exercise.underlying_cashflow_count, schedule);
    const std::uint32_t run_count = static_cast<std::uint32_t>(
        schedule.cashflow_run_amounts.size() - first_run);
    schedule.exercise_first_run.push_back(first_run);
    schedule.exercise_run_count.push_back(run_count);
  }

  if (!workload.cashflows.empty()) {
    const rates::CashflowEvent& last = workload.cashflows.back();
    schedule.maturity_step = rates::sparse_path_time_index(
        path.grid, workload.grid.times[last.event_index]);
  }

  schedule.first_future_exercise_by_exposure.reserve(schedule.event_steps.size());
  std::size_t exercise_cursor = 0;
  for (std::uint32_t exposure_step : schedule.event_steps) {
    while (exercise_cursor < schedule.exercise_event_steps.size() &&
           schedule.exercise_event_steps[exercise_cursor] <= exposure_step) {
      ++exercise_cursor;
    }
    schedule.first_future_exercise_by_exposure.push_back(
        static_cast<std::uint32_t>(exercise_cursor));
  }
  if (!schedule.exercise_event_steps.empty()) {
    const auto first_expired = std::lower_bound(
        schedule.event_steps.begin(), schedule.event_steps.end(),
        schedule.exercise_event_steps.front());
    schedule.first_exercise_live_exposure_count =
        static_cast<std::uint32_t>(first_expired - schedule.event_steps.begin());
  }
  return schedule;
}

XvaCompiledExposureSchedules make_sparse_xva_exposure_schedules(
    const MixedXvaBook& book,
    const std::vector<double>& exposure_times) {
  XvaCompiledExposureSchedules schedules;
  schedules.swaps.reserve(book.swaps.size());
  for (const rates::CompiledRatesWorkload& workload : book.swaps) {
    schedules.swaps.push_back(make_sparse_trade_exposure_schedule(
        workload, book.sparse_path, exposure_times));
  }
  schedules.swaptions.reserve(book.swaptions.size());
  for (const rates::CompiledRatesWorkload& workload : book.swaptions) {
    schedules.swaptions.push_back(make_sparse_trade_exposure_schedule(
        workload, book.sparse_path, exposure_times));
  }
  schedules.bermudans.reserve(book.bermudans.size());
  for (const rates::CompiledRatesWorkload& workload : book.bermudans) {
    schedules.bermudans.push_back(make_sparse_trade_exposure_schedule(
        workload, book.sparse_path, exposure_times));
  }
  return schedules;
}

std::uint32_t workload_netting_set_id(
    const rates::CompiledRatesWorkload& workload) {
  return workload.products.empty() ? 0 : workload.products.front().netting_set_id;
}

std::size_t schedule_netting_set_count(
    const XvaCompiledExposureSchedules& schedules) {
  std::uint32_t max_id = 0;
  const auto scan = [&max_id](const std::vector<XvaTradeExposureSchedule>& items) {
    for (const XvaTradeExposureSchedule& schedule : items) {
      max_id = std::max(max_id, schedule.netting_set_id);
    }
  };
  scan(schedules.swaps);
  scan(schedules.swaptions);
  scan(schedules.bermudans);
  return static_cast<std::size_t>(max_id) + 1;
}

namespace {

bool swap_schedule_active_at(const XvaTradeExposureSchedule& schedule,
                             std::size_t exposure) {
  const std::vector<std::uint32_t>& cashflow_event_steps =
      schedule.cashflow_run_event_steps.empty()
          ? schedule.cashflow_event_steps
          : schedule.cashflow_run_event_steps;
  const std::vector<double>& cashflow_amounts =
      schedule.cashflow_run_amounts.empty() ? schedule.cashflow_amounts
                                            : schedule.cashflow_run_amounts;
  const std::uint32_t exposure_step = schedule.event_steps[exposure];
  const double value_offset =
      schedule.exposure_value_offsets.empty()
          ? schedule.value_offset
          : schedule.exposure_value_offsets[exposure];
  if (value_offset != 0.0 &&
      (!schedule.exposure_value_offsets.empty() ||
       exposure_step < schedule.maturity_step)) {
    return true;
  }
  for (std::size_t cashflow = cashflow_amounts.size(); cashflow > 0;) {
    --cashflow;
    if (cashflow_amounts[cashflow] != 0.0 &&
        cashflow_event_steps[cashflow] > exposure_step) {
      return true;
    }
    if (cashflow_event_steps[cashflow] <= exposure_step) {
      break;
    }
  }
  return false;
}

}  // namespace

XvaExposureWorkspacePlan make_xva_exposure_workspace_plan(
    const XvaCompiledExposureSchedules& schedules,
    std::size_t exposures,
    rates::ExposureWorkspacePolicy policy,
    bool full_exposure_grid_for_active_netting_sets) {
  XvaExposureWorkspacePlan plan;
  plan.policy = policy;
  plan.exposures = exposures;
  plan.netting_sets = schedule_netting_set_count(schedules);
  if (plan.netting_sets == 0 || exposures == 0) {
    return plan;
  }

  const std::size_t dense_size = plan.netting_sets * exposures;
  if (policy == rates::ExposureWorkspacePolicy::Dense) {
    plan.active_netting_sets.reserve(plan.netting_sets);
    plan.active_exposure_dates_by_netting_set.assign(plan.netting_sets, {});
    plan.active_netting_exposure_pairs.reserve(dense_size);
    plan.first_active_pair_by_netting_set.assign(plan.netting_sets, 0);
    plan.active_pair_count_by_netting_set.assign(plan.netting_sets, 0);
    plan.dense_pair_to_active_pair.resize(dense_size);
    for (std::size_t netting_set = 0; netting_set < plan.netting_sets;
         ++netting_set) {
      plan.active_netting_sets.push_back(static_cast<std::uint32_t>(netting_set));
      plan.first_active_pair_by_netting_set[netting_set] =
          static_cast<std::uint32_t>(plan.active_netting_exposure_pairs.size());
      auto& active_dates =
          plan.active_exposure_dates_by_netting_set[netting_set];
      active_dates.reserve(exposures);
      for (std::size_t exposure = 0; exposure < exposures; ++exposure) {
        const std::size_t dense_index = netting_set * exposures + exposure;
        plan.dense_pair_to_active_pair[dense_index] =
            static_cast<std::uint32_t>(dense_index);
        active_dates.push_back(static_cast<std::uint32_t>(exposure));
        plan.active_netting_exposure_pairs.push_back(
            XvaNettingExposurePair{static_cast<std::uint32_t>(netting_set),
                                   static_cast<std::uint32_t>(exposure)});
      }
      plan.active_pair_count_by_netting_set[netting_set] =
          static_cast<std::uint32_t>(exposures);
    }
    return plan;
  }

  std::vector<unsigned char> active(dense_size, 0);
  std::vector<unsigned char> active_netting(plan.netting_sets, 0);
  const auto mark = [&](std::uint32_t netting_set, std::size_t exposure) {
    if (netting_set >= plan.netting_sets || exposure >= exposures) {
      return;
    }
    active[static_cast<std::size_t>(netting_set) * exposures + exposure] = 1;
    active_netting[netting_set] = 1;
  };
  for (const XvaTradeExposureSchedule& schedule : schedules.swaps) {
    if (full_exposure_grid_for_active_netting_sets &&
        schedule.netting_set_id < plan.netting_sets) {
      active_netting[schedule.netting_set_id] = 1;
    }
    for (std::size_t exposure = 0; exposure < schedule.event_steps.size();
         ++exposure) {
      if (swap_schedule_active_at(schedule, exposure)) {
        mark(schedule.netting_set_id, exposure);
      }
    }
  }
  for (const XvaTradeExposureSchedule& schedule : schedules.swaptions) {
    if (full_exposure_grid_for_active_netting_sets &&
        schedule.netting_set_id < plan.netting_sets) {
      active_netting[schedule.netting_set_id] = 1;
    }
    for (std::size_t exposure = 0;
         exposure < schedule.first_exercise_live_exposure_count; ++exposure) {
      mark(schedule.netting_set_id, exposure);
    }
  }
  for (const XvaTradeExposureSchedule& schedule : schedules.bermudans) {
    if (full_exposure_grid_for_active_netting_sets &&
        schedule.netting_set_id < plan.netting_sets) {
      active_netting[schedule.netting_set_id] = 1;
    }
    for (std::size_t exposure = 0; exposure < schedule.event_steps.size();
         ++exposure) {
      if (schedule.first_future_exercise_by_exposure[exposure] <
          schedule.exercise_event_steps.size()) {
        mark(schedule.netting_set_id, exposure);
      }
    }
  }
  if (full_exposure_grid_for_active_netting_sets) {
    for (std::size_t netting_set = 0; netting_set < plan.netting_sets;
         ++netting_set) {
      if (!active_netting[netting_set]) {
        continue;
      }
      for (std::size_t exposure = 0; exposure < exposures; ++exposure) {
        active[netting_set * exposures + exposure] = 1;
      }
    }
  }

  plan.active_exposure_dates_by_netting_set.assign(plan.netting_sets, {});
  plan.first_active_pair_by_netting_set.assign(plan.netting_sets, 0);
  plan.active_pair_count_by_netting_set.assign(plan.netting_sets, 0);
  plan.dense_pair_to_active_pair.assign(
      dense_size, std::numeric_limits<std::uint32_t>::max());
  for (std::size_t netting_set = 0; netting_set < plan.netting_sets;
       ++netting_set) {
    plan.first_active_pair_by_netting_set[netting_set] =
        static_cast<std::uint32_t>(plan.active_netting_exposure_pairs.size());
    auto& active_dates = plan.active_exposure_dates_by_netting_set[netting_set];
    for (std::size_t exposure = 0; exposure < exposures; ++exposure) {
      const std::size_t dense_index = netting_set * exposures + exposure;
      if (!active[dense_index]) {
        continue;
      }
      if (active_dates.empty()) {
        plan.active_netting_sets.push_back(
            static_cast<std::uint32_t>(netting_set));
      }
      plan.dense_pair_to_active_pair[dense_index] =
          static_cast<std::uint32_t>(plan.active_netting_exposure_pairs.size());
      active_dates.push_back(static_cast<std::uint32_t>(exposure));
      plan.active_netting_exposure_pairs.push_back(
          XvaNettingExposurePair{static_cast<std::uint32_t>(netting_set),
                                 static_cast<std::uint32_t>(exposure)});
    }
    plan.active_pair_count_by_netting_set[netting_set] =
        static_cast<std::uint32_t>(active_dates.size());
  }
  return plan;
}

XvaCompiledExposureSchedules make_sparse_xva_exposure_schedules_multi_netting(
    const MixedXvaBook& book,
    const std::vector<double>& exposure_times) {
  XvaCompiledExposureSchedules schedules;

  std::uint32_t max_netting_set = 0;
  const auto scan_netting_sets =
      [&max_netting_set](
          const std::vector<rates::CompiledRatesWorkload>& workloads) {
        for (const rates::CompiledRatesWorkload& workload : workloads) {
          max_netting_set =
              std::max(max_netting_set, workload_netting_set_id(workload));
        }
      };

  scan_netting_sets(book.swaps);
  scan_netting_sets(book.swaptions);
  scan_netting_sets(book.bermudans);

  const std::size_t netting_sets = static_cast<std::size_t>(max_netting_set) + 1;
  std::vector<XvaTradeExposureSchedule> aggregated_swaps(netting_sets);
  for (std::size_t netting_set = 0; netting_set < netting_sets; ++netting_set) {
    XvaTradeExposureSchedule& schedule = aggregated_swaps[netting_set];
    schedule.netting_set_id = static_cast<std::uint32_t>(netting_set);
    schedule.event_indices.reserve(exposure_times.size());
    schedule.event_steps.reserve(exposure_times.size());
    schedule.exposure_value_offsets.assign(exposure_times.size(), 0.0);
    for (double t : exposure_times) {
      const std::uint32_t path_index =
          rates::sparse_path_time_index(book.sparse_path.grid, t);
      schedule.event_indices.push_back(path_index);
      schedule.event_steps.push_back(path_index);
    }
    schedule.maturity_step =
        book.sparse_path.grid.times.empty()
            ? 0
            : static_cast<std::uint32_t>(book.sparse_path.grid.times.size() - 1);
  }

  std::vector<std::vector<double>> cashflow_amount_by_event(
      netting_sets, std::vector<double>(book.sparse_path.grid.times.size(), 0.0));
  for (const rates::CompiledRatesWorkload& workload : book.swaps) {
    const std::uint32_t netting_set = workload_netting_set_id(workload);
    XvaTradeExposureSchedule& schedule = aggregated_swaps[netting_set];
    const double value_offset =
        workload.products.empty() ? 0.0 : workload.products.front().value_offset;
    const std::uint32_t maturity_step =
        workload.cashflows.empty()
            ? 0
            : rates::sparse_path_time_index(
                  book.sparse_path.grid,
                  workload.grid.times[workload.cashflows.back().event_index]);
    for (std::size_t exposure = 0; exposure < schedule.event_steps.size();
         ++exposure) {
      if (schedule.event_steps[exposure] < maturity_step) {
        schedule.exposure_value_offsets[exposure] += value_offset;
      }
    }
    for (const rates::CashflowEvent& cashflow : workload.cashflows) {
      const std::uint32_t path_index = rates::sparse_path_time_index(
          book.sparse_path.grid, workload.grid.times[cashflow.event_index]);
      cashflow_amount_by_event[netting_set][path_index] += cashflow.amount;
    }
  }

  schedules.swaps.reserve(netting_sets);
  for (std::size_t netting_set = 0; netting_set < netting_sets; ++netting_set) {
    XvaTradeExposureSchedule& schedule = aggregated_swaps[netting_set];
    for (std::size_t event = 0; event < cashflow_amount_by_event[netting_set].size();
         ++event) {
      const double amount = cashflow_amount_by_event[netting_set][event];
      if (amount == 0.0) {
        continue;
      }
      const std::uint32_t path_index = static_cast<std::uint32_t>(event);
      schedule.cashflow_run_event_indices.push_back(path_index);
      schedule.cashflow_run_event_steps.push_back(path_index);
      schedule.cashflow_run_amounts.push_back(amount);
    }
    if (!schedule.cashflow_run_amounts.empty() ||
        std::any_of(schedule.exposure_value_offsets.begin(),
                    schedule.exposure_value_offsets.end(),
                    [](double value) { return value != 0.0; })) {
      schedules.swaps.push_back(std::move(schedule));
    }
  }

  schedules.swaptions.reserve(book.swaptions.size());
  for (const rates::CompiledRatesWorkload& workload : book.swaptions) {
    XvaTradeExposureSchedule schedule = make_sparse_trade_exposure_schedule(
        workload, book.sparse_path, exposure_times);
    schedule.netting_set_id = workload_netting_set_id(workload);
    schedules.swaptions.push_back(std::move(schedule));
  }
  schedules.bermudans.reserve(book.bermudans.size());
  for (const rates::CompiledRatesWorkload& workload : book.bermudans) {
    XvaTradeExposureSchedule schedule = make_sparse_trade_exposure_schedule(
        workload, book.sparse_path, exposure_times);
    schedule.netting_set_id = workload_netting_set_id(workload);
    schedules.bermudans.push_back(std::move(schedule));
  }
  return schedules;
}

XvaCompiledExposureSchedules make_xva_exposure_schedules(
    const MixedXvaBook& book,
    const std::vector<double>& exposure_times) {
  XvaCompiledExposureSchedules schedules;
  schedules.swaps.reserve(book.swaps.size());
  for (const rates::CompiledRatesWorkload& workload : book.swaps) {
    schedules.swaps.push_back(
        make_trade_exposure_schedule(workload, exposure_times));
  }
  schedules.swaptions.reserve(book.swaptions.size());
  for (const rates::CompiledRatesWorkload& workload : book.swaptions) {
    schedules.swaptions.push_back(
        make_trade_exposure_schedule(workload, exposure_times));
  }
  schedules.bermudans.reserve(book.bermudans.size());
  for (const rates::CompiledRatesWorkload& workload : book.bermudans) {
    schedules.bermudans.push_back(
        make_trade_exposure_schedule(workload, exposure_times));
  }
  return schedules;
}


}  // namespace xva_bench
