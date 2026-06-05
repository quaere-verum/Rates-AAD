#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "benchmarks/support/xva_book_factory.hpp"
#include "rates/curves/risk_scatter.hpp"
#include "util/simd.hpp"

namespace xva_bench {

std::vector<std::uint32_t> exposure_event_indices(
    const rates::CompiledRatesWorkload& workload,
    const std::vector<double>& exposure_times);

struct XvaTradeWorkspace {
  explicit XvaTradeWorkspace(const rates::CompiledRatesWorkload& workload)
      : event_dfs(workload.grid.times.size(), 0.0),
        event_df_adjoints(workload.grid.times.size(), 0.0),
        log_df_adjoints(workload.grid.times.size(), 0.0),
        gradient(workload.active_inputs, 0.0) {}

  XvaTradeWorkspace(std::size_t event_count, std::size_t active_inputs)
      : event_dfs(event_count, 0.0),
        event_df_adjoints(event_count, 0.0),
        log_df_adjoints(event_count, 0.0),
        gradient(active_inputs, 0.0) {}

  std::vector<double> event_dfs;
  std::vector<double> event_df_adjoints;
  std::vector<double> log_df_adjoints;
  std::vector<double> gradient;
};

struct XvaWorkerWorkspace {
  explicit XvaWorkerWorkspace(const MixedXvaBook& book)
      : normals(book.max_steps, 0.0),
        net_gradient(book.curve.zero_rates.size(), 0.0),
        net_values(book.exposure_times.size(), 0.0),
        exposure_coefficients(book.exposure_times.size(), 0.0),
        swaption_intrinsics(book.swaptions.size(), 0.0) {
    swap_workspaces.reserve(book.swaps.size());
    for (const rates::CompiledRatesWorkload& workload : book.swaps) {
      swap_workspaces.emplace_back(workload);
    }
    swaption_workspaces.reserve(book.swaptions.size());
    for (const rates::CompiledRatesWorkload& workload : book.swaptions) {
      swaption_workspaces.emplace_back(workload);
    }
    bermudan_workspaces.reserve(book.bermudans.size());
    for (const rates::CompiledRatesWorkload& workload : book.bermudans) {
      bermudan_workspaces.emplace_back(workload);
      bermudan_exercise_intrinsics.emplace_back(workload.exercises.size(), 0.0);
      bermudan_exercise_coefficients.emplace_back(workload.exercises.size(), 0.0);
    }
  }

  std::vector<double> normals;
  std::vector<double> net_gradient;
  std::vector<double> net_values;
  std::vector<double> exposure_coefficients;
  std::vector<double> swaption_intrinsics;
  std::vector<std::vector<double>> bermudan_exercise_intrinsics;
  std::vector<std::vector<double>> bermudan_exercise_coefficients;
  std::vector<XvaTradeWorkspace> swap_workspaces;
  std::vector<XvaTradeWorkspace> swaption_workspaces;
  std::vector<XvaTradeWorkspace> bermudan_workspaces;
};

#if defined(RATES_AAD_ENABLE_AVX2)
struct XvaBatchTradeWorkspace {
  explicit XvaBatchTradeWorkspace(const rates::CompiledRatesWorkload& workload)
      : event_dfs(workload.grid.times.size(), util::simd::Vec4d(0.0)),
        event_df_adjoints(workload.grid.times.size(), util::simd::Vec4d(0.0)),
        gradient(workload.active_inputs * 4, 0.0) {}

  XvaBatchTradeWorkspace(std::size_t event_count, std::size_t active_inputs)
      : event_dfs(event_count, util::simd::Vec4d(0.0)),
        event_df_adjoints(event_count, util::simd::Vec4d(0.0)),
        gradient(active_inputs * 4, 0.0) {}

  std::vector<util::simd::Vec4d> event_dfs;
  std::vector<util::simd::Vec4d> event_df_adjoints;
  std::vector<double> gradient;
};

#if defined(RATES_AAD_ENABLE_AVX512)
struct XvaBatch8TradeWorkspace {
  XvaBatch8TradeWorkspace(std::size_t event_count, std::size_t active_inputs)
      : event_dfs(event_count, util::simd::Vec8d(0.0)),
        event_df_adjoints(event_count, util::simd::Vec8d(0.0)),
        gradient(active_inputs * 8, 0.0) {}

  std::vector<util::simd::Vec8d> event_dfs;
  std::vector<util::simd::Vec8d> event_df_adjoints;
  std::vector<double> gradient;
};
#endif

struct XvaBatchEventDfRun {
  util::simd::Vec4d* values = nullptr;
  std::uint32_t count = 0;
};

struct XvaBatchWorkerWorkspace {
  explicit XvaBatchWorkerWorkspace(const MixedXvaBook& book)
      : shared_zero_rates(rates::make_curve_step_data(
              book.curve, book.curve.zero_rates.size(), xva_book_dt(book),
              book.max_steps).zero_rate),
        net_gradient(book.curve.zero_rates.size() * 4, 0.0),
        path_objective(4, 0.0),
        net_values(book.exposure_times.size(), util::simd::Vec4d(0.0)),
        exposure_coefficients(book.exposure_times.size(),
                              util::simd::Vec4d(0.0)),
        swaption_intrinsics(book.swaptions.size(), util::simd::Vec4d(0.0)) {
    swap_workspaces.reserve(book.swaps.size());
    for (const rates::CompiledRatesWorkload& workload : book.swaps) {
      swap_workspaces.emplace_back(workload);
    }
    swaption_workspaces.reserve(book.swaptions.size());
    for (const rates::CompiledRatesWorkload& workload : book.swaptions) {
      swaption_workspaces.emplace_back(workload);
    }
    bermudan_workspaces.reserve(book.bermudans.size());
    for (const rates::CompiledRatesWorkload& workload : book.bermudans) {
      bermudan_workspaces.emplace_back(workload);
      bermudan_exercise_intrinsics.emplace_back(
          workload.exercises.size(), util::simd::Vec4d(0.0));
      bermudan_exercise_coefficients.emplace_back(
          workload.exercises.size(), util::simd::Vec4d(0.0));
    }
    build_shared_df_schedule(book);
  }

  void build_shared_df_schedule(const MixedXvaBook& book) {
    shared_df_run_start.assign(book.max_steps, 0);
    shared_df_run_count.assign(book.max_steps, 0);
    const auto count_runs =
        [this](const std::vector<rates::CompiledRatesWorkload>& workloads) {
          for (const rates::CompiledRatesWorkload& workload : workloads) {
            for (std::size_t step = 0; step < workload.grid.steps; ++step) {
              if (workload.grid.event_count_at_step[step] != 0) {
                ++shared_df_run_count[step];
              }
            }
          }
        };
    count_runs(book.swaps);
    count_runs(book.swaptions);
    count_runs(book.bermudans);

    std::uint32_t total = 0;
    for (std::size_t step = 0; step < book.max_steps; ++step) {
      shared_df_run_start[step] = total;
      total += shared_df_run_count[step];
    }
    shared_df_runs.assign(total, XvaBatchEventDfRun{});

    std::vector<std::uint32_t> cursor = shared_df_run_start;
    const auto fill_runs =
        [this, &cursor](const std::vector<rates::CompiledRatesWorkload>& workloads,
                        std::vector<XvaBatchTradeWorkspace>& workspaces) {
          for (std::size_t trade = 0; trade < workloads.size(); ++trade) {
            const rates::CompiledRatesWorkload& workload = workloads[trade];
            for (std::size_t step = 0; step < workload.grid.steps; ++step) {
              const std::uint32_t count =
                  workload.grid.event_count_at_step[step];
              if (count == 0) {
                continue;
              }
              const std::uint32_t begin =
                  workload.grid.first_event_at_step[step];
              shared_df_runs[cursor[step]++] =
                  XvaBatchEventDfRun{workspaces[trade].event_dfs.data() + begin,
                                     count};
            }
          }
        };
    fill_runs(book.swaps, swap_workspaces);
    fill_runs(book.swaptions, swaption_workspaces);
    fill_runs(book.bermudans, bermudan_workspaces);
  }

  std::vector<double> shared_zero_rates;
  std::vector<std::uint32_t> shared_df_run_start;
  std::vector<std::uint32_t> shared_df_run_count;
  std::vector<XvaBatchEventDfRun> shared_df_runs;
  std::vector<double> net_gradient;
  std::vector<double> path_objective;
  std::vector<util::simd::Vec4d> net_values;
  std::vector<util::simd::Vec4d> exposure_coefficients;
  std::vector<util::simd::Vec4d> swaption_intrinsics;
  std::vector<std::vector<util::simd::Vec4d>> bermudan_exercise_intrinsics;
  std::vector<std::vector<util::simd::Vec4d>> bermudan_exercise_coefficients;
  std::vector<XvaBatchTradeWorkspace> swap_workspaces;
  std::vector<XvaBatchTradeWorkspace> swaption_workspaces;
  std::vector<XvaBatchTradeWorkspace> bermudan_workspaces;
};
#endif

struct XvaTradeExposureSchedule {
  std::uint32_t netting_set_id = 0;
  std::vector<std::uint32_t> event_indices;
  std::vector<std::uint32_t> event_steps;
  std::vector<std::uint32_t> cashflow_event_indices;
  std::vector<std::uint32_t> cashflow_event_steps;
  std::vector<double> cashflow_amounts;
  std::vector<std::uint32_t> cashflow_run_event_indices;
  std::vector<std::uint32_t> cashflow_run_event_steps;
  std::vector<double> cashflow_run_amounts;
  std::vector<std::uint32_t> exercise_event_steps;
  std::vector<std::uint32_t> exercise_first_cashflow;
  std::vector<std::uint32_t> exercise_cashflow_count;
  std::vector<std::uint32_t> exercise_first_run;
  std::vector<std::uint32_t> exercise_run_count;
  std::vector<std::uint32_t> first_future_exercise_by_exposure;
  std::uint32_t first_exercise_live_exposure_count = 0;
  std::uint32_t maturity_step = 0;
  double value_offset = 0.0;
  std::vector<double> exposure_value_offsets;
};

struct XvaCompiledExposureSchedules {
  std::vector<XvaTradeExposureSchedule> swaps;
  std::vector<XvaTradeExposureSchedule> swaptions;
  std::vector<XvaTradeExposureSchedule> bermudans;
};

struct XvaNettingExposurePair {
  std::uint32_t netting_set_id = 0;
  std::uint32_t exposure_index = 0;
};

struct XvaExposureWorkspacePlan {
  rates::ExposureWorkspacePolicy policy = rates::ExposureWorkspacePolicy::Dense;
  std::size_t netting_sets = 0;
  std::size_t exposures = 0;
  std::vector<std::uint32_t> active_netting_sets;
  std::vector<std::vector<std::uint32_t>> active_exposure_dates_by_netting_set;
  std::vector<XvaNettingExposurePair> active_netting_exposure_pairs;
  std::vector<std::uint32_t> first_active_pair_by_netting_set;
  std::vector<std::uint32_t> active_pair_count_by_netting_set;
  std::vector<std::uint32_t> dense_pair_to_active_pair;
};

XvaCompiledExposureSchedules make_sparse_xva_exposure_schedules(
    const MixedXvaBook& book,
    const std::vector<double>& exposure_times);

XvaCompiledExposureSchedules make_sparse_xva_exposure_schedules_multi_netting(
    const MixedXvaBook& book,
    const std::vector<double>& exposure_times);

XvaCompiledExposureSchedules make_xva_exposure_schedules(
    const MixedXvaBook& book,
    const std::vector<double>& exposure_times);

std::size_t schedule_netting_set_count(
    const XvaCompiledExposureSchedules& schedules);

XvaExposureWorkspacePlan make_xva_exposure_workspace_plan(
    const XvaCompiledExposureSchedules& schedules,
    std::size_t exposures,
    rates::ExposureWorkspacePolicy policy,
    bool full_exposure_grid_for_active_netting_sets);

}  // namespace xva_bench
