#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "aad/context.hpp"
#include "execution/aggregator.hpp"
#include "rates/engines/compiled/compiled_xva_exposure.hpp"
#include "rates/xva/default_weights.hpp"
#include "rates/xva/xva_config.hpp"
#include "util/simd.hpp"

namespace rates {

struct XvaWorkerPartial {
  explicit XvaWorkerPartial(std::size_t gradients, std::size_t exposure_dates)
      : accumulator(gradients),
        epe_sum(exposure_dates, 0.0),
        ene_sum(exposure_dates, 0.0) {}

  execution::MonteCarloAccumulator accumulator;
  std::vector<double> epe_sum;
  std::vector<double> ene_sum;
  execution::KernelTimingStats timing;
};

struct XvaTradeWorkspace {
  explicit XvaTradeWorkspace(const CompiledRatesWorkload& workload)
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
  explicit XvaWorkerWorkspace(const CompiledXvaExposureBook& book)
      : normals(book.max_steps, 0.0),
        net_gradient(book.curve.zero_rates.size(), 0.0),
        net_values(book.exposure_times.size(), 0.0),
        exposure_coefficients(book.exposure_times.size(), 0.0),
        swaption_intrinsics(book.swaptions.size(), 0.0) {
    swap_workspaces.reserve(book.swaps.size());
    for (const CompiledRatesWorkload& workload : book.swaps) {
      swap_workspaces.emplace_back(workload);
    }
    swaption_workspaces.reserve(book.swaptions.size());
    for (const CompiledRatesWorkload& workload : book.swaptions) {
      swaption_workspaces.emplace_back(workload);
    }
    bermudan_workspaces.reserve(book.bermudans.size());
    for (const CompiledRatesWorkload& workload : book.bermudans) {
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
  explicit XvaBatchTradeWorkspace(const CompiledRatesWorkload& workload)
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
  explicit XvaBatchWorkerWorkspace(const CompiledXvaExposureBook& book);

  void build_shared_df_schedule(const CompiledXvaExposureBook& book);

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
  ExposureWorkspacePolicy policy = ExposureWorkspacePolicy::Dense;
  std::size_t netting_sets = 0;
  std::size_t exposures = 0;
  std::vector<std::uint32_t> active_netting_sets;
  std::vector<std::vector<std::uint32_t>> active_exposure_dates_by_netting_set;
  std::vector<XvaNettingExposurePair> active_netting_exposure_pairs;
  std::vector<std::uint32_t> first_active_pair_by_netting_set;
  std::vector<std::uint32_t> active_pair_count_by_netting_set;
  std::vector<std::uint32_t> dense_pair_to_active_pair;
};

double compiled_xva_exposure_book_dt(const CompiledXvaExposureBook& book);
bool compiled_xva_exposure_book_has_shared_path_dynamics(
    const CompiledXvaExposureBook& book);

std::vector<std::uint32_t> exposure_event_indices(
    const CompiledRatesWorkload& workload,
    const std::vector<double>& exposure_times);
XvaCompiledExposureSchedules make_sparse_xva_exposure_schedules(
    const CompiledXvaExposureBook& book,
    const std::vector<double>& exposure_times);
XvaCompiledExposureSchedules make_sparse_xva_exposure_schedules_multi_netting(
    const CompiledXvaExposureBook& book,
    const std::vector<double>& exposure_times);
XvaCompiledExposureSchedules make_xva_exposure_schedules(
    const CompiledXvaExposureBook& book,
    const std::vector<double>& exposure_times);
std::size_t schedule_netting_set_count(
    const XvaCompiledExposureSchedules& schedules);
XvaExposureWorkspacePlan make_xva_exposure_workspace_plan(
    const XvaCompiledExposureSchedules& schedules,
    std::size_t exposures,
    ExposureWorkspacePolicy policy,
    bool full_exposure_grid_for_active_netting_sets);

CompiledXvaExposureRunResult reduce_xva_partials(
    const XvaConfig& xva_config,
    const CompiledXvaExposureRunConfig& run_config,
    std::vector<XvaWorkerPartial>& partials);

void run_event_time_xva_worker_range(
    const CompiledXvaExposureBook& book,
    const CompiledXvaExposureRunConfig& run_config,
    const XvaConfig& xva_config,
    const XvaDefaultWeights& default_weights,
    const XvaCompiledExposureSchedules& schedules,
    const XvaExposureWorkspacePlan& workspace_plan,
    std::size_t first_path,
    std::size_t path_count,
    XvaWorkerPartial& partial);

void run_xva_profile_worker_range(const CompiledXvaExposureBook& book,
                                  const CompiledXvaExposureRunConfig& run_config,
                                  const XvaConfig& xva_config,
                                  const XvaDefaultWeights& default_weights,
                                  std::size_t first_path,
                                  std::size_t path_count,
                                  XvaWorkerPartial& partial);

void fill_bermudan_intrinsics(const XvaTradeExposureSchedule& schedule,
                              const XvaTradeWorkspace& workspace,
                              std::vector<double>& intrinsics);
double bermudan_future_mtm(const CompiledRatesWorkload& workload,
                           const FrozenExercisePolicy& policy,
                           std::uint32_t exposure_event,
                           const XvaTradeWorkspace& workspace);
void add_bermudan_future_adjoints(const CompiledRatesWorkload& workload,
                                  const FrozenExercisePolicy& policy,
                                  std::uint32_t exposure_event,
                                  double coeff,
                                  const XvaTradeWorkspace& read_workspace,
                                  XvaTradeWorkspace& workspace);
void add_bermudan_profile_to_net(
    const FrozenExercisePolicy& policy,
    const XvaTradeExposureSchedule& schedule,
    const std::vector<double>& intrinsics,
    std::vector<double>& net_values);
void add_bermudan_profile_adjoints(
    const FrozenExercisePolicy& policy,
    const XvaTradeExposureSchedule& schedule,
    const std::vector<double>& exposure_coefficients,
    const std::vector<double>& intrinsics,
    std::vector<double>& exercise_coefficients,
    XvaTradeWorkspace& workspace);
void active_fill_bermudan_intrinsics(
    const XvaTradeExposureSchedule& schedule,
    const std::vector<aad::FastActive>& dfs,
    std::vector<aad::FastActive>& intrinsics,
    const aad::TapeMath& math);
void active_add_bermudan_profile_to_net(
    const FrozenExercisePolicy& policy,
    const XvaTradeExposureSchedule& schedule,
    const std::vector<aad::FastActive>& intrinsics,
    std::vector<aad::FastActive>& net_values,
    const aad::TapeMath& math);

#if defined(RATES_AAD_ENABLE_AVX2)
void run_event_time_xva_batch4_worker_range(
    const CompiledXvaExposureBook& book,
    const CompiledXvaExposureRunConfig& run_config,
    const XvaConfig& xva_config,
    const XvaDefaultWeights& default_weights,
    const XvaCompiledExposureSchedules& schedules,
    const XvaExposureWorkspacePlan& workspace_plan,
    std::size_t first_path,
    std::size_t path_count,
    XvaWorkerPartial& partial);
#endif

#if defined(RATES_AAD_ENABLE_AVX2) && defined(RATES_AAD_ENABLE_AVX512)
void run_event_time_xva_batch8_worker_range(
    const CompiledXvaExposureBook& book,
    const CompiledXvaExposureRunConfig& run_config,
    const XvaConfig& xva_config,
    const XvaDefaultWeights& default_weights,
    const XvaCompiledExposureSchedules& schedules,
    std::size_t first_path,
    std::size_t path_count,
    XvaWorkerPartial& partial);
#endif

CompiledXvaExposureRunResult run_compiled_xva_exposure_parallel(
    const CompiledXvaExposureBook& book,
    const CompiledXvaExposureRunConfig& run_config,
    const XvaConfig& xva_config,
    std::size_t requested_threads);
CompiledXvaExposureRunResult run_compiled_xva_exposure_scalar_parallel(
    const CompiledXvaExposureBook& book,
    const CompiledXvaExposureRunConfig& run_config,
    const XvaConfig& xva_config,
    std::size_t requested_threads);
CompiledXvaExposureRunResult run_compiled_xva_exposure_batch4_parallel(
    const CompiledXvaExposureBook& book,
    const CompiledXvaExposureRunConfig& run_config,
    const XvaConfig& xva_config,
    std::size_t requested_threads);
CompiledXvaExposureRunResult run_compiled_xva_exposure_batch4_multi_netting_parallel(
    const CompiledXvaExposureBook& book,
    const CompiledXvaExposureRunConfig& run_config,
    const XvaConfig& xva_config,
    std::size_t requested_threads);
CompiledXvaExposureRunResult run_compiled_xva_exposure_batch8_parallel(
    const CompiledXvaExposureBook& book,
    const CompiledXvaExposureRunConfig& run_config,
    const XvaConfig& xva_config,
    std::size_t requested_threads);

}  // namespace rates
