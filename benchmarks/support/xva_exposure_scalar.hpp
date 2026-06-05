#pragma once

#include "benchmarks/support/xva_exposure_types.hpp"
#include "benchmarks/support/xva_exposure_workspaces.hpp"
#include "rates/xva/default_weights.hpp"
#include "rates/xva/xva_config.hpp"

namespace xva_bench {

void run_event_time_xva_worker_range(
    const MixedXvaBook& book,
    const MixedXvaSpec& spec,
    const rates::XvaConfig& xva_config,
    const rates::XvaDefaultWeights& default_weights,
    const XvaCompiledExposureSchedules& schedules,
    const XvaExposureWorkspacePlan& workspace_plan,
    std::size_t first_path,
    std::size_t path_count,
    XvaWorkerPartial& partial);

void run_naive_event_time_xva_worker_range(
    const MixedXvaBook& book,
    const MixedXvaSpec& spec,
    const rates::XvaConfig& xva_config,
    const rates::XvaDefaultWeights& default_weights,
    std::size_t first_path,
    std::size_t path_count,
    XvaWorkerPartial& partial);

void run_xva_profile_worker_range(
    const MixedXvaBook& book,
    const MixedXvaSpec& spec,
    const rates::XvaConfig& xva_config,
    const rates::XvaDefaultWeights& default_weights,
    std::size_t first_path,
    std::size_t path_count,
    XvaWorkerPartial& partial);

void run_partitioned_xva_worker_range(
    const MixedXvaBook& book,
    const MixedXvaSpec& spec,
    const rates::XvaConfig& xva_config,
    const rates::XvaDefaultWeights& default_weights,
    std::size_t first_path,
    std::size_t path_count,
    XvaWorkerPartial& partial);

}  // namespace xva_bench
