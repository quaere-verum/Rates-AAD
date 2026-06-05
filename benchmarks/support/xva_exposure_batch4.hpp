#pragma once

#include "benchmarks/support/xva_exposure_types.hpp"
#include "benchmarks/support/xva_exposure_workspaces.hpp"
#include "rates/xva/default_weights.hpp"
#include "rates/xva/xva_config.hpp"

namespace xva_bench {

#if defined(RATES_AAD_ENABLE_AVX2)
void run_event_time_xva_batch4_worker_range(
    const MixedXvaBook& book,
    const MixedXvaSpec& spec,
    const rates::XvaConfig& xva_config,
    const rates::XvaDefaultWeights& default_weights,
    const XvaCompiledExposureSchedules& schedules,
    const XvaExposureWorkspacePlan& workspace_plan,
    std::size_t first_path,
    std::size_t path_count,
    XvaWorkerPartial& partial);

void run_xva_batch4_worker_range(
    const MixedXvaBook& book,
    const MixedXvaSpec& spec,
    const rates::XvaConfig& xva_config,
    const rates::XvaDefaultWeights& default_weights,
    std::size_t first_path,
    std::size_t path_count,
    XvaWorkerPartial& partial);
#endif

}  // namespace xva_bench
