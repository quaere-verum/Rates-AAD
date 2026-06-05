#pragma once

#include "benchmarks/support/xva_book_factory.hpp"
#include "benchmarks/support/xva_exposure_reductions.hpp"
#include "benchmarks/support/xva_exposure_types.hpp"
#include "benchmarks/support/xva_exposure_workspaces.hpp"
#include "rates/engines/compiled/compiled_xva_options.hpp"
#include "rates/xva/xva_config.hpp"

namespace xva_bench {

XvaRunResult run_event_time_xva_scalar_parallel(
    const MixedXvaBook& book,
    const MixedXvaSpec& spec,
    const rates::XvaConfig& xva_config,
    std::size_t requested_threads);

XvaRunResult run_optimized_xva_parallel(const MixedXvaBook& book,
                                        const MixedXvaSpec& spec,
                                        const rates::XvaConfig& xva_config,
                                        std::size_t requested_threads);

PreparedXvaRunResult run_prepared_optimized_xva_benchmark(
    const MixedXvaBook& book,
    const MixedXvaSpec& spec,
    const rates::XvaConfig& xva_config,
    std::size_t requested_threads,
    std::size_t warmup_runs,
    std::size_t timed_runs,
    bool include_normal_generation,
    rates::CashflowCompressionPolicy compression_policy,
    rates::ThreadSchedulingPolicy scheduling_policy,
    rates::ExposureWorkspacePolicy exposure_workspace_policy);

XvaRunResult run_public_compiled_xva_plan_parallel(
    const MixedXvaBook& book,
    const MixedXvaSpec& spec,
    const rates::XvaConfig& xva_config,
    std::size_t requested_threads);

XvaRunResult run_event_time_xva_avx2_batch4_parallel(
    const MixedXvaBook& book,
    const MixedXvaSpec& spec,
    const rates::XvaConfig& xva_config,
    std::size_t requested_threads,
    rates::ExposureWorkspacePolicy exposure_workspace_policy =
        rates::ExposureWorkspacePolicy::Dense);

XvaRunResult run_event_time_xva_avx2_batch4_multi_netting_parallel(
    const MixedXvaBook& book,
    const MixedXvaSpec& spec,
    const rates::XvaConfig& xva_config,
    std::size_t requested_threads,
    rates::ExposureWorkspacePolicy exposure_workspace_policy =
        rates::ExposureWorkspacePolicy::Dense);

XvaRunResult run_event_time_xva_avx512_batch8_parallel(
    const MixedXvaBook& book,
    const MixedXvaSpec& spec,
    const rates::XvaConfig& xva_config,
    std::size_t requested_threads);

XvaRunResult run_naive_event_time_xva_parallel(
    const MixedXvaBook& book,
    const MixedXvaSpec& spec,
    const rates::XvaConfig& xva_config,
    std::size_t requested_threads);

XvaRunResult run_partitioned_optimized_xva_parallel(
    const MixedXvaBook& book,
    const MixedXvaSpec& spec,
    const rates::XvaConfig& xva_config,
    std::size_t requested_threads);

XvaRunResult run_scalar_optimized_xva_parallel(
    const MixedXvaBook& book,
    const MixedXvaSpec& spec,
    const rates::XvaConfig& xva_config,
    std::size_t requested_threads);

XvaRunResult run_naive_xva_parallel(const MixedXvaBook& book,
                                    const MixedXvaSpec& spec,
                                    const rates::XvaConfig& xva_config,
                                    std::size_t requested_threads);

double profile_max(const std::vector<double>& values);
MixedXvaBook bumped_book(const MixedXvaBook& book,
                         std::size_t zero_index,
                         double bump);

}  // namespace xva_bench
