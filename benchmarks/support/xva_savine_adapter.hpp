#pragma once

#include "benchmarks/support/xva_exposure_engine.hpp"

namespace xva_bench {

#ifdef RATES_AAD_ENABLE_SAVINE_AAD
bool savine_xva_supports_config(const rates::XvaConfig& xva_config);

XvaRunResult run_savine_xva_parallel(const MixedXvaBook& book,
                                     const MixedXvaSpec& spec,
                                     const rates::XvaConfig& xva_config,
                                     std::size_t requested_threads);

XvaRunResult run_savine_optimized_xva_parallel(
    const MixedXvaBook& book,
    const MixedXvaSpec& spec,
    const rates::XvaConfig& xva_config,
    std::size_t requested_threads);
#endif

}  // namespace xva_bench
