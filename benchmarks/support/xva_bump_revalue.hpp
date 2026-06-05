#pragma once

#include "benchmarks/support/xva_exposure_engine.hpp"

namespace xva_bench {

XvaRunResult run_bump_revalue(const MixedXvaBook& book,
                              const MixedXvaSpec& spec,
                              const rates::XvaConfig& xva_config,
                              std::size_t threads,
                              double bump_size);

}  // namespace xva_bench
