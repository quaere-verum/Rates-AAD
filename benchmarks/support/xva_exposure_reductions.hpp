#pragma once

#include <vector>

#include "benchmarks/support/xva_book_factory.hpp"
#include "benchmarks/support/xva_exposure_types.hpp"
#include "rates/xva/xva_config.hpp"

namespace xva_bench {

XvaRunResult reduce_xva_partials(const rates::XvaConfig& xva_config,
                                 const MixedXvaSpec& spec,
                                 std::vector<XvaWorkerPartial>& partials);

}  // namespace xva_bench
