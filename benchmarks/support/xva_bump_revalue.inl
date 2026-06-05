#include "benchmarks/support/xva_bump_revalue.hpp"

namespace xva_bench {

XvaRunResult run_bump_revalue(const MixedXvaBook& book,
                              const MixedXvaSpec& spec,
                              const rates::XvaConfig& xva_config,
                              std::size_t threads,
                              double bump_size) {
  XvaRunResult base = run_optimized_xva_parallel(
      book, spec, xva_config, threads);
  base.xva.gradients.assign(spec.active_inputs, 0.0);
  for (std::size_t i = 0; i < spec.active_inputs; ++i) {
    const MixedXvaBook up = bumped_book(book, i, bump_size);
    const MixedXvaBook down = bumped_book(book, i, -bump_size);
    const double up_value =
        run_optimized_xva_parallel(up, spec, xva_config, threads)
            .xva.cva_minus_dva;
    const double down_value =
        run_optimized_xva_parallel(down, spec, xva_config, threads)
            .xva.cva_minus_dva;
    base.xva.gradients[i] = (up_value - down_value) / (2.0 * bump_size);
  }
  return base;
}

}  // namespace xva_bench
