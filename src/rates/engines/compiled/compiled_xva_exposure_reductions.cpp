#include "rates/engines/compiled/detail/compiled_xva_exposure_detail.hpp"

#include <algorithm>

#include "rates/xva/xva_valuation.hpp"

namespace rates {

CompiledXvaExposureRunResult reduce_xva_partials(const rates::XvaConfig& xva_config,
                                 const CompiledXvaExposureRunConfig& spec,
                                 std::vector<XvaWorkerPartial>& partials) {
  CompiledXvaExposureRunResult output;
  execution::MonteCarloAccumulator reduced(spec.active_inputs);
  std::vector<double> epe_sum(xva_config.exposure_times.size(), 0.0);
  std::vector<double> ene_sum(xva_config.exposure_times.size(), 0.0);
  {
    execution::KernelTimingScope timing(output.timing.merge_seconds);
    for (const XvaWorkerPartial& partial : partials) {
      reduced.merge(partial.accumulator);
      output.timing.merge(partial.timing);
      for (std::size_t i = 0; i < epe_sum.size(); ++i) {
        epe_sum[i] += partial.epe_sum[i];
        ene_sum[i] += partial.ene_sum[i];
      }
    }
  }
  const execution::MonteCarloResult objective = reduced.result();
  const double inv_paths = 1.0 / static_cast<double>(spec.paths);
  for (double& value : epe_sum) {
    value *= inv_paths;
  }
  for (double& value : ene_sum) {
    value *= inv_paths;
  }
  output.xva = rates::value_xva_profile(
      xva_config, epe_sum, ene_sum, objective.gradients);
  output.standard_error = objective.standard_error;
  output.average_tape_nodes = objective.average_tape_nodes;
  return output;
}

double profile_max(const std::vector<double>& values) {
  return values.empty() ? 0.0 : *std::max_element(values.begin(), values.end());
}

}  // namespace rates

