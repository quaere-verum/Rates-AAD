#pragma once

#include <cstddef>

#include "rates/engines/workspaces/prepared_workload.hpp"

namespace rates {
class PreparedSwapKernelShape {
 public:
  explicit PreparedSwapKernelShape(const PreparedSwapMcWorkload& workload)
      : estimated_equivalent_nodes_(estimate_equivalent_nodes(workload)) {}

  std::size_t estimated_equivalent_nodes() const noexcept {
    return estimated_equivalent_nodes_;
  }

 private:
  static std::size_t estimate_equivalent_nodes(
      const PreparedSwapMcWorkload& workload) noexcept {
    std::size_t interpolation_nodes = 0;
    for (std::size_t step = 0; step < workload.steps(); ++step) {
      if (workload.interp_left()[step] != workload.interp_right()[step] &&
          (workload.interp_left()[step] < workload.active_inputs() ||
           workload.interp_right()[step] < workload.active_inputs())) {
        ++interpolation_nodes;
      }
    }
    return workload.active_inputs() + interpolation_nodes + workload.steps() +
           workload.payments() * 2 + 2;
  }

  std::size_t estimated_equivalent_nodes_ = 0;
};

}  // namespace rates
