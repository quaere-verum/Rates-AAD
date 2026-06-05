#pragma once

#include <cstddef>
#include <vector>

#include "rates/engines/compiled/fixed_topology_shape.hpp"
#include "rates/engines/workspaces/prepared_workload.hpp"
#include "util/simd.hpp"

namespace rates {
class FixedSwapAadWorkspace {
 public:
  FixedSwapAadWorkspace(const PreparedSwapMcWorkload& workload,
                        const PreparedSwapKernelShape&)
      : normals(workload.steps()),
        payment_dfs(workload.payments(), 0.0),
        gradient(workload.active_inputs(), 0.0) {}

  std::vector<double> normals;
  std::vector<double> payment_dfs;
  std::vector<double> gradient;
};

#if defined(RATES_AAD_ENABLE_AVX2)

class FixedSwapAadBatch4Workspace {
 public:
  FixedSwapAadBatch4Workspace(const PreparedSwapMcWorkload& workload,
                              const PreparedSwapKernelShape&)
      : normals(workload.steps() * 4, 0.0),
        payment_dfs(workload.payments()),
        pv(4, 0.0),
        gradient(workload.active_inputs() * 4, 0.0) {}

  std::size_t capacity_bytes() const noexcept {
    return normals.capacity() * sizeof(double) +
           payment_dfs.capacity() * sizeof(util::simd::Vec4d) +
           pv.capacity() * sizeof(double) +
           gradient.capacity() * sizeof(double);
  }

  std::vector<double> normals;
  std::vector<util::simd::Vec4d> payment_dfs;
  std::vector<double> pv;
  std::vector<double> gradient;
};

#else

class FixedSwapAadBatch4Workspace {
 public:
  FixedSwapAadBatch4Workspace(const PreparedSwapMcWorkload& workload,
                              const PreparedSwapKernelShape&)
      : normals(workload.steps() * 4, 0.0),
        payment_dfs(workload.payments(), 0.0),
        pv(4, 0.0),
        gradient(workload.active_inputs() * 4, 0.0) {}

  std::size_t capacity_bytes() const noexcept {
    return normals.capacity() * sizeof(double) +
           payment_dfs.capacity() * sizeof(double) +
           pv.capacity() * sizeof(double) +
           gradient.capacity() * sizeof(double);
  }

  std::vector<double> normals;
  std::vector<double> payment_dfs;
  std::vector<double> pv;
  std::vector<double> gradient;
};

#endif

}  // namespace rates
