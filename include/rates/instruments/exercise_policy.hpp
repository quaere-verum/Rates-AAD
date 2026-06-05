#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace rates {

enum class LsmBasis : std::uint8_t {
  Constant = 0,
  Intrinsic = 1,
};

struct FrozenExercisePolicy {
  LsmBasis basis = LsmBasis::Constant;
  std::vector<double> coefficients;
  std::size_t coefficients_per_exercise = 1;
  double boundary_tolerance = 1.0e-8;
};

inline std::size_t lsm_basis_size(LsmBasis basis) noexcept {
  switch (basis) {
    case LsmBasis::Constant:
      return 1;
    case LsmBasis::Intrinsic:
      return 2;
  }
  return 1;
}

inline double continuation_value(const FrozenExercisePolicy& policy,
                                 std::size_t exercise_index,
                                 double intrinsic) {
  const std::size_t required = lsm_basis_size(policy.basis);
  if (policy.coefficients_per_exercise < required) {
    throw std::invalid_argument("frozen policy coefficient stride is too small");
  }
  const std::size_t offset = exercise_index * policy.coefficients_per_exercise;
  if (offset + required > policy.coefficients.size()) {
    throw std::invalid_argument("frozen policy coefficient vector is too small");
  }
  const double* const c = policy.coefficients.data() + offset;
  switch (policy.basis) {
    case LsmBasis::Constant:
      return c[0];
    case LsmBasis::Intrinsic:
      return c[0] + c[1] * intrinsic;
  }
  return c[0];
}

}  // namespace rates
