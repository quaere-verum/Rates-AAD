#pragma once

#include <cstdint>

#include "rates/curves/curve.hpp"

namespace rates {

enum class CurveId : std::uint32_t {
  Discount = 0,
  Projection3M = 1,
  Projection6M = 2,
};

struct MultiCurveDefinition {
  CurveDefinition discount_curve;
  CurveDefinition projection_curve_3m;
  CurveDefinition projection_curve_6m;
};

inline void validate_multi_curve_definition(
    const MultiCurveDefinition& curves) {
  validate_curve_definition(curves.discount_curve);
  validate_curve_definition(curves.projection_curve_3m);
  validate_curve_definition(curves.projection_curve_6m);
}

inline CurveDefinition make_single_curve_projection(
    const CurveDefinition& curve) {
  validate_curve_definition(curve);
  return curve;
}

inline MultiCurveDefinition make_single_curve_multi_curve(
    const CurveDefinition& curve) {
  validate_curve_definition(curve);
  return MultiCurveDefinition{curve, curve, curve};
}

inline constexpr const char* simplified_multi_curve_bootstrap_label()
    noexcept {
  return "simplified multi-curve quote bootstrap";
}

}  // namespace rates
