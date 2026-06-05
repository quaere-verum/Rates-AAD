#pragma once

#include <cstddef>
#include <stdexcept>
#include <vector>

#include "rates/curves/curve.hpp"
#include "rates/curves/quote_curve.hpp"

namespace rates {

struct IborSwapQuoteInputs {
  std::vector<double> maturities;
  std::vector<double> fixed_rates;
  double tenor_years = 0.5;
};

inline void validate_ibor_swap_quote_inputs(
    const IborSwapQuoteInputs& inputs) {
  if (!(inputs.tenor_years > 0.0)) {
    throw std::invalid_argument("IBOR quote tenor must be positive");
  }
  validate_par_swap_quote_curve(
      ParSwapQuoteCurveDefinition{inputs.maturities, inputs.fixed_rates});
}

inline CurveDefinition bootstrap_ibor_projection_curve(
    const IborSwapQuoteInputs& inputs) {
  validate_ibor_swap_quote_inputs(inputs);
  CurveDefinition curve;
  curve.times = inputs.maturities;
  curve.zero_rates = inputs.fixed_rates;
  validate_curve_definition(curve);
  return curve;
}

inline std::vector<double> ibor_projection_quote_jacobian_identity(
    const IborSwapQuoteInputs& inputs) {
  validate_ibor_swap_quote_inputs(inputs);
  const std::size_t n = inputs.fixed_rates.size();
  std::vector<double> jacobian(n * n, 0.0);
  for (std::size_t i = 0; i < n; ++i) {
    jacobian[i * n + i] = 1.0;
  }
  return jacobian;
}

}  // namespace rates
