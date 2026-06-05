#pragma once

#include <stdexcept>
#include <vector>

#include "rates/curves/quote_curve.hpp"

namespace rates {

struct OisQuoteInputs {
  std::vector<double> maturities;
  std::vector<double> rates;
};

inline void validate_ois_quote_inputs(const OisQuoteInputs& inputs) {
  validate_par_swap_quote_curve(
      ParSwapQuoteCurveDefinition{inputs.maturities, inputs.rates});
}

inline CurveDefinition bootstrap_ois_curve(
    const OisQuoteInputs& inputs) {
  validate_ois_quote_inputs(inputs);
  return bootstrap_zero_curve_from_par_swap_quotes(
      ParSwapQuoteCurveDefinition{inputs.maturities, inputs.rates});
}

inline std::vector<double> ois_zero_rate_quote_jacobian_fd(
    const OisQuoteInputs& inputs,
    double bump_size = 1.0e-6) {
  validate_ois_quote_inputs(inputs);
  return zero_rate_quote_jacobian_fd(
      ParSwapQuoteCurveDefinition{inputs.maturities, inputs.rates},
      bump_size);
}

}  // namespace rates
