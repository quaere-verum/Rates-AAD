#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace rates {

struct FlatCreditSpreadInput {
  double spread = 0.0;
  double recovery = 0.0;
};

struct FlatHazardCreditCurve {
  double hazard_rate = 0.0;
  double recovery = 0.0;
};

struct CreditSpreadCurveInputs {
  std::vector<double> pillar_times;
  std::vector<double> counterparty_spreads;
  std::vector<double> own_spreads;
  double counterparty_recovery = 0.0;
  double own_recovery = 0.0;
};

struct PiecewiseFlatHazardCreditCurve {
  std::vector<double> times;
  std::vector<double> hazard_rates;
  double recovery = 0.0;
};

inline void validate_recovery(double recovery) {
  if (recovery < 0.0 || recovery >= 1.0) {
    throw std::invalid_argument("credit recovery must be in [0, 1)");
  }
}

inline FlatHazardCreditCurve flat_hazard_from_spread(double spread,
                                                     double recovery) {
  validate_recovery(recovery);
  if (spread < 0.0) {
    throw std::invalid_argument("credit spread must be non-negative");
  }
  return FlatHazardCreditCurve{spread / (1.0 - recovery), recovery};
}

inline FlatHazardCreditCurve flat_hazard_from_spread(
    const FlatCreditSpreadInput& input) {
  return flat_hazard_from_spread(input.spread, input.recovery);
}

inline PiecewiseFlatHazardCreditCurve piecewise_flat_hazard_from_spreads(
    const std::vector<double>& times,
    const std::vector<double>& spreads,
    double recovery) {
  validate_recovery(recovery);
  if (times.empty() || times.size() != spreads.size()) {
    throw std::invalid_argument("piecewise credit curve size mismatch");
  }
  PiecewiseFlatHazardCreditCurve curve;
  curve.times = times;
  curve.hazard_rates.resize(spreads.size());
  curve.recovery = recovery;
  double previous = 0.0;
  for (std::size_t i = 0; i < times.size(); ++i) {
    if (!(times[i] > previous)) {
      throw std::invalid_argument("piecewise credit times must increase");
    }
    if (spreads[i] < 0.0) {
      throw std::invalid_argument("credit spread must be non-negative");
    }
    curve.hazard_rates[i] = spreads[i] / (1.0 - recovery);
    previous = times[i];
  }
  return curve;
}

inline void validate_credit_spread_curve_inputs(
    const CreditSpreadCurveInputs& inputs) {
  if (inputs.pillar_times.empty() ||
      inputs.counterparty_spreads.size() != inputs.pillar_times.size() ||
      inputs.own_spreads.size() != inputs.pillar_times.size()) {
    throw std::invalid_argument("credit spread curve input size mismatch");
  }
  validate_recovery(inputs.counterparty_recovery);
  validate_recovery(inputs.own_recovery);
}

inline PiecewiseFlatHazardCreditCurve counterparty_hazard_curve_from_spreads(
    const CreditSpreadCurveInputs& inputs) {
  validate_credit_spread_curve_inputs(inputs);
  return piecewise_flat_hazard_from_spreads(
      inputs.pillar_times, inputs.counterparty_spreads,
      inputs.counterparty_recovery);
}

inline PiecewiseFlatHazardCreditCurve own_hazard_curve_from_spreads(
    const CreditSpreadCurveInputs& inputs) {
  validate_credit_spread_curve_inputs(inputs);
  return piecewise_flat_hazard_from_spreads(
      inputs.pillar_times, inputs.own_spreads, inputs.own_recovery);
}

inline PiecewiseFlatHazardCreditCurve piecewise_from_flat_hazard(
    const FlatHazardCreditCurve& flat) {
  validate_recovery(flat.recovery);
  if (flat.hazard_rate < 0.0) {
    throw std::invalid_argument("hazard rate must be non-negative");
  }
  return PiecewiseFlatHazardCreditCurve{
      std::vector<double>{1.0e100}, std::vector<double>{flat.hazard_rate},
      flat.recovery};
}

inline double hazard_rate_on_interval(
    const PiecewiseFlatHazardCreditCurve& curve,
    double t) {
  if (curve.times.empty() || curve.times.size() != curve.hazard_rates.size()) {
    throw std::invalid_argument("invalid piecewise credit curve");
  }
  const auto it = std::lower_bound(curve.times.begin(), curve.times.end(), t);
  const std::size_t index =
      it == curve.times.end()
          ? curve.hazard_rates.size() - 1
          : static_cast<std::size_t>(it - curve.times.begin());
  return curve.hazard_rates[index];
}

inline double integrated_hazard(
    const PiecewiseFlatHazardCreditCurve& curve,
    double t) {
  if (t <= 0.0) {
    return 0.0;
  }
  double total = 0.0;
  double previous = 0.0;
  for (std::size_t i = 0; i < curve.hazard_rates.size(); ++i) {
    const double end = curve.times[i];
    if (t <= previous) {
      break;
    }
    const double right = std::min(t, end);
    if (right > previous) {
      total += curve.hazard_rates[i] * (right - previous);
    }
    previous = end;
  }
  if (t > previous) {
    total += curve.hazard_rates.back() * (t - previous);
  }
  return total;
}

inline double survival(const PiecewiseFlatHazardCreditCurve& curve,
                       double t) {
  return std::exp(-integrated_hazard(curve, t));
}

}  // namespace rates
