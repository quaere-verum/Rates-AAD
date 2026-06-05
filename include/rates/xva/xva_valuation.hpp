#pragma once

#include <cstddef>
#include <stdexcept>
#include <vector>

#include "rates/xva/credit_spread_risk.hpp"
#include "rates/xva/default_weights.hpp"
#include "rates/xva/xva_result.hpp"

namespace rates {

inline XvaResult value_xva_profile(
    const XvaConfig& config,
    const std::vector<double>& epe_profile,
    const std::vector<double>& ene_profile,
    const std::vector<double>& exposure_gradient_cva_minus_dva = {}) {
  if (epe_profile.size() != config.exposure_times.size() ||
      ene_profile.size() != config.exposure_times.size()) {
    throw std::invalid_argument("xVA profile size mismatch");
  }
  const XvaDefaultWeights weights = make_xva_default_weights(config);
  XvaResult result;
  result.epe_profile = epe_profile;
  result.ene_profile = ene_profile;
  result.gradients = exposure_gradient_cva_minus_dva;
  const double lgd_c = 1.0 - config.counterparty.recovery;
  const double lgd_o = 1.0 - config.own.recovery;
  for (std::size_t i = 0; i < config.exposure_times.size(); ++i) {
    if (epe_profile[i] < -1.0e-14 || ene_profile[i] < -1.0e-14) {
      throw std::invalid_argument("xVA EPE/ENE profiles must be non-negative");
    }
    result.cva += lgd_c * weights.cva_default_weights[i] * epe_profile[i];
    result.dva += lgd_o * weights.dva_default_weights[i] * ene_profile[i];
  }
  result.cva_minus_dva = result.cva - result.dva;
  return result;
}

inline XvaResult value_xva_profile_flat_credit(
    const std::vector<double>& exposure_times,
    const std::vector<double>& epe_profile,
    const std::vector<double>& ene_profile,
    double counterparty_spread,
    double own_spread,
    double counterparty_recovery,
    double own_recovery,
    XvaMode mode = XvaMode::BilateralFirstToDefault,
    const std::vector<double>& exposure_gradient_cva_minus_dva = {}) {
  const FlatHazardCreditCurve counterparty =
      flat_hazard_from_spread(counterparty_spread, counterparty_recovery);
  const FlatHazardCreditCurve own =
      flat_hazard_from_spread(own_spread, own_recovery);
  const XvaConfig config{
      exposure_times, piecewise_from_flat_hazard(counterparty),
      piecewise_from_flat_hazard(own), mode, {}};
  XvaResult result =
      value_xva_profile(config, epe_profile, ene_profile,
                        exposure_gradient_cva_minus_dva);
  result.credit_spread_gradients = flat_credit_spread_gradients(
      exposure_times, epe_profile, ene_profile, counterparty_spread,
      own_spread, counterparty_recovery, own_recovery, mode);
  return result;
}

inline XvaResult value_xva_profile_credit_spread_curve(
    const std::vector<double>& exposure_times,
    const std::vector<double>& epe_profile,
    const std::vector<double>& ene_profile,
    const CreditSpreadCurveInputs& credit,
    XvaMode mode = XvaMode::BilateralFirstToDefault,
    const std::vector<double>& exposure_gradient_cva_minus_dva = {},
    double bump_size = 1.0e-6) {
  XvaResult result = value_xva_profile(
      xva_config_from_credit_spread_curve(exposure_times, credit, mode),
      epe_profile, ene_profile, exposure_gradient_cva_minus_dva);
  result.credit_spread_pillar_gradients =
      credit_spread_pillar_gradients_fd(exposure_times, epe_profile,
                                        ene_profile, credit, mode, bump_size);
  return result;
}

}  // namespace rates
