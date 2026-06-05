#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

#include "rates/xva/default_weights.hpp"
#include "rates/xva/xva_config.hpp"
#include "rates/xva/xva_result.hpp"

namespace rates {

inline XvaCreditSpreadGradients flat_credit_spread_gradients(
    const std::vector<double>& exposure_times,
    const std::vector<double>& epe_profile,
    const std::vector<double>& ene_profile,
    double counterparty_spread,
    double own_spread,
    double counterparty_recovery,
    double own_recovery,
    XvaMode mode = XvaMode::BilateralFirstToDefault) {
  if (exposure_times.size() != epe_profile.size() ||
      exposure_times.size() != ene_profile.size()) {
    throw std::invalid_argument("xVA profile size mismatch");
  }
  if (counterparty_spread < 0.0 || own_spread < 0.0) {
    throw std::invalid_argument("credit spread must be non-negative");
  }
  validate_recovery(counterparty_recovery);
  validate_recovery(own_recovery);

  const double lgd_c = 1.0 - counterparty_recovery;
  const double lgd_o = 1.0 - own_recovery;
  const double lambda_c = counterparty_spread / lgd_c;
  const double lambda_o = own_spread / lgd_o;

  XvaCreditSpreadGradients gradients;
  double left = 0.0;
  for (std::size_t i = 0; i < exposure_times.size(); ++i) {
    const double right = exposure_times[i];
    if (!(right > left)) {
      throw std::invalid_argument("xVA exposure times must increase");
    }
    const double dt = right - left;

    if (mode == XvaMode::UnilateralCva) {
      if (lambda_c > 0.0 || counterparty_spread == 0.0) {
        const double survival_c = std::exp(-lambda_c * left);
        const double exp_c = std::exp(-lambda_c * dt);
        const double d_weight_d_lambda_c =
            (-left * survival_c) * (1.0 - exp_c) +
            survival_c * dt * exp_c;
        gradients.cva_counterparty_spread +=
            lgd_c * epe_profile[i] * d_weight_d_lambda_c / lgd_c;
      }
      left = right;
      continue;
    }
    if (mode == XvaMode::UnilateralDva) {
      if (lambda_o > 0.0 || own_spread == 0.0) {
        const double survival_o = std::exp(-lambda_o * left);
        const double exp_o = std::exp(-lambda_o * dt);
        const double d_weight_d_lambda_o =
            (-left * survival_o) * (1.0 - exp_o) +
            survival_o * dt * exp_o;
        gradients.dva_own_spread +=
            lgd_o * ene_profile[i] * d_weight_d_lambda_o / lgd_o;
      }
      left = right;
      continue;
    }

    const double lambda_sum = lambda_c + lambda_o;
    if (lambda_sum <= 0.0) {
      gradients.cva_counterparty_spread += epe_profile[i] * dt;
      gradients.dva_own_spread += ene_profile[i] * dt;
      left = right;
      continue;
    }

    const double joint_survival = std::exp(-lambda_sum * left);
    const double interval_survival = std::exp(-lambda_sum * dt);
    const double interval_default = 1.0 - interval_survival;
    const double d_survival_d_lambda = -left * joint_survival;
    const double d_default_d_lambda = dt * interval_survival;
    const double inv_sum = 1.0 / lambda_sum;
    const double inv_sum_sq = inv_sum * inv_sum;
    const double c_fraction = lambda_c * inv_sum;
    const double o_fraction = lambda_o * inv_sum;
    const double d_c_fraction_d_lambda_c = lambda_o * inv_sum_sq;
    const double d_c_fraction_d_lambda_o = -lambda_c * inv_sum_sq;
    const double d_o_fraction_d_lambda_c = -lambda_o * inv_sum_sq;
    const double d_o_fraction_d_lambda_o = lambda_c * inv_sum_sq;

    const double d_c_weight_d_lambda_c =
        d_survival_d_lambda * c_fraction * interval_default +
        joint_survival * d_c_fraction_d_lambda_c * interval_default +
        joint_survival * c_fraction * d_default_d_lambda;
    const double d_c_weight_d_lambda_o =
        d_survival_d_lambda * c_fraction * interval_default +
        joint_survival * d_c_fraction_d_lambda_o * interval_default +
        joint_survival * c_fraction * d_default_d_lambda;
    const double d_o_weight_d_lambda_c =
        d_survival_d_lambda * o_fraction * interval_default +
        joint_survival * d_o_fraction_d_lambda_c * interval_default +
        joint_survival * o_fraction * d_default_d_lambda;
    const double d_o_weight_d_lambda_o =
        d_survival_d_lambda * o_fraction * interval_default +
        joint_survival * d_o_fraction_d_lambda_o * interval_default +
        joint_survival * o_fraction * d_default_d_lambda;

    gradients.cva_counterparty_spread +=
        lgd_c * epe_profile[i] * d_c_weight_d_lambda_c / lgd_c;
    gradients.cva_own_spread +=
        lgd_c * epe_profile[i] * d_c_weight_d_lambda_o / lgd_o;
    gradients.dva_counterparty_spread +=
        lgd_o * ene_profile[i] * d_o_weight_d_lambda_c / lgd_c;
    gradients.dva_own_spread +=
        lgd_o * ene_profile[i] * d_o_weight_d_lambda_o / lgd_o;
    left = right;
  }

  gradients.cva_minus_dva_counterparty_spread =
      gradients.cva_counterparty_spread -
      gradients.dva_counterparty_spread;
  gradients.cva_minus_dva_own_spread =
      gradients.cva_own_spread - gradients.dva_own_spread;
  return gradients;
}

inline XvaResult value_xva_profile_for_credit_risk(
    const XvaConfig& config,
    const std::vector<double>& epe_profile,
    const std::vector<double>& ene_profile) {
  if (epe_profile.size() != config.exposure_times.size() ||
      ene_profile.size() != config.exposure_times.size()) {
    throw std::invalid_argument("xVA profile size mismatch");
  }
  const XvaDefaultWeights weights = make_xva_default_weights(config);
  XvaResult result;
  result.epe_profile = epe_profile;
  result.ene_profile = ene_profile;
  const double lgd_c = 1.0 - config.counterparty.recovery;
  const double lgd_o = 1.0 - config.own.recovery;
  for (std::size_t i = 0; i < config.exposure_times.size(); ++i) {
    result.cva += lgd_c * weights.cva_default_weights[i] * epe_profile[i];
    result.dva += lgd_o * weights.dva_default_weights[i] * ene_profile[i];
  }
  result.cva_minus_dva = result.cva - result.dva;
  return result;
}

inline XvaCreditSpreadPillarGradients credit_spread_pillar_gradients_fd(
    const std::vector<double>& exposure_times,
    const std::vector<double>& epe_profile,
    const std::vector<double>& ene_profile,
    const CreditSpreadCurveInputs& credit,
    XvaMode mode = XvaMode::BilateralFirstToDefault,
    double bump_size = 1.0e-6) {
  validate_credit_spread_curve_inputs(credit);
  if (!(bump_size > 0.0)) {
    throw std::invalid_argument("credit spread bump must be positive");
  }

  XvaCreditSpreadPillarGradients gradients;
  gradients.pillar_times = credit.pillar_times;
  const std::size_t pillars = credit.pillar_times.size();
  gradients.cva_counterparty_spreads.assign(pillars, 0.0);
  gradients.dva_own_spreads.assign(pillars, 0.0);
  gradients.cva_minus_dva_counterparty_spreads.assign(pillars, 0.0);
  gradients.cva_minus_dva_own_spreads.assign(pillars, 0.0);

  const auto value = [&](const CreditSpreadCurveInputs& inputs) {
    return value_xva_profile_for_credit_risk(
        xva_config_from_credit_spread_curve(exposure_times, inputs, mode),
        epe_profile, ene_profile);
  };

  for (std::size_t pillar = 0; pillar < pillars; ++pillar) {
    CreditSpreadCurveInputs up = credit;
    CreditSpreadCurveInputs down = credit;
    up.counterparty_spreads[pillar] += bump_size;
    down.counterparty_spreads[pillar] =
        std::max(0.0, down.counterparty_spreads[pillar] - bump_size);
    const XvaResult c_up = value(up);
    const XvaResult c_down = value(down);
    const double c_denominator =
        up.counterparty_spreads[pillar] - down.counterparty_spreads[pillar];
    gradients.cva_counterparty_spreads[pillar] =
        (c_up.cva - c_down.cva) / c_denominator;
    gradients.cva_minus_dva_counterparty_spreads[pillar] =
        (c_up.cva_minus_dva - c_down.cva_minus_dva) / c_denominator;

    up = credit;
    down = credit;
    up.own_spreads[pillar] += bump_size;
    down.own_spreads[pillar] =
        std::max(0.0, down.own_spreads[pillar] - bump_size);
    const XvaResult o_up = value(up);
    const XvaResult o_down = value(down);
    const double o_denominator =
        up.own_spreads[pillar] - down.own_spreads[pillar];
    gradients.dva_own_spreads[pillar] =
        (o_up.dva - o_down.dva) / o_denominator;
    gradients.cva_minus_dva_own_spreads[pillar] =
        (o_up.cva_minus_dva - o_down.cva_minus_dva) / o_denominator;
  }

  return gradients;
}

}  // namespace rates
