#pragma once

#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

#include "rates/xva/credit_curve.hpp"
#include "rates/xva/csa.hpp"

namespace rates {

enum class XvaMode {
  UnilateralCva,
  UnilateralDva,
  BilateralFirstToDefault,
};

struct XvaConfig {
  std::vector<double> exposure_times;
  PiecewiseFlatHazardCreditCurve counterparty;
  PiecewiseFlatHazardCreditCurve own;
  XvaMode mode = XvaMode::BilateralFirstToDefault;
  std::vector<CsaTerms> csa_by_netting_set;
};

inline XvaConfig xva_config_from_credit_spread_curve(
    const std::vector<double>& exposure_times,
    const CreditSpreadCurveInputs& credit,
    XvaMode mode = XvaMode::BilateralFirstToDefault) {
  return XvaConfig{exposure_times,
                   counterparty_hazard_curve_from_spreads(credit),
                   own_hazard_curve_from_spreads(credit),
                   mode,
                   {}};
}

inline void validate_csa_terms_for_netting_sets(const XvaConfig& config,
                                                std::size_t netting_sets) {
  const std::size_t csa_count = config.csa_by_netting_set.size();
  if (csa_count == 0 || csa_count == 1 || csa_count >= netting_sets) {
    return;
  }
  throw std::invalid_argument(
      "XvaConfig::csa_by_netting_set must be empty, size 1, or cover the "
      "netting set count; got " +
      std::to_string(csa_count) + " CSA terms for " +
      std::to_string(netting_sets) + " netting sets");
}

inline const CsaTerms& csa_terms_for_netting_set(const XvaConfig& config,
                                                std::size_t netting_set,
                                                std::size_t netting_sets) {
  validate_csa_terms_for_netting_sets(config, netting_sets);
  if (netting_set >= netting_sets) {
    throw std::out_of_range("CSA netting set index is out of range");
  }
  if (config.csa_by_netting_set.empty()) {
    static const CsaTerms uncollateralized = uncollateralized_csa_terms();
    return uncollateralized;
  }
  if (config.csa_by_netting_set.size() == 1) {
    return config.csa_by_netting_set.front();
  }
  if (netting_set >= config.csa_by_netting_set.size()) {
    throw std::out_of_range("CSA netting set index is out of range");
  }
  return config.csa_by_netting_set[netting_set];
}

}  // namespace rates
