#pragma once

#include <algorithm>
#include <cstddef>
#include <limits>
#include <vector>

#include "rates/xva/csa.hpp"
#include "rates/xva/default_weights.hpp"

namespace rates {

struct CsaExposurePathScratch {
  std::vector<double> collateral;
  std::vector<double> collateralized_mtm;
  std::vector<double> collateralized_coefficients;
  std::vector<double> collateral_adjoints;
  std::vector<std::size_t> observation_indices;
  std::vector<double> collateral_delta_to_observation;
  std::vector<bool> collateral_depends_on_previous;

  void resize(std::size_t size) {
    collateral.assign(size, 0.0);
    collateralized_mtm.assign(size, 0.0);
    collateralized_coefficients.assign(size, 0.0);
    collateral_adjoints.assign(size, 0.0);
    observation_indices.assign(size, no_observation());
    collateral_delta_to_observation.assign(size, 0.0);
    collateral_depends_on_previous.assign(size, false);
  }

  static constexpr std::size_t no_observation() noexcept {
    return std::numeric_limits<std::size_t>::max();
  }
};

inline bool csa_is_uncollateralized(const CsaTerms& terms) noexcept {
  return terms.mode == CollateralizationMode::Uncollateralized;
}

inline bool csa_counterparty_posts_allowed(
    const CsaTerms& terms) noexcept {
  return terms.margin_call_convention != MarginCallConvention::OwnPostsOnly;
}

inline bool csa_own_posts_allowed(const CsaTerms& terms) noexcept {
  return terms.margin_call_convention !=
         MarginCallConvention::CounterpartyPostsOnly;
}

inline double csa_counterparty_independent_amount(
    const CsaTerms& terms) noexcept {
  if (terms.mode !=
          CollateralizationMode::VariationMarginWithIndependentAmount ||
      !csa_counterparty_posts_allowed(terms)) {
    return 0.0;
  }
  return terms.counterparty_independent_amount;
}

inline double csa_own_independent_amount(const CsaTerms& terms) noexcept {
  if (terms.mode !=
          CollateralizationMode::VariationMarginWithIndependentAmount ||
      !csa_own_posts_allowed(terms)) {
    return 0.0;
  }
  return terms.own_independent_amount;
}

inline double csa_independent_collateral(const CsaTerms& terms) noexcept {
  return csa_counterparty_independent_amount(terms) -
         csa_own_independent_amount(terms);
}

inline std::size_t csa_margin_observation_index(
    const std::vector<double>& exposure_times,
    std::size_t exposure_index,
    double margin_period_of_risk_years) {
  const double cutoff =
      exposure_times[exposure_index] - margin_period_of_risk_years;
  const auto end = std::upper_bound(exposure_times.begin(),
                                    exposure_times.end(), cutoff + 1.0e-14);
  if (end == exposure_times.begin()) {
    return CsaExposurePathScratch::no_observation();
  }
  return static_cast<std::size_t>((end - exposure_times.begin()) - 1);
}

inline double csa_collateral_target(
    const CsaTerms& terms,
    double margin_value,
    double previous_collateral,
    double* delta_to_margin_value,
    bool* depends_on_previous) {
  *delta_to_margin_value = 0.0;
  *depends_on_previous = false;

  if (csa_counterparty_posts_allowed(terms) &&
      margin_value >
          terms.counterparty_threshold +
              terms.counterparty_min_transfer_amount) {
    *delta_to_margin_value = 1.0;
    return margin_value - terms.counterparty_threshold +
           csa_counterparty_independent_amount(terms);
  }
  if (csa_own_posts_allowed(terms) &&
      margin_value < -terms.own_threshold -
                         terms.own_min_transfer_amount) {
    *delta_to_margin_value = 1.0;
    return margin_value + terms.own_threshold -
           csa_own_independent_amount(terms);
  }

  *depends_on_previous = true;
  return previous_collateral;
}

inline void apply_csa_exposure_path(
    const CsaTerms& terms,
    const std::vector<double>& exposure_times,
    const std::vector<double>& raw_net_mtm,
    const XvaDefaultWeights& default_weights,
    double counterparty_lgd,
    double own_lgd,
    std::vector<double>& epe_sum,
    std::vector<double>& ene_sum,
    double& path_objective,
    std::vector<double>& raw_net_mtm_coefficients,
    CsaExposurePathScratch& scratch) {
  const std::size_t exposures = exposure_times.size();
  raw_net_mtm_coefficients.assign(exposures, 0.0);

  if (csa_is_uncollateralized(terms)) {
    for (std::size_t exposure = 0; exposure < exposures; ++exposure) {
      const double mtm = raw_net_mtm[exposure];
      epe_sum[exposure] += std::max(mtm, 0.0);
      ene_sum[exposure] += std::max(-mtm, 0.0);
      if (mtm > 0.0) {
        const double coeff =
            counterparty_lgd * default_weights.cva_default_weights[exposure];
        path_objective += coeff * mtm;
        raw_net_mtm_coefficients[exposure] = coeff;
      } else if (mtm < 0.0) {
        const double coeff =
            own_lgd * default_weights.dva_default_weights[exposure];
        path_objective += coeff * mtm;
        raw_net_mtm_coefficients[exposure] = coeff;
      }
    }
    return;
  }

  scratch.resize(exposures);
  double previous_collateral = csa_independent_collateral(terms);
  for (std::size_t exposure = 0; exposure < exposures; ++exposure) {
    const std::size_t observation = csa_margin_observation_index(
        exposure_times, exposure, terms.margin_period_of_risk_years);
    scratch.observation_indices[exposure] = observation;
    if (observation == CsaExposurePathScratch::no_observation()) {
      scratch.collateral[exposure] = csa_independent_collateral(terms);
    } else {
      double delta = 0.0;
      bool depends_on_previous = false;
      scratch.collateral[exposure] = csa_collateral_target(
          terms, raw_net_mtm[observation], previous_collateral, &delta,
          &depends_on_previous);
      scratch.collateral_delta_to_observation[exposure] = delta;
      scratch.collateral_depends_on_previous[exposure] =
          depends_on_previous;
    }
    scratch.collateralized_mtm[exposure] =
        raw_net_mtm[exposure] - scratch.collateral[exposure];
    previous_collateral = scratch.collateral[exposure];
  }

  for (std::size_t exposure = 0; exposure < exposures; ++exposure) {
    const double mtm = scratch.collateralized_mtm[exposure];
    epe_sum[exposure] += std::max(mtm, 0.0);
    ene_sum[exposure] += std::max(-mtm, 0.0);
    if (mtm > 0.0) {
      scratch.collateralized_coefficients[exposure] =
          counterparty_lgd * default_weights.cva_default_weights[exposure];
    } else if (mtm < 0.0) {
      scratch.collateralized_coefficients[exposure] =
          own_lgd * default_weights.dva_default_weights[exposure];
    }
    path_objective +=
        scratch.collateralized_coefficients[exposure] * mtm;
  }

  for (std::size_t index = exposures; index > 0; --index) {
    const std::size_t exposure = index - 1;
    const double mtm_coeff = scratch.collateralized_coefficients[exposure];
    raw_net_mtm_coefficients[exposure] += mtm_coeff;
    scratch.collateral_adjoints[exposure] -= mtm_coeff;

    const double collateral_adjoint = scratch.collateral_adjoints[exposure];
    if (collateral_adjoint == 0.0) {
      continue;
    }
    const std::size_t observation = scratch.observation_indices[exposure];
    if (observation != CsaExposurePathScratch::no_observation()) {
      raw_net_mtm_coefficients[observation] +=
          collateral_adjoint *
          scratch.collateral_delta_to_observation[exposure];
    }
    if (scratch.collateral_depends_on_previous[exposure] && exposure > 0) {
      scratch.collateral_adjoints[exposure - 1] += collateral_adjoint;
    }
  }
}

}  // namespace rates
