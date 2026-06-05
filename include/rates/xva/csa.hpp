#pragma once

namespace rates {

enum class CollateralizationMode {
  Uncollateralized,
  VariationMargin,
  VariationMarginWithIndependentAmount
};

enum class MarginCallConvention {
  Symmetric,
  CounterpartyPostsOnly,
  OwnPostsOnly
};

struct CsaTerms {
  CollateralizationMode mode = CollateralizationMode::Uncollateralized;
  MarginCallConvention margin_call_convention =
      MarginCallConvention::Symmetric;

  double counterparty_threshold = 0.0;
  double own_threshold = 0.0;

  double counterparty_min_transfer_amount = 0.0;
  double own_min_transfer_amount = 0.0;

  double counterparty_independent_amount = 0.0;
  double own_independent_amount = 0.0;

  double margin_period_of_risk_years = 0.0;
  double margin_call_frequency_years = 0.0;

  double collateral_rate = 0.0;
  double collateral_spread = 0.0;

  bool rehypothecation_allowed = false;
};

inline CsaTerms uncollateralized_csa_terms() noexcept {
  return CsaTerms{};
}

inline const char* collateralization_mode_name(
    CollateralizationMode mode) noexcept {
  switch (mode) {
    case CollateralizationMode::Uncollateralized:
      return "Uncollateralized";
    case CollateralizationMode::VariationMargin:
      return "VariationMargin";
    case CollateralizationMode::VariationMarginWithIndependentAmount:
      return "VariationMarginWithIndependentAmount";
  }
  return "Unknown";
}

inline const char* margin_call_convention_name(
    MarginCallConvention convention) noexcept {
  switch (convention) {
    case MarginCallConvention::Symmetric:
      return "Symmetric";
    case MarginCallConvention::CounterpartyPostsOnly:
      return "CounterpartyPostsOnly";
    case MarginCallConvention::OwnPostsOnly:
      return "OwnPostsOnly";
  }
  return "Unknown";
}

}  // namespace rates
