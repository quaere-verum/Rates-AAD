#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

#include "rates/curves/curve.hpp"

namespace rates {

struct ParSwapQuoteCurveDefinition {
  std::vector<double> maturities;
  std::vector<double> par_rates;
};

inline void validate_par_swap_quote_curve(
    const ParSwapQuoteCurveDefinition& quotes) {
  if (quotes.maturities.empty() ||
      quotes.maturities.size() != quotes.par_rates.size()) {
    throw std::invalid_argument(
        "par swap quote curve requires matching non-empty maturities and rates");
  }
  for (std::size_t i = 0; i < quotes.maturities.size(); ++i) {
    if (quotes.maturities[i] <= 0.0 || quotes.par_rates[i] < 0.0) {
      throw std::invalid_argument("invalid par swap quote curve entry");
    }
    if (i != 0 && !(quotes.maturities[i] > quotes.maturities[i - 1])) {
      throw std::invalid_argument("par swap quote maturities must increase");
    }
  }
}

inline double discount_from_zero(double zero_rate, double maturity) noexcept {
  return std::exp(-zero_rate * maturity);
}

inline double zero_from_discount(double discount, double maturity) {
  if (discount <= 0.0 || maturity <= 0.0) {
    throw std::invalid_argument("invalid discount factor for zero conversion");
  }
  return -std::log(discount) / maturity;
}

inline double par_swap_rate_from_curve(const CurveDefinition& curve,
                                       std::size_t maturity_index) {
  validate_curve_definition(curve);
  if (maturity_index >= curve.times.size()) {
    throw std::out_of_range("par swap maturity index out of range");
  }

  double annuity = 0.0;
  double previous_time = 0.0;
  for (std::size_t i = 0; i <= maturity_index; ++i) {
    const double accrual = curve.times[i] - previous_time;
    annuity += accrual * discount_from_zero(curve.zero_rates[i], curve.times[i]);
    previous_time = curve.times[i];
  }
  const double maturity_discount =
      discount_from_zero(curve.zero_rates[maturity_index],
                         curve.times[maturity_index]);
  return (1.0 - maturity_discount) / annuity;
}

inline ParSwapQuoteCurveDefinition par_swap_quotes_from_zero_curve(
    const CurveDefinition& curve) {
  validate_curve_definition(curve);
  ParSwapQuoteCurveDefinition quotes;
  quotes.maturities = curve.times;
  quotes.par_rates.reserve(curve.times.size());
  for (std::size_t i = 0; i < curve.times.size(); ++i) {
    quotes.par_rates.push_back(par_swap_rate_from_curve(curve, i));
  }
  return quotes;
}

inline CurveDefinition bootstrap_zero_curve_from_par_swap_quotes(
    const ParSwapQuoteCurveDefinition& quotes) {
  validate_par_swap_quote_curve(quotes);

  CurveDefinition curve;
  curve.times = quotes.maturities;
  curve.zero_rates.resize(quotes.maturities.size());

  std::vector<double> discounts(quotes.maturities.size(), 0.0);
  double annuity_before_maturity = 0.0;
  double previous_time = 0.0;
  for (std::size_t i = 0; i < quotes.maturities.size(); ++i) {
    const double accrual = quotes.maturities[i] - previous_time;
    const double quote = quotes.par_rates[i];
    const double denominator = 1.0 + quote * accrual;
    const double numerator = 1.0 - quote * annuity_before_maturity;
    if (denominator <= 0.0 || numerator <= 0.0) {
      throw std::invalid_argument("par swap quotes imply non-positive discount");
    }
    discounts[i] = numerator / denominator;
    curve.zero_rates[i] = zero_from_discount(discounts[i], quotes.maturities[i]);
    annuity_before_maturity += accrual * discounts[i];
    previous_time = quotes.maturities[i];
  }
  return curve;
}

inline std::vector<double> zero_rate_quote_jacobian_fd(
    const ParSwapQuoteCurveDefinition& quotes,
    double bump_size = 1.0e-6) {
  validate_par_swap_quote_curve(quotes);
  if (bump_size <= 0.0) {
    throw std::invalid_argument("quote Jacobian bump must be positive");
  }

  const std::size_t n = quotes.par_rates.size();
  std::vector<double> jacobian(n * n, 0.0);
  for (std::size_t quote = 0; quote < n; ++quote) {
    ParSwapQuoteCurveDefinition up = quotes;
    ParSwapQuoteCurveDefinition down = quotes;
    up.par_rates[quote] += bump_size;
    down.par_rates[quote] =
        std::max(0.0, down.par_rates[quote] - bump_size);

    const CurveDefinition up_curve =
        bootstrap_zero_curve_from_par_swap_quotes(up);
    const CurveDefinition down_curve =
        bootstrap_zero_curve_from_par_swap_quotes(down);
    const double width = up.par_rates[quote] - down.par_rates[quote];
    for (std::size_t zero = 0; zero < n; ++zero) {
      jacobian[zero * n + quote] =
          (up_curve.zero_rates[zero] - down_curve.zero_rates[zero]) / width;
    }
  }
  return jacobian;
}

inline std::vector<double> map_zero_rate_gradients_to_quote_gradients(
    const std::vector<double>& zero_rate_gradients,
    const std::vector<double>& zero_rate_quote_jacobian,
    std::size_t quote_count) {
  if (quote_count == 0 ||
      zero_rate_quote_jacobian.size() % quote_count != 0) {
    throw std::invalid_argument("invalid zero-rate quote Jacobian dimensions");
  }

  const std::size_t zero_count =
      zero_rate_quote_jacobian.size() / quote_count;
  const std::size_t active_zero_count =
      std::min(zero_count, zero_rate_gradients.size());
  std::vector<double> quote_gradients(quote_count, 0.0);
  for (std::size_t zero = 0; zero < active_zero_count; ++zero) {
    for (std::size_t quote = 0; quote < quote_count; ++quote) {
      quote_gradients[quote] +=
          zero_rate_gradients[zero] *
          zero_rate_quote_jacobian[zero * quote_count + quote];
    }
  }
  return quote_gradients;
}

}  // namespace rates
