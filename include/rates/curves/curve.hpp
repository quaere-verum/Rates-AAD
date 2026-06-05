#pragma once

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

namespace rates {

struct CurveDefinition {
  std::vector<double> times;
  std::vector<double> zero_rates;
};

inline void validate_curve_definition(const CurveDefinition& curve) {
  if (curve.times.empty() || curve.times.size() != curve.zero_rates.size()) {
    throw std::invalid_argument("curve requires matching non-empty time and zero-rate vectors");
  }
  for (std::size_t i = 1; i < curve.times.size(); ++i) {
    if (!(curve.times[i] > curve.times[i - 1])) {
      throw std::invalid_argument("curve times must be strictly increasing");
    }
  }
}

template <class Scalar>
class ZeroCurve {
 public:
  using scalar_type = Scalar;

  ZeroCurve(std::vector<double> times, std::vector<Scalar> zero_rates)
      : times_(std::move(times)), zero_rates_(std::move(zero_rates)) {
    if (times_.empty() || times_.size() != zero_rates_.size()) {
      throw std::invalid_argument("curve requires matching non-empty time and zero-rate vectors");
    }
    for (std::size_t i = 1; i < times_.size(); ++i) {
      if (!(times_[i] > times_[i - 1])) {
        throw std::invalid_argument("curve times must be strictly increasing");
      }
    }
  }

  const std::vector<double>& times() const noexcept { return times_; }
  const std::vector<Scalar>& zero_rates() const noexcept { return zero_rates_; }
  std::size_t size() const noexcept { return zero_rates_.size(); }

  Scalar zero_rate(double t) const {
    if (t <= times_.front()) {
      return zero_rates_.front();
    }
    for (std::size_t i = 1; i < times_.size(); ++i) {
      if (t <= times_[i]) {
        const double t0 = times_[i - 1];
        const double t1 = times_[i];
        const double w = (t - t0) / (t1 - t0);
        return zero_rates_[i - 1] * (1.0 - w) + zero_rates_[i] * w;
      }
    }
    return zero_rates_.back();
  }

  Scalar discount(double t) const {
    using std::exp;
    return exp(-zero_rate(t) * t);
  }

 private:
  std::vector<double> times_;
  std::vector<Scalar> zero_rates_;
};

template <class Scalar>
class ZeroCurveView {
 public:
  using scalar_type = Scalar;

  ZeroCurveView(const std::vector<double>& times, const std::vector<Scalar>& zero_rates)
      : times_(times), zero_rates_(zero_rates) {
    if (times_.empty() || times_.size() != zero_rates_.size()) {
      throw std::invalid_argument("curve view requires matching non-empty time and zero-rate vectors");
    }
  }

  const std::vector<double>& times() const noexcept { return times_; }
  const std::vector<Scalar>& zero_rates() const noexcept { return zero_rates_; }
  std::size_t size() const noexcept { return zero_rates_.size(); }

  Scalar zero_rate(double t) const {
    if (t <= times_.front()) {
      return zero_rates_.front();
    }
    for (std::size_t i = 1; i < times_.size(); ++i) {
      if (t <= times_[i]) {
        const double t0 = times_[i - 1];
        const double t1 = times_[i];
        const double w = (t - t0) / (t1 - t0);
        return zero_rates_[i - 1] * (1.0 - w) + zero_rates_[i] * w;
      }
    }
    return zero_rates_.back();
  }

  Scalar discount(double t) const {
    using std::exp;
    return exp(-zero_rate(t) * t);
  }

 private:
  const std::vector<double>& times_;
  const std::vector<Scalar>& zero_rates_;
};

inline ZeroCurve<double> make_zero_curve(const CurveDefinition& definition) {
  validate_curve_definition(definition);
  return ZeroCurve<double>(definition.times, definition.zero_rates);
}

inline CurveDefinition make_flat_curve(double maturity, std::size_t nodes, double zero_rate) {
  if (nodes == 0) {
    throw std::invalid_argument("flat curve requires at least one node");
  }
  CurveDefinition curve;
  curve.times.reserve(nodes);
  curve.zero_rates.assign(nodes, zero_rate);
  for (std::size_t i = 0; i < nodes; ++i) {
    curve.times.push_back(maturity * static_cast<double>(i + 1) / static_cast<double>(nodes));
  }
  return curve;
}

inline CurveDefinition make_upward_curve(double maturity, std::size_t nodes,
                                         double short_rate, double long_rate) {
  if (nodes == 0) {
    throw std::invalid_argument("upward curve requires at least one node");
  }
  CurveDefinition curve;
  curve.times.reserve(nodes);
  curve.zero_rates.reserve(nodes);
  for (std::size_t i = 0; i < nodes; ++i) {
    const double x = nodes == 1 ? 0.0 : static_cast<double>(i) / static_cast<double>(nodes - 1);
    curve.times.push_back(maturity * static_cast<double>(i + 1) / static_cast<double>(nodes));
    curve.zero_rates.push_back(short_rate + (long_rate - short_rate) * x);
  }
  return curve;
}

}  // namespace rates
