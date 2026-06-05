#pragma once

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

#include "rates/curves/curve.hpp"
#include "rates/models/short_rate_model.hpp"

namespace rates {

template <class Curve>
typename Curve::scalar_type forward_rate(const Curve& curve,
                                         double start,
                                         double end) {
  if (!(end > start) || start < 0.0) {
    throw std::invalid_argument("forward rate period is invalid");
  }
  return (curve.discount(start) / curve.discount(end) - 1.0) /
         (end - start);
}

template <class Curve>
void path_discount_factors_into(const Curve& curve,
                                const ShortRateModel& model,
                                double maturity,
                                const std::vector<double>& normals,
                                const std::vector<double>& observation_times,
                                std::vector<typename Curve::scalar_type>& dfs) {
  using std::exp;
  using Scalar = typename Curve::scalar_type;

  const std::size_t steps = model.step_count(maturity);
  if (normals.size() < steps) {
    throw std::invalid_argument("not enough normal variates for short-rate path");
  }

  const double dt = maturity / static_cast<double>(steps);
  const double phi = std::exp(-model.mean_reversion * dt);
  const double shock_scale = model.sigma * std::sqrt(dt);

  if (dfs.size() != observation_times.size()) {
    dfs.resize(observation_times.size());
  }

  Scalar log_df(0.0);
  double factor = 0.0;
  std::size_t observation = 0;

  for (std::size_t step = 0; step < steps; ++step) {
    factor = phi * factor + shock_scale * normals[step];
    const double t_mid = (static_cast<double>(step) + 0.5) * dt;
    const Scalar short_rate = curve.zero_rate(t_mid) + factor;
    log_df = log_df - short_rate * dt;

    const double t_end = static_cast<double>(step + 1) * dt;
    while (observation < observation_times.size() &&
           t_end + 1.0e-12 >= observation_times[observation]) {
      dfs[observation] = exp(log_df);
      ++observation;
    }
  }

  if (observation != observation_times.size()) {
    throw std::runtime_error("short-rate grid did not produce all requested discount factors");
  }
}

template <class Curve>
std::vector<typename Curve::scalar_type> path_discount_factors(
    const Curve& curve,
    const ShortRateModel& model,
    double maturity,
    const std::vector<double>& normals,
    const std::vector<double>& observation_times) {
  std::vector<typename Curve::scalar_type> dfs(observation_times.size());
  path_discount_factors_into(curve, model, maturity, normals, observation_times, dfs);
  return dfs;
}

}  // namespace rates
