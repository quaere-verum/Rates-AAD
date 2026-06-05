#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include "rates/curves/curve.hpp"
#include "rates/curves/risk_scatter.hpp"
#include "rates/models/short_rate_model.hpp"
#include "rates/topology/event_grid.hpp"

namespace rates {

struct SparsePathTimeGrid {
  std::vector<double> times;

  std::size_t intervals() const noexcept {
    return times.empty() ? 0 : times.size() - 1;
  }

  std::size_t sobol_dimension() const noexcept {
    return 2 * intervals();
  }
};

struct SparsePathPointData {
  std::uint32_t left = 0;
  std::uint32_t right = 0;
  double w_left = 1.0;
  double w_right = 0.0;
  double log_discount = 0.0;
};

struct SparsePathIntervalData {
  double dt = 0.0;
  double phi = 1.0;
  double beta = 0.0;
  double eta_z1 = 0.0;
  double integral_z1 = 0.0;
  double integral_z2 = 0.0;
  double deterministic_log_df_increment = 0.0;
};

struct SparsePathData {
  SparsePathTimeGrid grid;
  std::vector<SparsePathPointData> points;
  std::vector<SparsePathIntervalData> intervals;
  std::size_t active_inputs = 0;
};

namespace detail {

inline double interpolated_zero_rate(const CurveDefinition& curve,
                                     const CurveStepInterpolation& interp) {
  return (1.0 - interp.right_weight) * curve.zero_rates[interp.left] +
         interp.right_weight * curve.zero_rates[interp.right];
}

inline SparsePathPointData make_sparse_path_point_data(
    const CurveDefinition& curve,
    double t) {
  const CurveStepInterpolation interp = interpolation_for_time(curve, t);
  const double w_right = interp.right_weight;
  const double w_left = 1.0 - w_right;
  const double zero_rate = interpolated_zero_rate(curve, interp);
  return SparsePathPointData{
      interp.left, interp.right, w_left, w_right, -t * zero_rate};
}

inline SparsePathIntervalData make_sparse_path_interval_data(
    const ShortRateModel& model,
    double dt,
    double deterministic_log_df_increment) {
  if (!(dt > 0.0) || !std::isfinite(dt)) {
    throw std::invalid_argument("sparse path interval requires positive dt");
  }

  SparsePathIntervalData data;
  data.dt = dt;
  data.deterministic_log_df_increment = deterministic_log_df_increment;

  const double sigma = model.sigma;
  const double a = model.mean_reversion;
  if (std::abs(a) < 1.0e-10) {
    const double sqrt_dt = std::sqrt(dt);
    data.phi = 1.0;
    data.beta = dt;
    data.eta_z1 = sigma * sqrt_dt;
    data.integral_z1 = sigma * 0.5 * dt * sqrt_dt;
    data.integral_z2 = sigma * std::sqrt(dt * dt * dt / 12.0);
    return data;
  }

  const double phi = std::exp(-a * dt);
  const double one_minus_phi = 1.0 - phi;
  const double var_eta = sigma * sigma * (1.0 - phi * phi) / (2.0 * a);
  const double cov_eta_integral =
      sigma * sigma * one_minus_phi * one_minus_phi / (2.0 * a * a);
  const double var_integral =
      sigma * sigma / (a * a) *
      (dt - 2.0 * one_minus_phi / a +
       (1.0 - phi * phi) / (2.0 * a));

  data.phi = phi;
  data.beta = one_minus_phi / a;
  data.eta_z1 = std::sqrt(std::max(0.0, var_eta));
  if (data.eta_z1 > 0.0) {
    data.integral_z1 = cov_eta_integral / data.eta_z1;
  }
  const double conditional_var =
      var_integral - data.integral_z1 * data.integral_z1;
  data.integral_z2 = std::sqrt(std::max(0.0, conditional_var));
  return data;
}

}  // namespace detail

inline SparsePathTimeGrid make_sparse_path_time_grid(
    std::vector<double> requested_times) {
  requested_times.push_back(0.0);
  std::sort(requested_times.begin(), requested_times.end());
  requested_times.erase(
      std::unique(requested_times.begin(), requested_times.end(),
                  [](double lhs, double rhs) {
                    return std::fabs(lhs - rhs) <= 1.0e-12;
                  }),
      requested_times.end());
  if (requested_times.empty() || requested_times.front() != 0.0) {
    throw std::invalid_argument("sparse path grid must start at t=0");
  }
  for (double t : requested_times) {
    if (!(t >= 0.0) || !std::isfinite(t)) {
      throw std::invalid_argument("sparse path times must be finite and non-negative");
    }
  }
  return SparsePathTimeGrid{std::move(requested_times)};
}

inline std::uint32_t sparse_path_time_index(const SparsePathTimeGrid& grid,
                                            double t) {
  const auto it = std::lower_bound(grid.times.begin(), grid.times.end(),
                                   t - 1.0e-12);
  if (it == grid.times.end() || std::fabs(*it - t) > 1.0e-10) {
    throw std::invalid_argument("requested time missing from sparse path grid");
  }
  return detail::checked_u32(static_cast<std::size_t>(it - grid.times.begin()),
                             "sparse path time index exceeds uint32 range");
}

inline SparsePathData make_sparse_path_data(const CurveDefinition& curve,
                                            ShortRateModel model,
                                            std::size_t active_inputs,
                                            std::vector<double> requested_times) {
  validate_curve_definition(curve);
  SparsePathData data;
  data.grid = make_sparse_path_time_grid(std::move(requested_times));
  data.active_inputs = std::min(active_inputs, curve.zero_rates.size());
  data.points.reserve(data.grid.times.size());
  for (double t : data.grid.times) {
    data.points.push_back(detail::make_sparse_path_point_data(curve, t));
  }
  data.intervals.reserve(data.grid.intervals());
  for (std::size_t i = 1; i < data.grid.times.size(); ++i) {
    data.intervals.push_back(detail::make_sparse_path_interval_data(
        model, data.grid.times[i] - data.grid.times[i - 1],
        data.points[i].log_discount - data.points[i - 1].log_discount));
  }
  return data;
}

inline void sparse_path_forward_discount_factors(const SparsePathData& data,
                                                 const double* normals,
                                                 std::vector<double>& dfs) {
  if (dfs.size() != data.grid.times.size()) {
    dfs.assign(data.grid.times.size(), 0.0);
  }
  if (data.grid.times.empty()) {
    return;
  }
  dfs[0] = 1.0;
  double x = 0.0;
  double log_df = 0.0;
  for (std::size_t interval = 0; interval < data.intervals.size(); ++interval) {
    const SparsePathIntervalData& step = data.intervals[interval];
    const double z1 = normals[2 * interval];
    const double z2 = normals[2 * interval + 1];
    const double eta = step.eta_z1 * z1;
    const double integral_x =
        step.beta * x + step.integral_z1 * z1 + step.integral_z2 * z2;
    x = step.phi * x + eta;
    log_df += step.deterministic_log_df_increment - integral_x;
    dfs[interval + 1] = std::exp(log_df);
  }
}

inline void sparse_path_reverse_zero_rate_adjoints(
    const SparsePathData& data,
    const std::vector<double>& dfs,
    const std::vector<double>& df_adjoints,
    std::vector<double>& log_df_adjoints,
    std::vector<double>& gradient) {
  if (dfs.size() != data.grid.times.size() ||
      df_adjoints.size() != data.grid.times.size()) {
    throw std::invalid_argument("sparse reverse input size mismatch");
  }

  if (log_df_adjoints.size() != data.grid.times.size()) {
    log_df_adjoints.assign(data.grid.times.size(), 0.0);
  } else {
    std::fill(log_df_adjoints.begin(), log_df_adjoints.end(), 0.0);
  }

  if (gradient.size() != data.active_inputs) {
    gradient.assign(data.active_inputs, 0.0);
  } else {
    std::fill(gradient.begin(), gradient.end(), 0.0);
  }

  for (std::size_t i = 1; i < data.grid.times.size(); ++i) {
    log_df_adjoints[i] = df_adjoints[i] * dfs[i];
  }

  auto scatter_point = [&](std::size_t point, double coeff) {
    const SparsePathPointData& p = data.points[point];
    const double t = data.grid.times[point];
    if (p.left < data.active_inputs) {
      gradient[p.left] += coeff * (-t * p.w_left);
    }
    if (p.right != p.left && p.right < data.active_inputs) {
      gradient[p.right] += coeff * (-t * p.w_right);
    }
  };

  double carry = 0.0;
  for (std::size_t i = data.grid.times.size(); i > 1; --i) {
    const std::size_t point = i - 1;
    carry += log_df_adjoints[point];
    scatter_point(point, carry);
    scatter_point(point - 1, -carry);
  }
}

}  // namespace rates
