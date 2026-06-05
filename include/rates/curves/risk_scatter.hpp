#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include "rates/curves/curve.hpp"
#include "rates/topology/event_grid.hpp"

namespace rates {

struct CurveStepData {
  std::vector<std::uint32_t> left;
  std::vector<std::uint32_t> right;
  std::vector<double> w_left;
  std::vector<double> w_right;
  std::vector<double> zero_rate;

  std::vector<std::uint8_t> scatter_count;
  std::vector<std::uint32_t> scatter_first_idx;
  std::vector<std::uint32_t> scatter_second_idx;
  std::vector<double> scatter_first_weight;
  std::vector<double> scatter_second_weight;
};

namespace detail {

struct CurveStepInterpolation {
  std::uint32_t left = 0;
  std::uint32_t right = 0;
  double right_weight = 0.0;
};

inline CurveStepInterpolation interpolation_for_time(const CurveDefinition& curve,
                                                     double t) {
  const std::vector<double>& times = curve.times;
  if (t <= times.front()) {
    return CurveStepInterpolation{0, 0, 0.0};
  }
  for (std::size_t i = 1; i < times.size(); ++i) {
    if (t <= times[i]) {
      const double w = (t - times[i - 1]) / (times[i] - times[i - 1]);
      return CurveStepInterpolation{
          checked_u32(i - 1, "curve node index exceeds uint32 range"),
          checked_u32(i, "curve node index exceeds uint32 range"), w};
    }
  }
  const std::uint32_t last =
      checked_u32(times.size() - 1, "curve node index exceeds uint32 range");
  return CurveStepInterpolation{last, last, 0.0};
}

}  // namespace detail

inline CurveStepData make_curve_step_data(const CurveDefinition& curve,
                                          std::size_t active_inputs,
                                          double dt,
                                          std::size_t steps) {
  validate_curve_definition(curve);
  detail::validate_time_grid(dt, steps);
  detail::checked_u32(curve.zero_rates.size(),
                      "curve node count exceeds uint32 range");

  const std::size_t active_count =
      std::min(active_inputs, curve.zero_rates.size());

  CurveStepData data;
  data.left.resize(steps);
  data.right.resize(steps);
  data.w_left.resize(steps);
  data.w_right.resize(steps);
  data.zero_rate.resize(steps);
  data.scatter_count.resize(steps);
  data.scatter_first_idx.resize(steps);
  data.scatter_second_idx.resize(steps);
  data.scatter_first_weight.resize(steps);
  data.scatter_second_weight.resize(steps);

  for (std::size_t step = 0; step < steps; ++step) {
    const double t_mid = (static_cast<double>(step) + 0.5) * dt;
    const detail::CurveStepInterpolation interp =
        detail::interpolation_for_time(curve, t_mid);

    data.left[step] = interp.left;
    data.right[step] = interp.right;
    data.w_right[step] = interp.right_weight;
    data.w_left[step] = 1.0 - interp.right_weight;
    data.zero_rate[step] =
        data.w_left[step] * curve.zero_rates[data.left[step]] +
        data.w_right[step] * curve.zero_rates[data.right[step]];

    if (interp.left == interp.right) {
      if (interp.left < active_count) {
        data.scatter_first_idx[step] = interp.left;
        data.scatter_first_weight[step] = 1.0;
        data.scatter_count[step] = 1;
      }
    } else {
      if (interp.left < active_count) {
        data.scatter_first_idx[step] = interp.left;
        data.scatter_first_weight[step] = data.w_left[step];
        data.scatter_count[step] = 1;
      }
      if (interp.right < active_count) {
        if (data.scatter_count[step] == 0) {
          data.scatter_first_idx[step] = interp.right;
          data.scatter_first_weight[step] = data.w_right[step];
          data.scatter_count[step] = 1;
        } else {
          data.scatter_second_idx[step] = interp.right;
          data.scatter_second_weight[step] = data.w_right[step];
          data.scatter_count[step] = 2;
        }
      }
    }
  }

  return data;
}

}  // namespace rates
