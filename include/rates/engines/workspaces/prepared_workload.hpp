#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

#include "aad/active.hpp"
#include "execution/workload_shape.hpp"
#include "rates/curves/curve.hpp"
#include "rates/instruments/swap.hpp"
#include "rates/models/short_rate_model.hpp"

namespace rates {

struct CurveInterpolation {
  std::size_t left = 0;
  std::size_t right = 0;
  double right_weight = 0.0;
};

struct ActiveCurveScatter {
  std::size_t first = 0;
  std::size_t second = 0;
  double first_weight = 0.0;
  double second_weight = 0.0;
  std::size_t count = 0;
};

class PreparedSwapMcWorkload {
 public:
  PreparedSwapMcWorkload(CurveDefinition curve_definition,
                         FixedFloatSwap swap,
                         ShortRateModel model,
                         std::size_t active_inputs,
                         std::size_t min_tape_node_capacity = 0)
      : curve_(std::move(curve_definition)),
        swap_(swap),
        model_(model),
        schedule_(make_swap_schedule(swap)),
        active_inputs_(std::min(active_inputs, curve_.zero_rates.size())),
        steps_(model_.step_count(swap_.maturity)),
        dt_(swap_.maturity / static_cast<double>(steps_)),
        phi_(std::exp(-model_.mean_reversion * dt_)),
        shock_scale_(model_.sigma * std::sqrt(dt_)) {
    validate_curve_definition(curve_);
    precompute_step_interpolation();
    precompute_active_scatter();
    precompute_payment_steps();
    precompute_payment_runs();
    precompute_coupon_amounts();
    precompute_payment_df_adjoints();
    tape_node_capacity_ =
        std::max(estimate_tape_node_capacity(), min_tape_node_capacity);
    shape_ = execution::WorkloadShape{
        steps_, payments(), active_inputs_, curve_nodes() - active_inputs_, tape_node_capacity_};
  }

  const CurveDefinition& curve() const noexcept { return curve_; }
  const FixedFloatSwap& swap() const noexcept { return swap_; }
  const ShortRateModel& model() const noexcept { return model_; }
  const SwapSchedule& schedule() const noexcept { return schedule_; }
  const std::vector<CurveInterpolation>& step_interpolation() const noexcept {
    return step_interpolation_;
  }
  const std::vector<std::size_t>& interp_left() const noexcept {
    return interp_left_;
  }
  const std::vector<std::size_t>& interp_right() const noexcept {
    return interp_right_;
  }
  const std::vector<double>& interp_w_left() const noexcept {
    return interp_w_left_;
  }
  const std::vector<double>& interp_w_right() const noexcept {
    return interp_w_right_;
  }
  const std::vector<double>& step_zero_rates() const noexcept {
    return step_zero_rates_;
  }
  const std::vector<ActiveCurveScatter>& active_step_scatter() const noexcept {
    return active_step_scatter_;
  }
  const std::vector<std::size_t>& scatter_count() const noexcept {
    return scatter_count_;
  }
  const std::vector<std::size_t>& scatter_first_idx() const noexcept {
    return scatter_first_idx_;
  }
  const std::vector<std::size_t>& scatter_second_idx() const noexcept {
    return scatter_second_idx_;
  }
  const std::vector<double>& scatter_first_weight() const noexcept {
    return scatter_first_weight_;
  }
  const std::vector<double>& scatter_second_weight() const noexcept {
    return scatter_second_weight_;
  }

  std::size_t active_inputs() const noexcept { return active_inputs_; }
  std::size_t curve_nodes() const noexcept { return curve_.zero_rates.size(); }
  std::size_t steps() const noexcept { return steps_; }
  std::size_t payments() const noexcept { return schedule_.payment_times.size(); }
  std::size_t tape_node_capacity() const noexcept { return tape_node_capacity_; }
  double dt() const noexcept { return dt_; }
  double phi() const noexcept { return phi_; }
  double shock_scale() const noexcept { return shock_scale_; }
  const std::vector<std::size_t>& payment_step_indices() const noexcept {
    return payment_step_indices_;
  }
  const std::vector<std::size_t>& payment_run_start() const noexcept {
    return payment_run_start_;
  }
  const std::vector<std::size_t>& payment_run_count() const noexcept {
    return payment_run_count_;
  }
  const std::vector<double>& coupon_amounts() const noexcept {
    return coupon_amounts_;
  }
  const std::vector<double>& payment_df_adjoints() const noexcept {
    return payment_df_adjoints_;
  }
  const execution::WorkloadShape& shape() const noexcept { return shape_; }

 private:
  CurveInterpolation interpolation_for(double t) const {
    const std::vector<double>& times = curve_.times;
    if (t <= times.front()) {
      return CurveInterpolation{0, 0, 0.0};
    }
    for (std::size_t i = 1; i < times.size(); ++i) {
      if (t <= times[i]) {
        const double w = (t - times[i - 1]) / (times[i] - times[i - 1]);
        return CurveInterpolation{i - 1, i, w};
      }
    }
    const std::size_t last = times.size() - 1;
    return CurveInterpolation{last, last, 0.0};
  }

  void precompute_step_interpolation() {
    step_interpolation_.resize(steps_);
    interp_left_.resize(steps_);
    interp_right_.resize(steps_);
    interp_w_left_.resize(steps_);
    interp_w_right_.resize(steps_);
    step_zero_rates_.resize(steps_);
    for (std::size_t step = 0; step < steps_; ++step) {
      const double t_mid = (static_cast<double>(step) + 0.5) * dt_;
      const CurveInterpolation interpolation = interpolation_for(t_mid);
      step_interpolation_[step] = interpolation;
      interp_left_[step] = interpolation.left;
      interp_right_[step] = interpolation.right;
      interp_w_right_[step] = interpolation.right_weight;
      interp_w_left_[step] = 1.0 - interpolation.right_weight;
      step_zero_rates_[step] =
          interp_w_left_[step] * curve_.zero_rates[interp_left_[step]] +
          interp_w_right_[step] * curve_.zero_rates[interp_right_[step]];
    }
  }

  void precompute_active_scatter() {
    active_step_scatter_.resize(steps_);
    scatter_count_.resize(steps_);
    scatter_first_idx_.resize(steps_);
    scatter_second_idx_.resize(steps_);
    scatter_first_weight_.resize(steps_);
    scatter_second_weight_.resize(steps_);
    for (std::size_t step = 0; step < steps_; ++step) {
      const CurveInterpolation& interpolation = step_interpolation_[step];
      ActiveCurveScatter scatter;
      if (interpolation.left == interpolation.right) {
        if (interpolation.left < active_inputs_) {
          scatter.first = interpolation.left;
          scatter.first_weight = 1.0;
          scatter.count = 1;
        }
      } else {
        if (interpolation.left < active_inputs_) {
          scatter.first = interpolation.left;
          scatter.first_weight = 1.0 - interpolation.right_weight;
          scatter.count = 1;
        }
        if (interpolation.right < active_inputs_) {
          if (scatter.count == 0) {
            scatter.first = interpolation.right;
            scatter.first_weight = interpolation.right_weight;
            scatter.count = 1;
          } else {
            scatter.second = interpolation.right;
            scatter.second_weight = interpolation.right_weight;
            scatter.count = 2;
          }
        }
      }
      active_step_scatter_[step] = scatter;
      scatter_count_[step] = scatter.count;
      scatter_first_idx_[step] = scatter.first;
      scatter_second_idx_[step] = scatter.second;
      scatter_first_weight_[step] = scatter.first_weight;
      scatter_second_weight_[step] = scatter.second_weight;
    }
  }

  void precompute_payment_steps() {
    payment_step_indices_.resize(payments());
    for (std::size_t i = 0; i < payments(); ++i) {
      std::size_t step = static_cast<std::size_t>(
          std::ceil(schedule_.payment_times[i] / dt_ - 1.0e-12));
      if (step == 0) {
        step = 1;
      }
      payment_step_indices_[i] = std::min(step - 1, steps_ - 1);
    }
  }

  void precompute_payment_runs() {
    payment_run_start_.assign(steps_, 0);
    payment_run_count_.assign(steps_, 0);
    for (std::size_t payment = 0; payment < payments(); ++payment) {
      ++payment_run_count_[payment_step_indices_[payment]];
    }
    std::size_t start = 0;
    for (std::size_t step = 0; step < steps_; ++step) {
      payment_run_start_[step] = start;
      start += payment_run_count_[step];
    }
  }

  void precompute_coupon_amounts() {
    coupon_amounts_.resize(payments());
    for (std::size_t payment = 0; payment < payments(); ++payment) {
      coupon_amounts_[payment] =
          swap_.notional * swap_.fixed_rate * schedule_.accruals[payment];
    }
  }

  void precompute_payment_df_adjoints() {
    payment_df_adjoints_ = coupon_amounts_;
    const double sign = swap_.receive_float ? -1.0 : 1.0;
    for (double& adjoint : payment_df_adjoints_) {
      adjoint *= sign;
    }
    if (!payment_df_adjoints_.empty()) {
      payment_df_adjoints_.back() += sign * swap_.notional;
    }
  }

  std::size_t estimate_tape_node_capacity() const noexcept {
    return active_inputs_ + steps_ * 2 + payments() * 2 + 8;
  }

  CurveDefinition curve_;
  FixedFloatSwap swap_;
  ShortRateModel model_;
  SwapSchedule schedule_;
  std::size_t active_inputs_ = 0;
  std::size_t steps_ = 0;
  double dt_ = 0.0;
  double phi_ = 0.0;
  double shock_scale_ = 0.0;
  std::vector<CurveInterpolation> step_interpolation_;
  std::vector<std::size_t> interp_left_;
  std::vector<std::size_t> interp_right_;
  std::vector<double> interp_w_left_;
  std::vector<double> interp_w_right_;
  std::vector<double> step_zero_rates_;
  std::vector<ActiveCurveScatter> active_step_scatter_;
  std::vector<std::size_t> scatter_count_;
  std::vector<std::size_t> scatter_first_idx_;
  std::vector<std::size_t> scatter_second_idx_;
  std::vector<double> scatter_first_weight_;
  std::vector<double> scatter_second_weight_;
  std::vector<std::size_t> payment_step_indices_;
  std::vector<std::size_t> payment_run_start_;
  std::vector<std::size_t> payment_run_count_;
  std::vector<double> coupon_amounts_;
  std::vector<double> payment_df_adjoints_;
  std::size_t tape_node_capacity_ = 0;
  execution::WorkloadShape shape_;
};

template <class Scalar>
Scalar interpolated_zero_rate(const PreparedSwapMcWorkload& workload,
                              const std::vector<Scalar>& zero_rates,
                              std::size_t step) {
  const std::size_t left = workload.interp_left()[step];
  const std::size_t right = workload.interp_right()[step];
  if (left == right) {
    return zero_rates[left];
  }
  return zero_rates[left] * workload.interp_w_left()[step] +
         zero_rates[right] * workload.interp_w_right()[step];
}

inline aad::Active interpolated_zero_rate(const PreparedSwapMcWorkload& workload,
                                          const std::vector<aad::Active>& zero_rates,
                                          std::size_t step) {
  const std::size_t left = workload.interp_left()[step];
  const std::size_t right = workload.interp_right()[step];
  if (left == right) {
    return zero_rates[left];
  }
  return aad::linear_combination_2(
      workload.interp_w_left()[step], zero_rates[left],
      workload.interp_w_right()[step], zero_rates[right]);
}

inline aad::FastActive interpolated_zero_rate_fast(
    const PreparedSwapMcWorkload& workload,
    const std::vector<aad::FastActive>& zero_rates,
    std::size_t step,
    const aad::TapeMath& math) {
  const std::size_t left = workload.interp_left()[step];
  const std::size_t right = workload.interp_right()[step];
  if (left == right) {
    return zero_rates[left];
  }
  return math.linear_combination_2(
      workload.interp_w_left()[step], zero_rates[left],
      workload.interp_w_right()[step], zero_rates[right]);
}

}  // namespace rates
