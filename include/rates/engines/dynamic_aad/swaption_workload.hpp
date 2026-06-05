#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <thread>
#include <vector>

#include "aad/context.hpp"
#include "execution/aggregator.hpp"
#include "execution/execution.hpp"
#include "execution/kernel_timing.hpp"
#include "rates/engines/dynamic_aad/path_runner.hpp"
#include "rng/sobol_normal.hpp"
#include "rates/curves/curve.hpp"
#include "rates/engines/compiled/fixed_topology.hpp"
#include "rates/instruments/swaption.hpp"
#include "rates/models/short_rate_model.hpp"

namespace rates {

class PreparedEuropeanSwaptionMcWorkload {
 public:
  PreparedEuropeanSwaptionMcWorkload(CurveDefinition curve_definition,
                                     EuropeanSwaption swaption,
                                     ShortRateModel model,
                                     std::size_t active_inputs,
                                     std::size_t min_tape_node_capacity = 0)
      : curve_(std::move(curve_definition)),
        swaption_(swaption),
        model_(model),
        active_inputs_(std::min(active_inputs, curve_.zero_rates.size())),
        steps_(model_.step_count(swaption_.underlying.maturity)),
        dt_(swaption_.underlying.maturity / static_cast<double>(steps_)),
        phi_(std::exp(-model_.mean_reversion * dt_)),
        shock_scale_(model_.sigma * std::sqrt(dt_)) {
    validate_curve_definition(curve_);
    validate_swaption();
    precompute_exercise_and_payments();
    precompute_step_interpolation();
    precompute_active_scatter();
    precompute_observation_steps();
    precompute_observation_runs();
    precompute_coupon_amounts();
    precompute_df_adjoints();
    tape_node_capacity_ =
        std::max(estimate_tape_node_capacity(), min_tape_node_capacity);
    shape_ = execution::WorkloadShape{
        steps_, observations(), active_inputs_,
        curve_nodes() - active_inputs_, tape_node_capacity_};
  }

  const CurveDefinition& curve() const noexcept { return curve_; }
  const EuropeanSwaption& swaption() const noexcept { return swaption_; }
  const FixedFloatSwap& underlying() const noexcept { return swaption_.underlying; }
  const ShortRateModel& model() const noexcept { return model_; }
  const std::vector<double>& payment_times() const noexcept { return payment_times_; }
  const std::vector<double>& accruals() const noexcept { return accruals_; }
  const std::vector<double>& observation_times() const noexcept {
    return observation_times_;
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
  const std::vector<std::size_t>& observation_step_indices() const noexcept {
    return observation_step_indices_;
  }
  const std::vector<std::size_t>& observation_run_start() const noexcept {
    return observation_run_start_;
  }
  const std::vector<std::size_t>& observation_run_count() const noexcept {
    return observation_run_count_;
  }
  const std::vector<double>& coupon_amounts() const noexcept {
    return coupon_amounts_;
  }
  const std::vector<double>& df_adjoints() const noexcept {
    return df_adjoints_;
  }

  std::size_t active_inputs() const noexcept { return active_inputs_; }
  std::size_t curve_nodes() const noexcept { return curve_.zero_rates.size(); }
  std::size_t steps() const noexcept { return steps_; }
  std::size_t payments() const noexcept { return payment_times_.size(); }
  std::size_t observations() const noexcept { return observation_times_.size(); }
  std::size_t tape_node_capacity() const noexcept { return tape_node_capacity_; }
  double dt() const noexcept { return dt_; }
  double phi() const noexcept { return phi_; }
  double shock_scale() const noexcept { return shock_scale_; }
  const execution::WorkloadShape& shape() const noexcept { return shape_; }

 private:
  void validate_swaption() const {
    const FixedFloatSwap& swap = swaption_.underlying;
    if (swaption_.exercise <= 0.0 || swaption_.exercise >= swap.maturity) {
      throw std::invalid_argument("invalid European swaption exercise date");
    }
    if (swap.notional <= 0.0 || swap.fixed_rate < 0.0 ||
        swap.maturity <= 0.0 || swap.pay_interval <= 0.0) {
      throw std::invalid_argument("invalid swaption underlying swap");
    }
  }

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

  void precompute_exercise_and_payments() {
    const FixedFloatSwap& swap = swaption_.underlying;
    double previous = swaption_.exercise;
    for (double t = swaption_.exercise + swap.pay_interval;
         t < swap.maturity + 1.0e-12; t += swap.pay_interval) {
      const double payment = t > swap.maturity ? swap.maturity : t;
      payment_times_.push_back(payment);
      accruals_.push_back(payment - previous);
      previous = payment;
    }
    if (payment_times_.empty() ||
        std::fabs(payment_times_.back() - swap.maturity) > 1.0e-10) {
      payment_times_.push_back(swap.maturity);
      accruals_.push_back(swap.maturity - previous);
    }

    observation_times_.reserve(payment_times_.size() + 1);
    observation_times_.push_back(swaption_.exercise);
    observation_times_.insert(
        observation_times_.end(), payment_times_.begin(), payment_times_.end());
  }

  void precompute_step_interpolation() {
    interp_left_.resize(steps_);
    interp_right_.resize(steps_);
    interp_w_left_.resize(steps_);
    interp_w_right_.resize(steps_);
    step_zero_rates_.resize(steps_);
    for (std::size_t step = 0; step < steps_; ++step) {
      const double t_mid = (static_cast<double>(step) + 0.5) * dt_;
      const CurveInterpolation interpolation = interpolation_for(t_mid);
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
    scatter_count_.resize(steps_);
    scatter_first_idx_.resize(steps_);
    scatter_second_idx_.resize(steps_);
    scatter_first_weight_.resize(steps_);
    scatter_second_weight_.resize(steps_);
    for (std::size_t step = 0; step < steps_; ++step) {
      ActiveCurveScatter scatter;
      const std::size_t left = interp_left_[step];
      const std::size_t right = interp_right_[step];
      if (left == right) {
        if (left < active_inputs_) {
          scatter.first = left;
          scatter.first_weight = 1.0;
          scatter.count = 1;
        }
      } else {
        if (left < active_inputs_) {
          scatter.first = left;
          scatter.first_weight = interp_w_left_[step];
          scatter.count = 1;
        }
        if (right < active_inputs_) {
          if (scatter.count == 0) {
            scatter.first = right;
            scatter.first_weight = interp_w_right_[step];
            scatter.count = 1;
          } else {
            scatter.second = right;
            scatter.second_weight = interp_w_right_[step];
            scatter.count = 2;
          }
        }
      }
      scatter_count_[step] = scatter.count;
      scatter_first_idx_[step] = scatter.first;
      scatter_second_idx_[step] = scatter.second;
      scatter_first_weight_[step] = scatter.first_weight;
      scatter_second_weight_[step] = scatter.second_weight;
    }
  }

  void precompute_observation_steps() {
    observation_step_indices_.resize(observations());
    for (std::size_t i = 0; i < observations(); ++i) {
      std::size_t step = static_cast<std::size_t>(
          std::ceil(observation_times_[i] / dt_ - 1.0e-12));
      if (step == 0) {
        step = 1;
      }
      observation_step_indices_[i] = std::min(step - 1, steps_ - 1);
    }
  }

  void precompute_observation_runs() {
    observation_run_start_.assign(steps_, 0);
    observation_run_count_.assign(steps_, 0);
    for (std::size_t observation = 0; observation < observations(); ++observation) {
      ++observation_run_count_[observation_step_indices_[observation]];
    }
    std::size_t start = 0;
    for (std::size_t step = 0; step < steps_; ++step) {
      observation_run_start_[step] = start;
      start += observation_run_count_[step];
    }
  }

  void precompute_coupon_amounts() {
    coupon_amounts_.resize(payments());
    const FixedFloatSwap& swap = swaption_.underlying;
    for (std::size_t payment = 0; payment < payments(); ++payment) {
      coupon_amounts_[payment] =
          swap.notional * swap.fixed_rate * accruals_[payment];
    }
  }

  void precompute_df_adjoints() {
    df_adjoints_.assign(observations(), 0.0);
    const FixedFloatSwap& swap = swaption_.underlying;
    const double sign = swap.receive_float ? 1.0 : -1.0;
    df_adjoints_[0] += sign * swap.notional;
    for (std::size_t payment = 0; payment < payments(); ++payment) {
      df_adjoints_[payment + 1] -= sign * coupon_amounts_[payment];
    }
    df_adjoints_.back() -= sign * swap.notional;
  }

  std::size_t estimate_tape_node_capacity() const noexcept {
    return active_inputs_ + steps_ * 2 + observations() * 2 + 16;
  }

  CurveDefinition curve_;
  EuropeanSwaption swaption_;
  ShortRateModel model_;
  std::size_t active_inputs_ = 0;
  std::size_t steps_ = 0;
  double dt_ = 0.0;
  double phi_ = 0.0;
  double shock_scale_ = 0.0;
  std::vector<double> payment_times_;
  std::vector<double> accruals_;
  std::vector<double> observation_times_;
  std::vector<std::size_t> interp_left_;
  std::vector<std::size_t> interp_right_;
  std::vector<double> interp_w_left_;
  std::vector<double> interp_w_right_;
  std::vector<double> step_zero_rates_;
  std::vector<std::size_t> scatter_count_;
  std::vector<std::size_t> scatter_first_idx_;
  std::vector<std::size_t> scatter_second_idx_;
  std::vector<double> scatter_first_weight_;
  std::vector<double> scatter_second_weight_;
  std::vector<std::size_t> observation_step_indices_;
  std::vector<std::size_t> observation_run_start_;
  std::vector<std::size_t> observation_run_count_;
  std::vector<double> coupon_amounts_;
  std::vector<double> df_adjoints_;
  std::size_t tape_node_capacity_ = 0;
  execution::WorkloadShape shape_;
};

class FixedSwaptionAadWorkspace {
 public:
  explicit FixedSwaptionAadWorkspace(
      const PreparedEuropeanSwaptionMcWorkload& workload)
      : normals(workload.steps()),
        observation_dfs(workload.observations(), 0.0),
        gradient(workload.active_inputs(), 0.0) {}

  std::vector<double> normals;
  std::vector<double> observation_dfs;
  std::vector<double> gradient;
};

#if defined(RATES_AAD_ENABLE_AVX2)
class FixedSwaptionAadBatch4Workspace {
 public:
  explicit FixedSwaptionAadBatch4Workspace(
      const PreparedEuropeanSwaptionMcWorkload& workload)
      : normals(workload.steps() * 4, 0.0),
        observation_dfs(workload.observations()),
        pv(4, 0.0),
        gradient(workload.active_inputs() * 4, 0.0) {}

  std::vector<double> normals;
  std::vector<util::simd::Vec4d> observation_dfs;
  std::vector<double> pv;
  std::vector<double> gradient;
};
#endif

class FastActiveSwaptionWorkspace {
 public:
  explicit FastActiveSwaptionWorkspace(
      const PreparedEuropeanSwaptionMcWorkload& workload)
      : context(workload.tape_node_capacity()),
        normals(workload.steps()),
        zero_rates(workload.curve_nodes()),
        observation_dfs(workload.observations()),
        gradient(workload.active_inputs(), 0.0) {}

  void prepare_for_workload(const PreparedEuropeanSwaptionMcWorkload& workload) {
    if (workload.tape_node_capacity() > context.tape().capacity()) {
      context.tape().reserve(workload.tape_node_capacity());
    }
    for (std::size_t i = workload.active_inputs(); i < workload.curve_nodes(); ++i) {
      zero_rates[i] = aad::FastActive(workload.curve().zero_rates[i]);
    }
  }

  static int active_leaf_node(std::size_t index) noexcept {
    return static_cast<int>(index + 1);
  }

  aad::Context context;
  std::vector<double> normals;
  std::vector<aad::FastActive> zero_rates;
  std::vector<aad::FastActive> observation_dfs;
  std::vector<double> gradient;
};


}  // namespace rates
