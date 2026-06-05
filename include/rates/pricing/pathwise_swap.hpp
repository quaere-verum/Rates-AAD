#pragma once

#include <stdexcept>
#include <utility>
#include <vector>

#include "rates/curves/discounting.hpp"
#include "rates/instruments/swap.hpp"
#include "rates/models/short_rate_model.hpp"

namespace rates {

template <class Curve>
typename Curve::scalar_type pathwise_swap_pv_from_schedule(
    const Curve& curve,
    const FixedFloatSwap& swap,
    const SwapSchedule& schedule,
    const ShortRateModel& model,
    const std::vector<double>& normals,
    std::vector<typename Curve::scalar_type>& discount_scratch) {
  using Scalar = typename Curve::scalar_type;

  path_discount_factors_into(curve, model, swap.maturity, normals,
                             schedule.payment_times, discount_scratch);
  if (discount_scratch.size() != schedule.payment_times.size()) {
    throw std::runtime_error("short-rate grid did not produce all requested discount factors");
  }

  Scalar fixed_leg(0.0);
  for (std::size_t i = 0; i < schedule.payment_times.size(); ++i) {
    fixed_leg = fixed_leg +
                discount_scratch[i] * (swap.notional * swap.fixed_rate * schedule.accruals[i]);
  }

  const Scalar floating_leg = swap.notional * (1.0 - discount_scratch.back());
  return swap.receive_float ? floating_leg - fixed_leg : fixed_leg - floating_leg;
}

template <class DiscountCurve, class ProjectionCurve>
auto pathwise_swap_pv_from_schedule_multi_curve(
    const DiscountCurve& discount_curve,
    const ProjectionCurve& projection_curve,
    const FixedFloatSwap& swap,
    const SwapSchedule& schedule,
    const ShortRateModel& model,
    const std::vector<double>& normals,
    std::vector<typename DiscountCurve::scalar_type>& discount_scratch)
    -> decltype(std::declval<typename DiscountCurve::scalar_type>() *
                std::declval<typename ProjectionCurve::scalar_type>()) {
  using Scalar = typename DiscountCurve::scalar_type;
  using Output = decltype(std::declval<typename DiscountCurve::scalar_type>() *
                          std::declval<typename ProjectionCurve::scalar_type>());

  path_discount_factors_into(discount_curve, model, swap.maturity, normals,
                             schedule.payment_times, discount_scratch);
  if (discount_scratch.size() != schedule.payment_times.size()) {
    throw std::runtime_error(
        "short-rate grid did not produce all requested discount factors");
  }

  Output fixed_leg(0.0);
  Output floating_leg(0.0);
  double previous_payment = 0.0;
  for (std::size_t i = 0; i < schedule.payment_times.size(); ++i) {
    const double payment = schedule.payment_times[i];
    const double accrual = schedule.accruals[i];
    fixed_leg = fixed_leg +
                discount_scratch[i] *
                    (swap.notional * swap.fixed_rate * accrual);
    const typename ProjectionCurve::scalar_type projected_forward =
        forward_rate(projection_curve, previous_payment, payment);
    floating_leg = floating_leg +
                   discount_scratch[i] *
                       (swap.notional * projected_forward * accrual);
    previous_payment = payment;
  }

  return swap.receive_float ? floating_leg - fixed_leg
                            : fixed_leg - floating_leg;
}

template <class Curve>
typename Curve::scalar_type pathwise_swap_pv(const Curve& curve,
                                             const FixedFloatSwap& swap,
                                             const ShortRateModel& model,
                                             const std::vector<double>& normals) {
  const SwapSchedule schedule = make_swap_schedule(swap);
  std::vector<typename Curve::scalar_type> discount_scratch(schedule.payment_times.size());
  return pathwise_swap_pv_from_schedule(curve, swap, schedule, model, normals, discount_scratch);
}

template <class DiscountCurve, class ProjectionCurve>
auto pathwise_swap_pv_multi_curve(
    const DiscountCurve& discount_curve,
    const ProjectionCurve& projection_curve,
    const FixedFloatSwap& swap,
    const ShortRateModel& model,
    const std::vector<double>& normals)
    -> decltype(std::declval<typename DiscountCurve::scalar_type>() *
                std::declval<typename ProjectionCurve::scalar_type>()) {
  const SwapSchedule schedule = make_swap_schedule(swap);
  std::vector<typename DiscountCurve::scalar_type> discount_scratch(
      schedule.payment_times.size());
  return pathwise_swap_pv_from_schedule_multi_curve(
      discount_curve, projection_curve, swap, schedule, model, normals,
      discount_scratch);
}

}  // namespace rates
