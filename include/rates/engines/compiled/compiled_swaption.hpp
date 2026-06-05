#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

#include "rates/engines/compiled/compiled_workload.hpp"
#include "rates/instruments/swaption.hpp"

namespace rates {

inline CompiledRatesWorkload compile_european_swaption_workload(
    CurveDefinition curve,
    EuropeanSwaption swaption,
    ShortRateModel model,
    std::size_t active_inputs,
    const std::vector<double>& exposure_times = {}) {
  validate_curve_definition(curve);
  const FixedFloatSwap& swap = swaption.underlying;
  if (swaption.exercise <= 0.0 || swaption.exercise >= swap.maturity) {
    throw std::invalid_argument("invalid European swaption exercise date");
  }
  if (swap.notional <= 0.0 || swap.fixed_rate < 0.0 ||
      swap.maturity <= 0.0 || swap.pay_interval <= 0.0) {
    throw std::invalid_argument("invalid swaption underlying swap");
  }

  std::vector<double> payment_times;
  std::vector<double> accruals;
  double previous = swaption.exercise;
  for (double t = swaption.exercise + swap.pay_interval;
       t < swap.maturity + 1.0e-12; t += swap.pay_interval) {
    const double payment = t > swap.maturity ? swap.maturity : t;
    payment_times.push_back(payment);
    accruals.push_back(payment - previous);
    previous = payment;
  }
  if (payment_times.empty() ||
      std::fabs(payment_times.back() - swap.maturity) > 1.0e-10) {
    payment_times.push_back(swap.maturity);
    accruals.push_back(swap.maturity - previous);
  }

  std::vector<double> observation_times;
  observation_times.reserve(payment_times.size() + 1);
  observation_times.push_back(swaption.exercise);
  observation_times.insert(
      observation_times.end(), payment_times.begin(), payment_times.end());
  detail::append_unique_event_times(observation_times, exposure_times);

  CompiledRatesWorkload workload;
  workload.curve = std::move(curve);
  workload.model = model;
  workload.active_inputs =
      std::min(active_inputs, workload.curve.zero_rates.size());

  const std::size_t steps = workload.model.step_count(swap.maturity);
  const double dt = swap.maturity / static_cast<double>(steps);
  workload.grid = make_event_grid(std::move(observation_times), dt, steps);
  workload.curve_steps =
      make_curve_step_data(workload.curve, workload.active_inputs, dt, steps);

  workload.cashflows.reserve(payment_times.size() + 1);
  const double sign = swap.receive_float ? 1.0 : -1.0;
  const std::uint32_t exercise_event_index =
      detail::compiled_event_index_for_time(workload.grid.times,
                                            swaption.exercise);
  workload.cashflows.push_back(
      CashflowEvent{0, 0, workload.grid.step_index[exercise_event_index],
                    sign * swap.notional, exercise_event_index});
  std::uint32_t maturity_step = workload.grid.step_index[exercise_event_index];
  for (std::size_t payment = 0; payment < payment_times.size(); ++payment) {
    const double coupon = swap.notional * swap.fixed_rate * accruals[payment];
    double amount = -sign * coupon;
    if (payment + 1 == payment_times.size()) {
      amount -= sign * swap.notional;
    }
    const std::uint32_t payment_event_index =
        detail::compiled_event_index_for_time(workload.grid.times,
                                              payment_times[payment]);
    maturity_step = workload.grid.step_index[payment_event_index];
    workload.cashflows.push_back(CashflowEvent{
        0, 0, maturity_step, amount, payment_event_index});
  }

  workload.exercises.push_back(ExerciseEvent{
      0, 0, workload.grid.step_index[exercise_event_index], 0,
      static_cast<std::uint32_t>(workload.cashflows.size()), 0, 0});
  workload.products.push_back(ProductDefinition{
      0, 0, ProductType::EuropeanSwaption, 0,
      static_cast<std::uint32_t>(workload.cashflows.size()),
      maturity_step, 0.0});
  workload.netting_sets.push_back(NettingSetDefinition{0, 0, 1});
  workload.shape = execution::WorkloadShape{
      steps, workload.cashflows.size(), workload.active_inputs,
      workload.curve.zero_rates.size() - workload.active_inputs, 0};
  return workload;
}

}  // namespace rates
