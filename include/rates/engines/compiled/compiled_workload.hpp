#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

#include "rates/curves/curve.hpp"
#include "rates/instruments/swap.hpp"
#include "rates/curves/risk_scatter.hpp"
#include "rates/models/short_rate_model.hpp"
#include "rates/topology/compiled_topology.hpp"

namespace rates {

namespace detail {

inline std::uint32_t compiled_event_index_for_time(
    const std::vector<double>& times,
    double t) {
  const auto it = std::lower_bound(times.begin(), times.end(), t - 1.0e-12);
  if (it == times.end() || std::fabs(*it - t) > 1.0e-10) {
    throw std::invalid_argument("compiled event time missing from grid");
  }
  return checked_u32(static_cast<std::size_t>(it - times.begin()),
                     "compiled event index exceeds uint32 range");
}

inline void append_unique_event_times(std::vector<double>& event_times,
                                      const std::vector<double>& extra_times) {
  event_times.insert(event_times.end(), extra_times.begin(), extra_times.end());
  std::sort(event_times.begin(), event_times.end());
  event_times.erase(std::unique(event_times.begin(), event_times.end(),
                                [](double lhs, double rhs) {
                                  return std::fabs(lhs - rhs) <= 1.0e-12;
                                }),
                    event_times.end());
}

}  // namespace detail

inline CompiledRatesWorkload compile_swap_workload(CurveDefinition curve,
                                                   FixedFloatSwap swap,
                                                   ShortRateModel model,
                                                   std::size_t active_inputs,
                                                   const std::vector<double>&
                                                       exposure_times = {}) {
  validate_curve_definition(curve);
  const SwapSchedule schedule = make_swap_schedule(swap);

  CompiledRatesWorkload workload;
  workload.curve = std::move(curve);
  workload.model = model;
  workload.active_inputs =
      std::min(active_inputs, workload.curve.zero_rates.size());

  const std::size_t steps = workload.model.step_count(swap.maturity);
  const double dt = swap.maturity / static_cast<double>(steps);
  std::vector<double> event_times = schedule.payment_times;
  detail::append_unique_event_times(event_times, exposure_times);
  workload.grid = make_event_grid(std::move(event_times), dt, steps);
  workload.curve_steps =
      make_curve_step_data(workload.curve, workload.active_inputs, dt, steps);

  workload.cashflows.reserve(schedule.payment_times.size());
  const double sign = swap.receive_float ? -1.0 : 1.0;
  workload.product_value_offsets.push_back(-sign * swap.notional);
  const std::uint32_t first_cashflow = 0;
  std::uint32_t maturity_step = 0;
  for (std::size_t payment = 0; payment < schedule.payment_times.size();
       ++payment) {
    double amount = sign * swap.notional * swap.fixed_rate *
                    schedule.accruals[payment];
    if (payment + 1 == schedule.payment_times.size()) {
      amount += sign * swap.notional;
    }
    const std::uint32_t event_index =
        detail::compiled_event_index_for_time(workload.grid.times,
                                              schedule.payment_times[payment]);
    maturity_step = workload.grid.step_index[event_index];
    workload.cashflows.push_back(CashflowEvent{
        0, 0, maturity_step, amount, event_index});
  }
  workload.products.push_back(ProductDefinition{
      0, 0, ProductType::FixedFloatSwap, first_cashflow,
      static_cast<std::uint32_t>(workload.cashflows.size()),
      maturity_step, workload.product_value_offsets.front()});
  workload.netting_sets.push_back(NettingSetDefinition{0, 0, 1});
  workload.shape = execution::WorkloadShape{
      steps, workload.cashflows.size(), workload.active_inputs,
      workload.curve.zero_rates.size() - workload.active_inputs, 0};
  return workload;
}

}  // namespace rates
