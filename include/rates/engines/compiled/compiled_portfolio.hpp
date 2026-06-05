#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include "rates/engines/compiled/compiled_workload.hpp"
#include "rates/instruments/swap.hpp"

namespace rates {

namespace detail {

struct PendingPortfolioCashflow {
  double time = 0.0;
  std::uint32_t product_id = 0;
  std::uint32_t netting_set_id = 0;
  double amount = 0.0;
};

inline std::vector<double> sorted_unique_times(std::vector<double> times) {
  std::sort(times.begin(), times.end());
  times.erase(std::unique(times.begin(), times.end(), [](double lhs, double rhs) {
                return std::fabs(lhs - rhs) <= 1.0e-12;
              }),
              times.end());
  return times;
}

inline std::uint32_t event_index_for_time(const std::vector<double>& times,
                                          double t) {
  const auto it = std::lower_bound(times.begin(), times.end(), t - 1.0e-12);
  if (it == times.end() || std::fabs(*it - t) > 1.0e-10) {
    throw std::invalid_argument("portfolio event time missing from event grid");
  }
  return checked_u32(static_cast<std::size_t>(it - times.begin()),
                     "portfolio event index exceeds uint32 range");
}

}  // namespace detail

inline CompiledRatesWorkload compile_swap_portfolio_workload(
    CurveDefinition curve,
    const std::vector<FixedFloatSwap>& swaps,
    const std::vector<std::uint32_t>& netting_set_ids,
    ShortRateModel model,
    std::size_t active_inputs,
    const std::vector<double>& exposure_times = {}) {
  validate_curve_definition(curve);
  if (swaps.empty()) {
    throw std::invalid_argument("swap portfolio requires at least one product");
  }
  if (swaps.size() != netting_set_ids.size()) {
    throw std::invalid_argument("swap portfolio netting-set id size mismatch");
  }
  if (swaps.size() >
      static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max())) {
    throw std::invalid_argument("swap portfolio product count exceeds uint32 range");
  }

  double maturity = 0.0;
  std::vector<SwapSchedule> schedules;
  schedules.reserve(swaps.size());
  for (const FixedFloatSwap& swap : swaps) {
    schedules.push_back(make_swap_schedule(swap));
    maturity = std::max(maturity, swap.maturity);
  }

  CompiledRatesWorkload workload;
  workload.curve = std::move(curve);
  workload.model = model;
  workload.active_inputs =
      std::min(active_inputs, workload.curve.zero_rates.size());

  const std::size_t steps = workload.model.step_count(maturity);
  const double dt = maturity / static_cast<double>(steps);

  std::vector<detail::PendingPortfolioCashflow> pending_cashflows;
  std::vector<double> event_times = exposure_times;
  for (std::size_t product = 0; product < swaps.size(); ++product) {
    const FixedFloatSwap& swap = swaps[product];
    const SwapSchedule& schedule = schedules[product];
    const double sign = swap.receive_float ? -1.0 : 1.0;
    for (std::size_t payment = 0; payment < schedule.payment_times.size();
         ++payment) {
      double amount = sign * swap.notional * swap.fixed_rate *
                      schedule.accruals[payment];
      if (payment + 1 == schedule.payment_times.size()) {
        amount += sign * swap.notional;
      }
      pending_cashflows.push_back(detail::PendingPortfolioCashflow{
          schedule.payment_times[payment],
          static_cast<std::uint32_t>(product), netting_set_ids[product], amount});
      event_times.push_back(schedule.payment_times[payment]);
    }
  }

  event_times = detail::sorted_unique_times(std::move(event_times));
  workload.grid = make_event_grid(event_times, dt, steps);
  workload.curve_steps =
      make_curve_step_data(workload.curve, workload.active_inputs, dt, steps);

  std::sort(pending_cashflows.begin(), pending_cashflows.end(),
            [](const detail::PendingPortfolioCashflow& lhs,
               const detail::PendingPortfolioCashflow& rhs) {
              if (lhs.time != rhs.time) {
                return lhs.time < rhs.time;
              }
              return lhs.product_id < rhs.product_id;
            });

  workload.products.reserve(swaps.size());
  workload.product_value_offsets.reserve(swaps.size());
  for (std::size_t product = 0; product < swaps.size(); ++product) {
    const FixedFloatSwap& swap = swaps[product];
    const double sign = swap.receive_float ? -1.0 : 1.0;
    const double offset = -sign * swap.notional;
    const std::uint32_t first_cashflow =
        static_cast<std::uint32_t>(workload.cashflows.size());
    for (const detail::PendingPortfolioCashflow& pending : pending_cashflows) {
      if (pending.product_id != product) {
        continue;
      }
      const std::uint32_t event_index =
          detail::event_index_for_time(workload.grid.times, pending.time);
      workload.cashflows.push_back(CashflowEvent{
          pending.product_id, pending.netting_set_id,
          workload.grid.step_index[event_index], pending.amount, event_index});
    }
    const std::uint32_t cashflow_count =
        static_cast<std::uint32_t>(workload.cashflows.size() - first_cashflow);
    workload.product_value_offsets.push_back(offset);
    workload.products.push_back(ProductDefinition{
        static_cast<std::uint32_t>(product), netting_set_ids[product],
        ProductType::FixedFloatSwap, first_cashflow, cashflow_count,
        workload.cashflows[first_cashflow + cashflow_count - 1].event_step,
        offset});
  }

  std::vector<std::uint32_t> netting_ids = netting_set_ids;
  std::sort(netting_ids.begin(), netting_ids.end());
  netting_ids.erase(std::unique(netting_ids.begin(), netting_ids.end()),
                    netting_ids.end());
  workload.netting_sets.reserve(netting_ids.size());
  for (std::uint32_t netting_set_id : netting_ids) {
    std::uint32_t count = 0;
    for (const ProductDefinition& product : workload.products) {
      if (product.netting_set_id == netting_set_id) {
        ++count;
      }
    }
    workload.netting_sets.push_back(
        NettingSetDefinition{netting_set_id, 0, count});
  }

  for (double exposure_time : exposure_times) {
    const std::uint32_t event_index =
        detail::event_index_for_time(workload.grid.times, exposure_time);
    for (std::uint32_t netting_set_id : netting_ids) {
      workload.exposure_events.push_back(ExposureEvent{
          netting_set_id, workload.grid.step_index[event_index], event_index});
    }
  }

  workload.shape = execution::WorkloadShape{
      steps, workload.grid.times.size(), workload.active_inputs,
      workload.curve.zero_rates.size() - workload.active_inputs, 0};
  return workload;
}

}  // namespace rates
