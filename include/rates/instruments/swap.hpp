#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace rates {

struct FixedFloatSwap {
  double notional = 1.0;
  double fixed_rate = 0.04;
  double maturity = 5.0;
  double pay_interval = 1.0;
  bool receive_float = true;
  std::uint32_t discount_curve_id = 0;
  std::uint32_t projection_curve_id = 0;
  double floating_tenor = 0.0;

  std::vector<double> payment_times() const;
};

inline double effective_floating_tenor(const FixedFloatSwap& swap) noexcept {
  return swap.floating_tenor > 0.0 ? swap.floating_tenor : swap.pay_interval;
}

struct SwapSchedule {
  std::vector<double> payment_times;
  std::vector<double> accruals;
};

inline SwapSchedule make_swap_schedule(const FixedFloatSwap& swap) {
  if (swap.notional <= 0.0 || swap.fixed_rate < 0.0 ||
      swap.maturity <= 0.0 || swap.pay_interval <= 0.0) {
    throw std::invalid_argument("invalid swap definition");
  }

  SwapSchedule schedule;
  const auto estimated_payments =
      static_cast<std::size_t>(std::ceil(swap.maturity / swap.pay_interval));
  schedule.payment_times.reserve(estimated_payments);
  schedule.accruals.reserve(estimated_payments);

  double previous = 0.0;
  for (double t = swap.pay_interval; t < swap.maturity + 1.0e-12;
       t += swap.pay_interval) {
    const double payment = t > swap.maturity ? swap.maturity : t;
    schedule.payment_times.push_back(payment);
    schedule.accruals.push_back(payment - previous);
    previous = payment;
  }
  if (schedule.payment_times.empty() ||
      std::fabs(schedule.payment_times.back() - swap.maturity) > 1.0e-10) {
    schedule.payment_times.push_back(swap.maturity);
    schedule.accruals.push_back(swap.maturity - previous);
  }
  return schedule;
}

inline std::vector<double> FixedFloatSwap::payment_times() const {
  return make_swap_schedule(*this).payment_times;
}

}  // namespace rates
