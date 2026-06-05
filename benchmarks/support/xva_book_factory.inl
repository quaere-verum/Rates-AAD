#include "benchmarks/support/xva_book_factory.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

#include "rates/curves/curve.hpp"
#include "rates/curves/quote_curve.hpp"
#include "rates/instruments/swap.hpp"

namespace xva_bench {

double xva_book_dt(const MixedXvaBook& book) {
  const auto first_dt = [](const std::vector<rates::CompiledRatesWorkload>& workloads)
      -> double {
    return workloads.empty() ? 0.0 : workloads.front().grid.dt;
  };
  double dt = first_dt(book.swaps);
  if (dt == 0.0) {
    dt = first_dt(book.swaptions);
  }
  if (dt == 0.0) {
    dt = first_dt(book.bermudans);
  }
  return dt == 0.0 ? 1.0 / static_cast<double>(book.model.steps_per_year) : dt;
}

bool xva_workload_has_shared_path_dynamics(
    const rates::CompiledRatesWorkload& workload,
    const MixedXvaBook& book,
    double dt) {
  if (std::abs(workload.grid.dt - dt) > 1.0e-14) {
    return false;
  }
  if (std::abs(workload.model.mean_reversion - book.model.mean_reversion) >
          1.0e-14 ||
      std::abs(workload.model.sigma - book.model.sigma) > 1.0e-14) {
    return false;
  }
  if (workload.curve.zero_rates.size() != book.curve.zero_rates.size()) {
    return false;
  }
  for (std::size_t i = 0; i < workload.curve.zero_rates.size(); ++i) {
    if (std::abs(workload.curve.zero_rates[i] - book.curve.zero_rates[i]) >
        1.0e-14) {
      return false;
    }
  }
  return true;
}

bool xva_book_has_shared_path_dynamics(const MixedXvaBook& book) {
  const double dt = xva_book_dt(book);
  const auto check =
      [&book, dt](const std::vector<rates::CompiledRatesWorkload>& workloads) {
    for (const rates::CompiledRatesWorkload& workload : workloads) {
      if (!xva_workload_has_shared_path_dynamics(workload, book, dt)) {
        return false;
      }
    }
    return true;
  };
  return check(book.swaps) && check(book.swaptions) && check(book.bermudans);
}

std::vector<double> xva_book_requested_times(const MixedXvaBook& book) {
  std::vector<double> times = book.exposure_times;
  const auto append =
      [&times](const std::vector<rates::CompiledRatesWorkload>& workloads) {
    for (const rates::CompiledRatesWorkload& workload : workloads) {
      times.insert(times.end(), workload.grid.times.begin(),
                   workload.grid.times.end());
    }
  };
  append(book.swaps);
  append(book.swaptions);
  append(book.bermudans);
  return times;
}

rates::FixedFloatSwap make_swap(double notional,
                                double fixed_rate,
                                double maturity,
                                bool receive_float) {
  return rates::FixedFloatSwap{
      notional, fixed_rate, maturity, 1.0, receive_float};
}

rates::FrozenExercisePolicy make_policy(std::size_t exercise_count,
                                        double base_threshold,
                                        double slope) {
  rates::FrozenExercisePolicy policy;
  policy.basis = rates::LsmBasis::Intrinsic;
  policy.coefficients_per_exercise = 2;
  policy.boundary_tolerance = 1.0e-5;
  policy.coefficients.resize(exercise_count * policy.coefficients_per_exercise);
  for (std::size_t i = 0; i < exercise_count; ++i) {
    policy.coefficients[i * 2 + 0] =
        base_threshold + 0.00025 * static_cast<double>(i);
    policy.coefficients[i * 2 + 1] = slope;
  }
  return policy;
}

std::vector<double> bermudan_exercises(double maturity,
                                       std::size_t exercise_count) {
  std::vector<double> exercises;
  exercises.reserve(exercise_count);
  const double first = 1.0;
  const double last = maturity - 1.0;
  if (exercise_count == 1) {
    exercises.push_back(std::min(first, last));
    return exercises;
  }
  for (std::size_t i = 0; i < exercise_count; ++i) {
    const double u = static_cast<double>(i) /
                     static_cast<double>(exercise_count - 1);
    double t = first + u * (last - first);
    t = std::round(t);
    if (!exercises.empty() && t <= exercises.back()) {
      t = exercises.back() + 1.0;
    }
    if (t < maturity) {
      exercises.push_back(t);
    }
  }
  return exercises;
}

std::vector<double> annual_exposure_times(double max_maturity) {
  std::vector<double> times;
  for (double t = 1.0; t <= max_maturity + 1.0e-12; t += 1.0) {
    times.push_back(t);
  }
  return times;
}

MixedXvaBook make_mixed_xva_book(
    const MixedXvaSpec& spec,
    const std::vector<double>& exposure_times) {
  MixedXvaBook book;
  book.exposure_times = exposure_times;
  const rates::CurveDefinition zero_curve =
      rates::make_upward_curve(spec.max_maturity, spec.curve_nodes,
                               0.023, 0.049);
  book.curve = rates::bootstrap_zero_curve_from_par_swap_quotes(
      rates::par_swap_quotes_from_zero_curve(zero_curve));
  book.model = rates::ShortRateModel{0.012, 0.04, spec.steps_per_year};

  const std::vector<double> swap_maturities =
      spec.max_maturity > 30.0
          ? std::vector<double>{5.0, 10.0, 15.0, 20.0,
                                30.0, 40.0, 45.0, 50.0}
          : std::vector<double>{2.0, 3.0, 5.0, 7.0,
                                10.0, 15.0, 20.0, 30.0};
  const std::vector<double> option_maturities =
      spec.max_maturity > 30.0
          ? std::vector<double>{5.0, 10.0, 15.0, 20.0, 30.0}
          : std::vector<double>{5.0, 7.0, 10.0, 15.0, 20.0, 30.0};

  book.swaps.reserve(spec.swap_trades);
  for (std::size_t i = 0; i < spec.swap_trades; ++i) {
    const double maturity = swap_maturities[i % swap_maturities.size()];
    const double rate = 0.026 + 0.00045 * static_cast<double>(i % 41);
    const double notional = 0.5 + 0.05 * static_cast<double>(i % 11);
    const bool receive_float = (i % 3) != 0;
    book.swaps.push_back(rates::compile_swap_workload(
        book.curve, make_swap(notional, rate, maturity, receive_float),
        book.model, spec.active_inputs, exposure_times));
  }

  book.swaptions.reserve(spec.european_swaption_trades);
  for (std::size_t i = 0; i < spec.european_swaption_trades; ++i) {
    const double maturity = option_maturities[i % option_maturities.size()];
    const double exercise = std::max(1.0, std::floor(0.45 * maturity));
    const double rate = 0.025 + 0.00055 * static_cast<double>(i % 37);
    const double notional = 0.35 + 0.04 * static_cast<double>(i % 9);
    const bool receive_float = (i % 2) == 0;
    const rates::EuropeanSwaption swaption{
        make_swap(notional, rate, maturity, receive_float), exercise};
    book.swaptions.push_back(rates::compile_european_swaption_workload(
        book.curve, swaption, book.model, spec.active_inputs, exposure_times));
  }

  book.bermudans.reserve(spec.bermudan_trades);
  book.bermudan_policies.reserve(spec.bermudan_trades);
  for (std::size_t i = 0; i < spec.bermudan_trades; ++i) {
    const double maturity =
        option_maturities[(i + 2) % option_maturities.size()];
    const std::size_t exercise_count =
        std::min<std::size_t>(spec.bermudan_exercise_dates,
                              static_cast<std::size_t>(maturity) - 1);
    const std::vector<double> exercises =
        bermudan_exercises(maturity, exercise_count);
    rates::FrozenExercisePolicy policy =
        make_policy(exercises.size(),
                    0.002 + 0.0004 * static_cast<double>(i % 5),
                    0.45 + 0.03 * static_cast<double>(i % 4));
    const double rate = 0.027 + 0.0006 * static_cast<double>(i % 29);
    const double notional = 0.25 + 0.06 * static_cast<double>(i % 7);
    const bool receive_float = (i % 2) != 0;
    const rates::BermudanSwaption bermudan{
        make_swap(notional, rate, maturity, receive_float), exercises, policy};
    book.bermudans.push_back(rates::compile_bermudan_swaption_workload(
        book.curve, bermudan, book.model, spec.active_inputs, exposure_times));
    book.bermudan_policies.push_back(std::move(policy));
  }

  const auto update_max_steps = [&book](const rates::CompiledRatesWorkload& w) {
    book.max_steps = std::max(book.max_steps, w.grid.steps);
  };
  for (const rates::CompiledRatesWorkload& w : book.swaps) {
    update_max_steps(w);
  }
  for (const rates::CompiledRatesWorkload& w : book.swaptions) {
    update_max_steps(w);
  }
  for (const rates::CompiledRatesWorkload& w : book.bermudans) {
    update_max_steps(w);
  }
  book.sparse_path = rates::make_sparse_path_data(
      book.curve, book.model, spec.active_inputs,
      xva_book_requested_times(book));
  return book;
}

MixedXvaBook make_mixed_xva_book(const MixedXvaSpec& spec) {
  return make_mixed_xva_book(spec, std::vector<double>{});
}

}  // namespace xva_bench
