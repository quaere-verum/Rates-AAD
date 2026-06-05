#pragma once

#include <ostream>
#include <thread>
#include <vector>

#include "benchmarks/support/xva_exposure_engine.hpp"
#include "benchmarks/support/xva_method_config.hpp"
#include "benchmarks/support/xva_mixed_mc_methods.hpp"

namespace xva_bench {

struct MarketRiskReport {
  std::vector<double> par_quote_gradients;
  std::vector<double> ois_quote_gradients;
  std::vector<double> projection_3m_quote_gradients;
  std::vector<double> projection_6m_quote_gradients;
  std::vector<double> swaption_vol_gradients;
  rates::XvaCreditSpreadGradients credit_spread_gradients;
  rates::XvaCreditSpreadPillarGradients credit_spread_pillar_gradients;
};

struct SelectedBumpChecks {
  bool enabled = false;
  double ois_quote_fd = 0.0;
  double projection_quote_fd = 0.0;
  double swaption_vol_fd = 0.0;
  double credit_spread_fd = 0.0;
};

MixedXvaBook bumped_model_sigma_book(const MixedXvaBook& book,
                                     double sigma_bump);
std::vector<MixedXvaBook> bumped_model_sigma_books(
    const std::vector<MixedXvaBook>& books,
    double sigma_bump);
XvaRunResult combine_xva_results(const std::vector<XvaRunResult>& results,
                                 std::size_t active_inputs,
                                 std::size_t exposure_dates);

template <class RunOne>
XvaRunResult run_over_netting_books(
    const std::vector<MixedXvaBook>& books,
    std::size_t active_inputs,
    std::size_t exposure_dates,
    RunOne&& run_one) {
  std::vector<XvaRunResult> results;
  results.reserve(books.size());
  for (const MixedXvaBook& book : books) {
    results.push_back(run_one(book));
  }
  return combine_xva_results(results, active_inputs, exposure_dates);
}

inline MixedXvaBook make_scheduled_unit_like(const MixedXvaBook& source) {
  MixedXvaBook unit;
  unit.curve = source.curve;
  unit.model = source.model;
  unit.exposure_times = source.exposure_times;
  unit.sparse_path = source.sparse_path;
  return unit;
}

inline std::vector<MixedXvaBook> make_product_scheduled_books(
    const std::vector<MixedXvaBook>& books) {
  std::vector<MixedXvaBook> units;
  std::size_t unit_count = 0;
  for (const MixedXvaBook& book : books) {
    unit_count += book.swaps.size() + book.swaptions.size() +
                  book.bermudans.size();
  }
  units.reserve(unit_count);
  for (const MixedXvaBook& book : books) {
    for (const rates::CompiledRatesWorkload& workload : book.swaps) {
      MixedXvaBook unit = make_scheduled_unit_like(book);
      unit.swaps.push_back(workload);
      refresh_max_steps(unit);
      units.push_back(std::move(unit));
    }
    for (const rates::CompiledRatesWorkload& workload : book.swaptions) {
      MixedXvaBook unit = make_scheduled_unit_like(book);
      unit.swaptions.push_back(workload);
      refresh_max_steps(unit);
      units.push_back(std::move(unit));
    }
    for (std::size_t i = 0; i < book.bermudans.size(); ++i) {
      MixedXvaBook unit = make_scheduled_unit_like(book);
      unit.bermudans.push_back(book.bermudans[i]);
      if (i < book.bermudan_policies.size()) {
        unit.bermudan_policies.push_back(book.bermudan_policies[i]);
      }
      refresh_max_steps(unit);
      units.push_back(std::move(unit));
    }
  }
  return units;
}

template <class RunOne>
XvaRunResult run_over_scheduled_netting_books(
    const std::vector<MixedXvaBook>& books,
    std::size_t active_inputs,
    std::size_t exposure_dates,
    std::size_t requested_threads,
    rates::ThreadSchedulingPolicy policy,
    const rates::XvaConfig* config,
    RunOne&& run_one) {
  if (policy == rates::ThreadSchedulingPolicy::StaticEqualPathRanges) {
    return run_over_netting_books(
        books, active_inputs, exposure_dates,
        [&](const MixedXvaBook& book) { return run_one(book, requested_threads); });
  }

  const std::vector<MixedXvaBook> product_books =
      policy == rates::ThreadSchedulingPolicy::CostWeightedProducts
          ? make_product_scheduled_books(books)
          : std::vector<MixedXvaBook>{};
  const std::vector<MixedXvaBook>& scheduled_books =
      product_books.empty() ? books : product_books;
  const std::vector<std::vector<std::size_t>> groups =
      make_cost_weighted_netting_groups(scheduled_books, requested_threads,
                                        config);
  std::vector<XvaRunResult> group_results(groups.size());
  std::vector<std::thread> workers;
  workers.reserve(groups.size());
  const auto merge_group = [&](const std::vector<std::size_t>& group) {
    MixedXvaBook merged;
    merged.curve = scheduled_books.front().curve;
    merged.model = scheduled_books.front().model;
    merged.exposure_times = scheduled_books.front().exposure_times;
    merged.sparse_path = scheduled_books.front().sparse_path;
    for (const std::size_t book_index : group) {
      const MixedXvaBook& source = scheduled_books[book_index];
      merged.swaps.insert(merged.swaps.end(), source.swaps.begin(),
                          source.swaps.end());
      merged.swaptions.insert(merged.swaptions.end(), source.swaptions.begin(),
                              source.swaptions.end());
      merged.bermudans.insert(merged.bermudans.end(), source.bermudans.begin(),
                              source.bermudans.end());
      merged.bermudan_policies.insert(merged.bermudan_policies.end(),
                                      source.bermudan_policies.begin(),
                                      source.bermudan_policies.end());
    }
    refresh_max_steps(merged);
    return merged;
  };
  for (std::size_t group = 0; group < groups.size(); ++group) {
    if (groups[group].empty()) {
      continue;
    }
    workers.emplace_back([&, group] {
      const MixedXvaBook merged = merge_group(groups[group]);
      group_results[group] = run_one(merged, std::size_t{1});
    });
  }
  for (std::thread& worker : workers) {
    worker.join();
  }
  return combine_xva_results(group_results, active_inputs, exposure_dates);
}

template <class Callable>
TimedXvaRunResult run_method_timed(int repetitions, Callable&& callable) {
  return time_xva_repeated(repetitions, callable);
}

MarketRiskReport make_market_risk_report(
    const rates::MarketScenario& scenario,
    const rates::MarketCalibrationResult& calibration,
    const rates::XvaResult& xva,
    double path_sigma_gradient,
    const std::vector<double>& exposure_times,
    const rates::CreditSpreadCurveInputs& credit_curve,
    bool use_piecewise_credit_curve,
    const rates::OisQuoteInputs& ois_quotes,
    const rates::IborSwapQuoteInputs& projection_3m_quotes,
    const rates::IborSwapQuoteInputs& projection_6m_quotes,
    bool use_multi_curve,
    rates::XvaMode mode);

double run_market_scenario_bva(const rates::MarketScenario& scenario,
                               const MixedXvaSpec& spec,
                               const ComparisonOptions& options,
                               const std::vector<double>& exposure_times,
                               std::size_t threads);

SelectedBumpChecks selected_market_bump_checks(
    const rates::MarketScenario& scenario,
    const MixedXvaSpec& spec,
    const ComparisonOptions& options,
    const std::vector<double>& exposure_times,
    std::size_t threads);

MethodRow make_row(const ComparisonOptions& options,
                   const MixedXvaSpec& spec,
                   const std::string& method,
                   const TimedXvaRunResult& timed,
                   double calibration_seconds,
                   double book_setup_seconds,
                   const rates::MarketCalibrationResult& calibration,
                   const MarketRiskReport& market_risk,
                   const SelectedBumpChecks& bump_checks,
                   const rates::MarketScenario& scenario,
                   const std::vector<double>& exposure_times,
                   std::size_t threads);

void fill_reference_diffs(std::vector<MethodRow>& rows);
void apply_scalar_reference_diffs(std::vector<MethodRow>& rows,
                                  const XvaRunResult& reference);
void write_csv_header(std::ostream& out);
void write_csv_row(std::ostream& out, const MethodRow& row);

}  // namespace xva_bench
