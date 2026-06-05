#include "benchmarks/support/xva_benchmark_artifacts.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <iomanip>
#include <limits>
#include <map>
#include <numeric>
#include <sstream>
#include <utility>

#include "benchmarks/support/xva_book_factory.hpp"
#include "benchmarks/support/xva_exposure_workspaces.hpp"
#include "benchmarks/support/xva_market_risk_output.hpp"
#include "benchmarks/support/xva_method_config.hpp"
#include "rates/engines/compiled/bermudan.hpp"
#include "rates/engines/compiled/compiled_xva_plan.hpp"
#include "util/timer.hpp"

namespace xva_bench {

namespace {

std::string json_escape(const std::string& text) {
  std::ostringstream out;
  for (char ch : text) {
    switch (ch) {
      case '\\':
        out << "\\\\";
        break;
      case '"':
        out << "\\\"";
        break;
      case '\n':
        out << "\\n";
        break;
      case '\r':
        out << "\\r";
        break;
      case '\t':
        out << "\\t";
        break;
      default:
        out << ch;
        break;
    }
  }
  return out.str();
}

std::string current_timestamp() {
  const auto now = std::chrono::system_clock::now();
  const std::time_t time = std::chrono::system_clock::to_time_t(now);
  std::tm utc{};
#if defined(_WIN32)
  gmtime_s(&utc, &time);
#else
  gmtime_r(&time, &utc);
#endif
  std::ostringstream out;
  out << std::put_time(&utc, "%Y-%m-%dT%H:%M:%SZ");
  return out.str();
}

std::string command_output(const char* command) {
#if defined(_WIN32)
  FILE* pipe = _popen(command, "r");
#else
  FILE* pipe = popen(command, "r");
#endif
  if (pipe == nullptr) {
    return "unknown";
  }
  char buffer[128];
  std::string output;
  while (std::fgets(buffer, sizeof(buffer), pipe) != nullptr) {
    output += buffer;
  }
#if defined(_WIN32)
  _pclose(pipe);
#else
  pclose(pipe);
#endif
  while (!output.empty() &&
         (output.back() == '\n' || output.back() == '\r' ||
          output.back() == ' ')) {
    output.pop_back();
  }
  return output.empty() ? "unknown" : output;
}

std::string git_commit() {
  return command_output("git rev-parse --short HEAD 2>NUL");
}

std::string cpu_model() {
#if defined(_WIN32)
  const std::string output = command_output(
      "powershell -NoProfile -Command \"(Get-CimInstance Win32_Processor | "
      "Select-Object -First 1 -ExpandProperty Name)\" 2>NUL");
  return output;
#else
  return command_output("sh -c \"grep -m1 'model name' /proc/cpuinfo | "
                        "cut -d: -f2- | sed 's/^ *//'\" 2>/dev/null");
#endif
}

std::string compiler_name() {
#if defined(_MSC_VER)
  return "MSVC " + std::to_string(_MSC_VER);
#elif defined(__clang__)
  return std::string("Clang ") + __clang_version__;
#elif defined(__GNUC__)
  return std::string("GCC ") + __VERSION__;
#else
  return "unknown";
#endif
}

std::string build_type() {
#if defined(NDEBUG)
  return "Release";
#else
  return "Debug";
#endif
}

std::string simd_mode(const util::CpuFeatures& cpu_features) {
#if defined(RATES_AAD_ENABLE_AVX512)
  if (cpu_features.supports_avx512_minimum()) {
    return "AVX512";
  }
#endif
#if defined(RATES_AAD_ENABLE_AVX2)
  if (cpu_features.supports_avx2()) {
    return "AVX2";
  }
#endif
  return "scalar";
}

bool same_csa_terms(const rates::CsaTerms& lhs,
                    const rates::CsaTerms& rhs) noexcept {
  return lhs.mode == rhs.mode &&
         lhs.margin_call_convention == rhs.margin_call_convention &&
         lhs.counterparty_threshold == rhs.counterparty_threshold &&
         lhs.own_threshold == rhs.own_threshold &&
         lhs.counterparty_min_transfer_amount ==
             rhs.counterparty_min_transfer_amount &&
         lhs.own_min_transfer_amount == rhs.own_min_transfer_amount &&
         lhs.counterparty_independent_amount ==
             rhs.counterparty_independent_amount &&
         lhs.own_independent_amount == rhs.own_independent_amount &&
         lhs.margin_period_of_risk_years ==
             rhs.margin_period_of_risk_years &&
         lhs.margin_call_frequency_years ==
             rhs.margin_call_frequency_years &&
         lhs.collateral_rate == rhs.collateral_rate &&
         lhs.collateral_spread == rhs.collateral_spread &&
         lhs.rehypothecation_allowed == rhs.rehypothecation_allowed;
}

double percentile(std::vector<double> values, double probability) {
  if (values.empty()) {
    return 0.0;
  }
  std::sort(values.begin(), values.end());
  const double index =
      probability * static_cast<double>(values.size() - 1);
  const std::size_t lower = static_cast<std::size_t>(index);
  const std::size_t upper = std::min(lower + 1, values.size() - 1);
  const double fraction = index - static_cast<double>(lower);
  return values[lower] * (1.0 - fraction) + values[upper] * fraction;
}

void add_workload_shape(const rates::CompiledRatesWorkload& workload,
                        WorkloadShapeStats& stats,
                        std::map<std::uint32_t, std::size_t>& netting_counts,
                        std::vector<double>& cashflows_per_product) {
  stats.product_count += workload.products.size();
  stats.cashflow_count += workload.cashflows.size();
  stats.event_count += workload.grid.times.size();
  stats.exposure_count += workload.exposure_events.empty()
                              ? 0
                              : workload.exposure_events.size();
  stats.active_input_count =
      std::max(stats.active_input_count, workload.active_inputs);
  for (const rates::ProductDefinition& product : workload.products) {
    ++netting_counts[product.netting_set_id];
    cashflows_per_product.push_back(
        static_cast<double>(product.cashflow_count));
    stats.max_cashflows_per_product =
        std::max<std::size_t>(stats.max_cashflows_per_product,
                              product.cashflow_count);
  }
  if (workload.exposure_events.empty()) {
    stats.estimated_product_exposure_visits +=
        static_cast<std::uint64_t>(workload.products.size()) *
        static_cast<std::uint64_t>(workload.grid.times.size());
  } else {
    stats.estimated_product_exposure_visits +=
        static_cast<std::uint64_t>(workload.products.size()) *
        static_cast<std::uint64_t>(workload.exposure_events.size());
  }
  stats.estimated_cashflow_visits +=
      static_cast<std::uint64_t>(workload.cashflows.size()) *
      static_cast<std::uint64_t>(
          workload.exposure_events.empty() ? workload.grid.times.size()
                                           : workload.exposure_events.size());
  stats.estimated_reverse_scatter_ops +=
      static_cast<std::uint64_t>(workload.grid.steps) *
      static_cast<std::uint64_t>(workload.active_inputs);
  stats.workspace_bytes +=
      sizeof(double) *
      (workload.grid.times.size() * 2 + workload.active_inputs);
}

void finalize_shape(WorkloadShapeStats& stats,
                    const std::map<std::uint32_t, std::size_t>& netting_counts,
                    const std::vector<double>& cashflows_per_product) {
  stats.netting_set_count = netting_counts.size();
  std::vector<double> trades_per_netting_set;
  trades_per_netting_set.reserve(netting_counts.size());
  for (const auto& entry : netting_counts) {
    trades_per_netting_set.push_back(static_cast<double>(entry.second));
    stats.max_trades_per_netting_set =
        std::max(stats.max_trades_per_netting_set, entry.second);
  }
  if (!trades_per_netting_set.empty()) {
    stats.avg_trades_per_netting_set =
        std::accumulate(trades_per_netting_set.begin(),
                        trades_per_netting_set.end(), 0.0) /
        static_cast<double>(trades_per_netting_set.size());
    stats.p50_trades_per_netting_set =
        percentile(trades_per_netting_set, 0.50);
    stats.p95_trades_per_netting_set =
        percentile(trades_per_netting_set, 0.95);
  }
  if (!cashflows_per_product.empty()) {
    stats.avg_cashflows_per_product =
        std::accumulate(cashflows_per_product.begin(),
                        cashflows_per_product.end(), 0.0) /
        static_cast<double>(cashflows_per_product.size());
    stats.p95_cashflows_per_product =
        percentile(cashflows_per_product, 0.95);
  }
}

void write_shape_json(std::ostream& out, const WorkloadShapeStats& shape) {
  out << "{";
  out << "\"book_name\":\"" << json_escape(shape.book_name) << "\",";
  out << "\"product_count\":" << shape.product_count << ",";
  out << "\"swap_count\":" << shape.swap_count << ",";
  out << "\"european_swaption_count\":" << shape.european_swaption_count
      << ",";
  out << "\"bermudan_count\":" << shape.bermudan_count << ",";
  out << "\"cashflow_count\":" << shape.cashflow_count << ",";
  out << "\"event_count\":" << shape.event_count << ",";
  out << "\"exposure_count\":" << shape.exposure_count << ",";
  out << "\"netting_set_count\":" << shape.netting_set_count << ",";
  out << "\"active_input_count\":" << shape.active_input_count << ",";
  out << "\"avg_trades_per_netting_set\":"
      << shape.avg_trades_per_netting_set << ",";
  out << "\"p50_trades_per_netting_set\":"
      << shape.p50_trades_per_netting_set << ",";
  out << "\"p95_trades_per_netting_set\":"
      << shape.p95_trades_per_netting_set << ",";
  out << "\"max_trades_per_netting_set\":"
      << shape.max_trades_per_netting_set << ",";
  out << "\"avg_cashflows_per_product\":"
      << shape.avg_cashflows_per_product << ",";
  out << "\"p95_cashflows_per_product\":"
      << shape.p95_cashflows_per_product << ",";
  out << "\"max_cashflows_per_product\":"
      << shape.max_cashflows_per_product << ",";
  out << "\"estimated_product_exposure_visits\":"
      << shape.estimated_product_exposure_visits << ",";
  out << "\"estimated_cashflow_visits\":"
      << shape.estimated_cashflow_visits << ",";
  out << "\"estimated_reverse_scatter_ops\":"
      << shape.estimated_reverse_scatter_ops << ",";
  out << "\"workspace_bytes\":" << shape.workspace_bytes;
  out << "}";
}

void write_csa_json(std::ostream& out, const CsaStats& stats) {
  out << "{";
  out << "\"collateralization_mode\":\""
      << json_escape(stats.collateralization_mode) << "\",";
  out << "\"margin_call_convention\":\""
      << json_escape(stats.margin_call_convention) << "\",";
  out << "\"margin_period_of_risk_years\":"
      << stats.margin_period_of_risk_years << ",";
  out << "\"margin_call_frequency_years\":"
      << stats.margin_call_frequency_years << ",";
  out << "\"counterparty_threshold\":"
      << stats.counterparty_threshold << ",";
  out << "\"own_threshold\":" << stats.own_threshold << ",";
  out << "\"counterparty_mta\":" << stats.counterparty_mta << ",";
  out << "\"own_mta\":" << stats.own_mta << ",";
  out << "\"counterparty_independent_amount\":"
      << stats.counterparty_independent_amount << ",";
  out << "\"own_independent_amount\":"
      << stats.own_independent_amount << ",";
  out << "\"collateral_rate\":" << stats.collateral_rate << ",";
  out << "\"collateral_spread\":" << stats.collateral_spread << ",";
  out << "\"rehypothecation_allowed\":"
      << (stats.rehypothecation_allowed ? "true" : "false") << ",";
  out << "\"num_uncollateralized_netting_sets\":"
      << stats.num_uncollateralized_netting_sets << ",";
  out << "\"num_vm_netting_sets\":" << stats.num_vm_netting_sets << ",";
  out << "\"num_vm_ia_netting_sets\":"
      << stats.num_vm_ia_netting_sets << ",";
  out << "\"avg_margin_period_of_risk_years\":"
      << stats.avg_margin_period_of_risk_years << ",";
  out << "\"p95_margin_period_of_risk_years\":"
      << stats.p95_margin_period_of_risk_years;
  out << "}";
}

void write_vector_json(std::ostream& out, const std::vector<double>& values) {
  out << "[";
  for (std::size_t i = 0; i < values.size(); ++i) {
    if (i != 0) {
      out << ",";
    }
    out << values[i];
  }
  out << "]";
}

std::size_t workload_exposure_count(
    const rates::CompiledRatesWorkload& workload,
    const MixedXvaBook& book) {
  if (!workload.exposure_events.empty()) {
    return workload.exposure_events.size();
  }
  return book.exposure_times.size() * workload.products.size();
}

}  // namespace

WorkloadShapeStats compute_workload_shape_stats(const MixedXvaBook& book,
                                                const std::string& book_name) {
  WorkloadShapeStats stats;
  stats.book_name = book_name;
  stats.swap_count = book.swaps.size();
  stats.european_swaption_count = book.swaptions.size();
  stats.bermudan_count = book.bermudans.size();
  stats.exposure_count = book.exposure_times.size();
  stats.active_input_count = book.curve.zero_rates.size();

  std::map<std::uint32_t, std::size_t> netting_counts;
  std::vector<double> cashflows_per_product;
  for (const rates::CompiledRatesWorkload& workload : book.swaps) {
    add_workload_shape(workload, stats, netting_counts,
                       cashflows_per_product);
  }
  for (const rates::CompiledRatesWorkload& workload : book.swaptions) {
    add_workload_shape(workload, stats, netting_counts,
                       cashflows_per_product);
  }
  for (const rates::CompiledRatesWorkload& workload : book.bermudans) {
    add_workload_shape(workload, stats, netting_counts,
                       cashflows_per_product);
  }
  if (!book.exposure_times.empty()) {
    stats.estimated_product_exposure_visits =
        static_cast<std::uint64_t>(stats.product_count) *
        static_cast<std::uint64_t>(book.exposure_times.size());
    stats.estimated_cashflow_visits =
        static_cast<std::uint64_t>(stats.cashflow_count) *
        static_cast<std::uint64_t>(book.exposure_times.size());
  }
  finalize_shape(stats, netting_counts, cashflows_per_product);
  return stats;
}

WorkloadShapeStats compute_workload_shape_stats(
    const rates::XvaBookDefinition& book) {
  WorkloadShapeStats stats;
  stats.book_name = "xva_book_definition";
  std::map<std::uint32_t, std::size_t> netting_counts;
  std::vector<double> cashflows_per_product;
  for (const rates::CompiledRatesWorkload& workload : book.workloads) {
    add_workload_shape(workload, stats, netting_counts,
                       cashflows_per_product);
    for (const rates::ProductDefinition& product : workload.products) {
      if (product.type == rates::ProductType::FixedFloatSwap) {
        ++stats.swap_count;
      } else if (product.type == rates::ProductType::EuropeanSwaption) {
        ++stats.european_swaption_count;
      }
    }
  }
  finalize_shape(stats, netting_counts, cashflows_per_product);
  return stats;
}

CompressionStats compute_compression_stats(
    const MixedXvaBook& book,
    const std::vector<double>& exposure_times,
    rates::CashflowCompressionPolicy policy) {
  CompressionStats stats;
  stats.enabled = policy != rates::CashflowCompressionPolicy::Off;
  const auto count_cashflows =
      [](const std::vector<rates::CompiledRatesWorkload>& workloads) {
        std::size_t count = 0;
        for (const rates::CompiledRatesWorkload& workload : workloads) {
          count += workload.cashflows.size();
        }
        return count;
      };
  const std::size_t raw_swap_cashflows = count_cashflows(book.swaps);
  const std::size_t raw_non_swap_cashflows =
      count_cashflows(book.swaptions) + count_cashflows(book.bermudans);
  stats.raw_cashflows = raw_swap_cashflows + raw_non_swap_cashflows;
  stats.compressed_cashflows = stats.raw_cashflows;

  if (stats.enabled) {
    util::Timer timer;
    const XvaCompiledExposureSchedules schedules =
        make_sparse_xva_exposure_schedules_multi_netting(book,
                                                         exposure_times);
    stats.compile_overhead_ms = timer.elapsed_seconds() * 1000.0;
    std::size_t compressed_swap_cashflows = 0;
    for (const XvaTradeExposureSchedule& schedule : schedules.swaps) {
      compressed_swap_cashflows += schedule.cashflow_run_amounts.empty()
                                       ? schedule.cashflow_amounts.size()
                                       : schedule.cashflow_run_amounts.size();
    }
    stats.compressed_cashflows =
        compressed_swap_cashflows + raw_non_swap_cashflows;
  }

  stats.compression_ratio =
      stats.raw_cashflows == 0
          ? 1.0
          : static_cast<double>(stats.compressed_cashflows) /
                static_cast<double>(stats.raw_cashflows);
  const std::uint64_t exposure_count =
      static_cast<std::uint64_t>(exposure_times.size());
  stats.raw_forward_cashflow_visits =
      static_cast<std::uint64_t>(stats.raw_cashflows) * exposure_count;
  stats.compressed_forward_cashflow_visits =
      static_cast<std::uint64_t>(stats.compressed_cashflows) * exposure_count;
  stats.raw_reverse_scatter_ops = stats.raw_forward_cashflow_visits;
  stats.compressed_reverse_scatter_ops =
      stats.compressed_forward_cashflow_visits;
  return stats;
}

CsaStats compute_csa_stats(const rates::XvaConfig& config,
                           std::size_t netting_set_count) {
  rates::validate_csa_terms_for_netting_sets(config, netting_set_count);

  CsaStats stats;
  const std::size_t effective_netting_sets =
      std::max<std::size_t>(netting_set_count, std::size_t{1});
  std::vector<double> margin_periods;
  margin_periods.reserve(effective_netting_sets);

  const rates::CsaTerms first_terms =
      rates::csa_terms_for_netting_set(config, 0, effective_netting_sets);
  rates::CsaTerms aggregate_terms{};
  stats.mixed = false;
  for (std::size_t netting_set = 0; netting_set < effective_netting_sets;
       ++netting_set) {
    const rates::CsaTerms& terms =
        rates::csa_terms_for_netting_set(config, netting_set,
                                         effective_netting_sets);
    stats.mixed = stats.mixed || !same_csa_terms(terms, first_terms);
    switch (terms.mode) {
      case rates::CollateralizationMode::Uncollateralized:
        ++stats.num_uncollateralized_netting_sets;
        break;
      case rates::CollateralizationMode::VariationMargin:
        ++stats.num_vm_netting_sets;
        break;
      case rates::CollateralizationMode::VariationMarginWithIndependentAmount:
        ++stats.num_vm_ia_netting_sets;
        break;
    }
    aggregate_terms.counterparty_threshold += terms.counterparty_threshold;
    aggregate_terms.own_threshold += terms.own_threshold;
    aggregate_terms.counterparty_min_transfer_amount +=
        terms.counterparty_min_transfer_amount;
    aggregate_terms.own_min_transfer_amount +=
        terms.own_min_transfer_amount;
    aggregate_terms.counterparty_independent_amount +=
        terms.counterparty_independent_amount;
    aggregate_terms.own_independent_amount += terms.own_independent_amount;
    aggregate_terms.margin_period_of_risk_years +=
        terms.margin_period_of_risk_years;
    aggregate_terms.margin_call_frequency_years +=
        terms.margin_call_frequency_years;
    aggregate_terms.collateral_rate += terms.collateral_rate;
    aggregate_terms.collateral_spread += terms.collateral_spread;
    aggregate_terms.rehypothecation_allowed =
        aggregate_terms.rehypothecation_allowed ||
        terms.rehypothecation_allowed;
    margin_periods.push_back(terms.margin_period_of_risk_years);
  }

  const double inv = 1.0 / static_cast<double>(effective_netting_sets);
  stats.collateralization_mode =
      stats.mixed ? "Mixed"
                  : rates::collateralization_mode_name(first_terms.mode);
  stats.margin_call_convention =
      stats.mixed
          ? "Mixed"
          : rates::margin_call_convention_name(
                first_terms.margin_call_convention);
  stats.counterparty_threshold =
      stats.mixed ? aggregate_terms.counterparty_threshold * inv
                  : first_terms.counterparty_threshold;
  stats.own_threshold =
      stats.mixed ? aggregate_terms.own_threshold * inv
                  : first_terms.own_threshold;
  stats.counterparty_mta =
      stats.mixed ? aggregate_terms.counterparty_min_transfer_amount * inv
                  : first_terms.counterparty_min_transfer_amount;
  stats.own_mta =
      stats.mixed ? aggregate_terms.own_min_transfer_amount * inv
                  : first_terms.own_min_transfer_amount;
  stats.counterparty_independent_amount =
      stats.mixed ? aggregate_terms.counterparty_independent_amount * inv
                  : first_terms.counterparty_independent_amount;
  stats.own_independent_amount =
      stats.mixed ? aggregate_terms.own_independent_amount * inv
                  : first_terms.own_independent_amount;
  stats.margin_period_of_risk_years =
      stats.mixed ? aggregate_terms.margin_period_of_risk_years * inv
                  : first_terms.margin_period_of_risk_years;
  stats.margin_call_frequency_years =
      stats.mixed ? aggregate_terms.margin_call_frequency_years * inv
                  : first_terms.margin_call_frequency_years;
  stats.collateral_rate =
      stats.mixed ? aggregate_terms.collateral_rate * inv
                  : first_terms.collateral_rate;
  stats.collateral_spread =
      stats.mixed ? aggregate_terms.collateral_spread * inv
                  : first_terms.collateral_spread;
  stats.rehypothecation_allowed =
      stats.mixed ? aggregate_terms.rehypothecation_allowed
                  : first_terms.rehypothecation_allowed;
  stats.avg_margin_period_of_risk_years =
      std::accumulate(margin_periods.begin(), margin_periods.end(), 0.0) *
      inv;
  stats.p95_margin_period_of_risk_years =
      percentile(margin_periods, 0.95);
  return stats;
}

BermudanExerciseStats compute_bermudan_exercise_stats(
    const MixedXvaBook& book,
    std::size_t paths,
    std::uint64_t seed) {
  BermudanExerciseStats stats;
  stats.exercise_dates = 0;
  for (const rates::CompiledRatesWorkload& workload : book.bermudans) {
    stats.exercise_dates += workload.exercises.size();
  }
  if (book.bermudans.empty()) {
    stats.exercise_model = "No Bermudan trades in workload";
    return stats;
  }

  const std::size_t diagnostic_paths =
      std::max<std::size_t>(1, std::min<std::size_t>(paths, 64));
  const std::size_t diagnostic_trades =
      std::min<std::size_t>(book.bermudans.size(), 64);
  std::vector<double> exercise_counts;
  std::vector<double> near_boundary_counts;
  std::vector<double> intrinsic_sums;
  std::vector<double> continuation_sums;
  std::vector<double> observation_counts;
  double frozen_value = 0.0;
  double intrinsic_reference_value = 0.0;
  std::size_t value_comparisons = 0;

  const auto ensure_size = [&](std::size_t count) {
    if (exercise_counts.size() >= count) {
      return;
    }
    exercise_counts.resize(count, 0.0);
    near_boundary_counts.resize(count, 0.0);
    intrinsic_sums.resize(count, 0.0);
    continuation_sums.resize(count, 0.0);
    observation_counts.resize(count, 0.0);
  };

  for (std::size_t trade = 0; trade < diagnostic_trades; ++trade) {
    if (trade >= book.bermudan_policies.size()) {
      break;
    }
    const rates::CompiledRatesWorkload& workload = book.bermudans[trade];
    const rates::FrozenExercisePolicy& policy = book.bermudan_policies[trade];
    ensure_size(workload.exercises.size());
    execution::MonteCarloRunConfig config;
    config.paths = diagnostic_paths;
    config.seed = seed + 7919u * static_cast<std::uint64_t>(trade + 1);

    rates::BermudanDiagnostics diagnostics;
    const execution::MonteCarloResult frozen =
        rates::compiled_bermudan_swaption_aad_range(
            workload, policy, config, 0, diagnostic_paths, &diagnostics);
    rates::FrozenExercisePolicy intrinsic_policy = policy;
    std::fill(intrinsic_policy.coefficients.begin(),
              intrinsic_policy.coefficients.end(), 0.0);
    const execution::MonteCarloResult intrinsic =
        rates::compiled_bermudan_swaption_aad_range(
            workload, intrinsic_policy, config, 0, diagnostic_paths, nullptr);

    frozen_value += frozen.price;
    intrinsic_reference_value += intrinsic.price;
    ++value_comparisons;

    for (std::size_t exercise = 0;
         exercise < diagnostics.exercise_counts.size(); ++exercise) {
      exercise_counts[exercise] +=
          static_cast<double>(diagnostics.exercise_counts[exercise]);
      near_boundary_counts[exercise] +=
          static_cast<double>(diagnostics.near_boundary_counts[exercise]);
      intrinsic_sums[exercise] += diagnostics.intrinsic_sums[exercise];
      continuation_sums[exercise] += diagnostics.continuation_sums[exercise];
      observation_counts[exercise] +=
          static_cast<double>(std::max<std::size_t>(diagnostics.paths, 1));
    }
  }

  stats.exercise_probability_by_date.assign(exercise_counts.size(), 0.0);
  stats.continuation_value_mean_by_date.assign(exercise_counts.size(), 0.0);
  stats.intrinsic_value_mean_by_date.assign(exercise_counts.size(), 0.0);
  stats.near_boundary_path_fraction_by_date.assign(exercise_counts.size(), 0.0);
  for (std::size_t exercise = 0; exercise < exercise_counts.size();
       ++exercise) {
    const double observations = observation_counts[exercise];
    if (observations == 0.0) {
      continue;
    }
    stats.exercise_probability_by_date[exercise] =
        exercise_counts[exercise] / observations;
    stats.near_boundary_path_fraction_by_date[exercise] =
        near_boundary_counts[exercise] / observations;
    stats.intrinsic_value_mean_by_date[exercise] =
        intrinsic_sums[exercise] / observations;
    stats.continuation_value_mean_by_date[exercise] =
        continuation_sums[exercise] / observations;
  }
  if (!stats.exercise_probability_by_date.empty()) {
    stats.avg_exercise_probability =
        std::accumulate(stats.exercise_probability_by_date.begin(),
                        stats.exercise_probability_by_date.end(), 0.0) /
        static_cast<double>(stats.exercise_probability_by_date.size());
  }
  if (!stats.near_boundary_path_fraction_by_date.empty()) {
    stats.max_near_boundary_fraction =
        *std::max_element(stats.near_boundary_path_fraction_by_date.begin(),
                          stats.near_boundary_path_fraction_by_date.end());
  }
  if (value_comparisons != 0) {
    stats.reference_value_abs_diff =
        std::abs(frozen_value - intrinsic_reference_value) /
        static_cast<double>(value_comparisons);
  }
  return stats;
}

std::uint32_t benchmark_workload_netting_set_id(
    const rates::CompiledRatesWorkload& workload) {
  if (!workload.products.empty()) {
    return workload.products.front().netting_set_id;
  }
  if (!workload.cashflows.empty()) {
    return workload.cashflows.front().netting_set_id;
  }
  return 0;
}

double benchmark_csa_cost_multiplier(const rates::XvaConfig* config,
                                     std::uint32_t netting_set_id,
                                     std::size_t netting_sets) {
  if (config == nullptr || config->csa_by_netting_set.empty()) {
    return 1.0;
  }
  const rates::CsaTerms& terms =
      rates::csa_terms_for_netting_set(*config, netting_set_id, netting_sets);
  switch (terms.mode) {
    case rates::CollateralizationMode::Uncollateralized:
      return 1.0;
    case rates::CollateralizationMode::VariationMargin:
      return 1.15;
    case rates::CollateralizationMode::VariationMarginWithIndependentAmount:
      return 1.25;
  }
  return 1.0;
}

double estimate_netting_book_cost(const MixedXvaBook& book,
                                  const rates::XvaConfig* config) {
  double cost = 0.0;
  std::uint32_t max_netting_set = 0;
  const auto scan_workload = [&max_netting_set](
      const rates::CompiledRatesWorkload& workload) {
    max_netting_set =
        std::max(max_netting_set, benchmark_workload_netting_set_id(workload));
  };
  for (const rates::CompiledRatesWorkload& workload : book.swaps) {
    scan_workload(workload);
  }
  for (const rates::CompiledRatesWorkload& workload : book.swaptions) {
    scan_workload(workload);
  }
  for (const rates::CompiledRatesWorkload& workload : book.bermudans) {
    scan_workload(workload);
  }
  const std::size_t netting_sets =
      std::max<std::size_t>(std::size_t{1},
                            static_cast<std::size_t>(max_netting_set) + 1);
  const auto add_workload = [&](const rates::CompiledRatesWorkload& workload,
                                bool optional_product) {
    const double product_count =
        static_cast<double>(workload.products.size());
    const double cashflow_count =
        static_cast<double>(workload.cashflows.size());
    const double exposure_count =
        static_cast<double>(workload_exposure_count(workload, book));
    const double exercise_count =
        static_cast<double>(workload.exercises.size());
    const double optional_count = optional_product ? product_count : 0.0;
    const double cashflow_visits = cashflow_count * exposure_count;
    const double reverse_scatter_ops = cashflow_visits + exposure_count;
    const double csa_multiplier = benchmark_csa_cost_multiplier(
        config, benchmark_workload_netting_set_id(workload), netting_sets);
    cost += csa_multiplier *
            (product_count + 0.25 * cashflow_count + exposure_count +
             0.05 * cashflow_visits + 0.05 * reverse_scatter_ops +
             6.0 * exercise_count + 10.0 * optional_count);
  };
  for (const rates::CompiledRatesWorkload& workload : book.swaps) {
    add_workload(workload, false);
  }
  for (const rates::CompiledRatesWorkload& workload : book.swaptions) {
    add_workload(workload, true);
  }
  for (const rates::CompiledRatesWorkload& workload : book.bermudans) {
    add_workload(workload, true);
  }
  return cost;
}

MixedXvaBook make_cost_unit_like(const MixedXvaBook& source) {
  MixedXvaBook unit;
  unit.curve = source.curve;
  unit.model = source.model;
  unit.exposure_times = source.exposure_times;
  unit.sparse_path = source.sparse_path;
  return unit;
}

std::vector<MixedXvaBook> make_product_cost_units(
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
      MixedXvaBook unit = make_cost_unit_like(book);
      unit.swaps.push_back(workload);
      refresh_max_steps(unit);
      units.push_back(std::move(unit));
    }
    for (const rates::CompiledRatesWorkload& workload : book.swaptions) {
      MixedXvaBook unit = make_cost_unit_like(book);
      unit.swaptions.push_back(workload);
      refresh_max_steps(unit);
      units.push_back(std::move(unit));
    }
    for (std::size_t i = 0; i < book.bermudans.size(); ++i) {
      MixedXvaBook unit = make_cost_unit_like(book);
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

std::vector<std::vector<std::size_t>> make_cost_weighted_netting_groups(
    const std::vector<MixedXvaBook>& books,
    std::size_t thread_count,
    const rates::XvaConfig* config) {
  if (books.empty()) {
    return {};
  }
  const std::size_t groups =
      std::max<std::size_t>(1, std::min(thread_count, books.size()));
  std::vector<std::vector<std::size_t>> assignments(groups);
  std::vector<double> group_costs(groups, 0.0);
  std::vector<std::pair<double, std::size_t>> units;
  units.reserve(books.size());
  for (std::size_t i = 0; i < books.size(); ++i) {
    units.emplace_back(estimate_netting_book_cost(books[i], config), i);
  }
  std::sort(units.begin(), units.end(),
            [](const auto& lhs, const auto& rhs) {
              if (lhs.first != rhs.first) {
                return lhs.first > rhs.first;
              }
              return lhs.second < rhs.second;
            });
  for (const auto& unit : units) {
    const auto min_it =
        std::min_element(group_costs.begin(), group_costs.end());
    const std::size_t group =
        static_cast<std::size_t>(min_it - group_costs.begin());
    assignments[group].push_back(unit.second);
    group_costs[group] += unit.first;
  }
  return assignments;
}

SchedulingStats compute_scheduling_stats(
    const std::vector<MixedXvaBook>& books,
    std::size_t thread_count,
    rates::ThreadSchedulingPolicy policy,
    const rates::XvaConfig* config) {
  SchedulingStats stats;
  stats.policy = policy;
  if (thread_count == 0 || books.empty()) {
    return stats;
  }

  const std::vector<MixedXvaBook> product_units =
      policy == rates::ThreadSchedulingPolicy::CostWeightedProducts
          ? make_product_cost_units(books)
          : std::vector<MixedXvaBook>{};
  const std::vector<MixedXvaBook>& scheduling_units =
      product_units.empty() ? books : product_units;

  if (policy == rates::ThreadSchedulingPolicy::StaticEqualPathRanges) {
    stats.thread_count = thread_count;
    stats.estimated_thread_costs.assign(thread_count, 0.0);
    for (std::size_t book = 0; book < scheduling_units.size(); ++book) {
      stats.estimated_thread_costs[book % thread_count] +=
          estimate_netting_book_cost(scheduling_units[book], config);
    }
  } else {
    const std::vector<std::vector<std::size_t>> groups =
        make_cost_weighted_netting_groups(scheduling_units, thread_count,
                                          config);
    stats.thread_count = groups.size();
    stats.estimated_thread_costs.assign(groups.size(), 0.0);
    for (std::size_t group = 0; group < groups.size(); ++group) {
      for (const std::size_t book_index : groups[group]) {
        stats.estimated_thread_costs[group] +=
            estimate_netting_book_cost(scheduling_units[book_index], config);
      }
    }
  }

  if (!stats.estimated_thread_costs.empty()) {
    const auto [min_it, max_it] = std::minmax_element(
        stats.estimated_thread_costs.begin(),
        stats.estimated_thread_costs.end());
    stats.min_estimated_thread_cost = *min_it;
    stats.max_estimated_thread_cost = *max_it;
    stats.mean_estimated_thread_cost =
        std::accumulate(stats.estimated_thread_costs.begin(),
                        stats.estimated_thread_costs.end(), 0.0) /
        static_cast<double>(stats.estimated_thread_costs.size());
    stats.imbalance_ratio =
        stats.mean_estimated_thread_cost == 0.0
            ? 0.0
            : stats.max_estimated_thread_cost /
                  stats.mean_estimated_thread_cost;
  }
  return stats;
}

void write_benchmark_json(std::ostream& out,
                          const ComparisonOptions& options,
                          const std::vector<MethodRow>& rows,
                          const util::CpuFeatures& cpu_features,
                          std::size_t thread_count) {
  out << "{\n";
  out << "  \"metadata\": {\n";
  out << "    \"timestamp\": \"" << current_timestamp() << "\",\n";
  out << "    \"git_commit\": \"" << json_escape(git_commit()) << "\",\n";
  out << "    \"build_type\": \"" << build_type() << "\",\n";
  out << "    \"compiler\": \"" << json_escape(compiler_name()) << "\",\n";
  out << "    \"cpu_model\": \"" << json_escape(cpu_model()) << "\",\n";
  out << "    \"thread_count\": " << thread_count << ",\n";
  out << "    \"simd_mode\": \"" << simd_mode(cpu_features) << "\"\n";
  out << "  },\n";
  out << "  \"runs\": [\n";
  for (std::size_t i = 0; i < rows.size(); ++i) {
    const MethodRow& row = rows[i];
    out << "    {\n";
    out << "      \"case\": \"" << json_escape(row.book_name) << "\",\n";
    out << "      \"book_name\": \"" << json_escape(row.book_name) << "\",\n";
    out << "      \"method\": \"" << json_escape(row.method) << "\",\n";
    out << "      \"xva_mode\": \"" << json_escape(row.xva_mode) << "\",\n";
    out << "      \"rate_curve_mode\": \""
        << json_escape(row.rate_curve_mode) << "\",\n";
    out << "      \"rate_curve_bootstrap\": \""
        << json_escape(row.rate_curve_bootstrap) << "\",\n";
    out << "      \"validation_mode\": \""
        << json_escape(row.validation_mode) << "\",\n";
    out << "      \"paths\": " << row.num_paths << ",\n";
    out << "      \"num_paths\": " << row.num_paths << ",\n";
    out << "      \"num_threads\": " << row.num_threads << ",\n";
    out << "      \"num_trades\": " << row.num_trades << ",\n";
    out << "      \"num_netting_sets\": " << row.num_netting_sets << ",\n";
    out << "      \"num_exposure_dates\": " << row.num_exposure_dates << ",\n";
    out << "      \"num_risk_factors\": " << row.num_risk_factors << ",\n";
    out << "      \"setup_seconds\": " << row.setup_seconds << ",\n";
    out << "      \"run_seconds\": " << row.run_seconds << ",\n";
    out << "      \"total_seconds\": " << row.total_seconds << ",\n";
    out << "      \"paths_per_second\": " << row.paths_per_second << ",\n";
    out << "      \"path_trades_per_second\": "
        << row.path_trades_per_second << ",\n";
    out << "      \"path_trade_exposure_evals_per_second\": "
        << row.path_trade_exposure_evals_per_second << ",\n";
    out << "      \"dominant_runtime_component\": \""
        << json_escape(row.dominant_runtime_component) << "\",\n";
    out << "      \"cashflow_compression_policy\": \""
        << json_escape(row.compression_policy) << "\",\n";
    out << "      \"scheduling_policy\": \""
        << json_escape(row.scheduling_policy) << "\",\n";
    out << "      \"exposure_workspace_policy\": \""
        << json_escape(row.exposure_workspace_policy) << "\",\n";
    out << "      \"compression_ratio\": "
        << row.compression_stats.compression_ratio << ",\n";
    out << "      \"compression_validation_mode\": \""
        << json_escape(row.compression_stats.validation_mode) << "\",\n";
    out << "      \"compression_value_max_abs_diff\": "
        << row.compression_stats.value_max_abs_diff << ",\n";
    out << "      \"compression_gradient_max_abs_diff\": "
        << row.compression_stats.gradient_max_abs_diff << ",\n";
    out << "      \"bermudan_exercise_model\": \""
        << json_escape(row.bermudan_stats.exercise_model) << "\",\n";
    out << "      \"bermudan_exercise_dates\": "
        << row.bermudan_stats.exercise_dates << ",\n";
    out << "      \"bermudan_avg_exercise_probability\": "
        << row.bermudan_stats.avg_exercise_probability << ",\n";
    out << "      \"bermudan_max_near_boundary_fraction\": "
        << row.bermudan_stats.max_near_boundary_fraction << ",\n";
    out << "      \"bermudan_reference_value_abs_diff\": "
        << row.bermudan_stats.reference_value_abs_diff << ",\n";
    out << "      \"workspace_bytes\": " << row.workload_shape.workspace_bytes
        << ",\n";
    out << "      \"ois_quote_gradient_l1\": "
        << row.ois_quote_gradient_l1 << ",\n";
    out << "      \"ois_quote_gradient_linf\": "
        << row.ois_quote_gradient_linf << ",\n";
    out << "      \"ois_quote_risk_status\": \""
        << json_escape(row.ois_quote_risk_status) << "\",\n";
    out << "      \"projection_3m_quote_gradient_l1\": "
        << row.projection_3m_quote_gradient_l1 << ",\n";
    out << "      \"projection_3m_quote_gradient_linf\": "
        << row.projection_3m_quote_gradient_linf << ",\n";
    out << "      \"projection_6m_quote_gradient_l1\": "
        << row.projection_6m_quote_gradient_l1 << ",\n";
    out << "      \"projection_6m_quote_gradient_linf\": "
        << row.projection_6m_quote_gradient_linf << ",\n";
    out << "      \"projection_quote_risk_status\": \""
        << json_escape(row.projection_quote_risk_status) << "\",\n";
    out << "      \"swaption_vol_gradient_l1\": "
        << row.swaption_vol_gradient_l1 << ",\n";
    out << "      \"swaption_vol_gradient_linf\": "
        << row.swaption_vol_gradient_linf << ",\n";
    out << "      \"credit_pillar_count\": " << row.credit_pillar_count
        << ",\n";
    out << "      \"counterparty_credit_spread_gradient_l1\": "
        << row.counterparty_credit_spread_gradient_l1 << ",\n";
    out << "      \"counterparty_credit_spread_gradient_linf\": "
        << row.counterparty_credit_spread_gradient_linf << ",\n";
    out << "      \"own_credit_spread_gradient_l1\": "
        << row.own_credit_spread_gradient_l1 << ",\n";
    out << "      \"own_credit_spread_gradient_linf\": "
        << row.own_credit_spread_gradient_linf << ",\n";
    out << "      \"selected_counterparty_credit_pillar_bump_error\": "
        << row.selected_counterparty_credit_pillar_bump_error << ",\n";
    out << "      \"selected_own_credit_pillar_bump_error\": "
        << row.selected_own_credit_pillar_bump_error << ",\n";
    out << "      \"selected_ois_quote_bump_error\": "
        << row.selected_ois_quote_bump_error << ",\n";
    out << "      \"selected_projection_quote_bump_error\": "
        << row.selected_projection_quote_bump_error << ",\n";
    out << "      \"selected_credit_spread_bump_error\": "
        << row.selected_credit_spread_bump_error << ",\n";
    out << "      \"selected_swaption_vol_bump_error\": "
        << row.selected_swaption_vol_bump_error << ",\n";
    out << "      \"collateralization_mode\": \""
        << json_escape(row.csa_stats.collateralization_mode) << "\",\n";
    out << "      \"margin_call_convention\": \""
        << json_escape(row.csa_stats.margin_call_convention) << "\",\n";
    out << "      \"margin_period_of_risk_years\": "
        << row.csa_stats.margin_period_of_risk_years << ",\n";
    out << "      \"margin_call_frequency_years\": "
        << row.csa_stats.margin_call_frequency_years << ",\n";
    out << "      \"counterparty_threshold\": "
        << row.csa_stats.counterparty_threshold << ",\n";
    out << "      \"own_threshold\": " << row.csa_stats.own_threshold
        << ",\n";
    out << "      \"counterparty_mta\": "
        << row.csa_stats.counterparty_mta << ",\n";
    out << "      \"own_mta\": " << row.csa_stats.own_mta << ",\n";
    out << "      \"counterparty_independent_amount\": "
        << row.csa_stats.counterparty_independent_amount << ",\n";
    out << "      \"own_independent_amount\": "
        << row.csa_stats.own_independent_amount << ",\n";
    out << "      \"collateral_rate\": " << row.csa_stats.collateral_rate
        << ",\n";
    out << "      \"collateral_spread\": "
        << row.csa_stats.collateral_spread << ",\n";
    out << "      \"rehypothecation_allowed\": "
        << (row.csa_stats.rehypothecation_allowed ? "true" : "false")
        << ",\n";
    out << "      \"num_uncollateralized_netting_sets\": "
        << row.csa_stats.num_uncollateralized_netting_sets << ",\n";
    out << "      \"num_vm_netting_sets\": "
        << row.csa_stats.num_vm_netting_sets << ",\n";
    out << "      \"num_vm_ia_netting_sets\": "
        << row.csa_stats.num_vm_ia_netting_sets << ",\n";
    out << "      \"avg_margin_period_of_risk_years\": "
        << row.csa_stats.avg_margin_period_of_risk_years << ",\n";
    out << "      \"p95_margin_period_of_risk_years\": "
        << row.csa_stats.p95_margin_period_of_risk_years << ",\n";
    out << "      \"csa_stats\": ";
    write_csa_json(out, row.csa_stats);
    out << ",\n";
    out << "      \"workload\": ";
    write_shape_json(out, row.workload_shape);
    out << ",\n";
    out << "      \"compression_stats\": {";
    out << "\"enabled\":"
        << (row.compression_stats.enabled ? "true" : "false") << ",";
    out << "\"raw_cashflows\":" << row.compression_stats.raw_cashflows
        << ",";
    out << "\"compressed_cashflows\":"
        << row.compression_stats.compressed_cashflows << ",";
    out << "\"compression_ratio\":"
        << row.compression_stats.compression_ratio << ",";
    out << "\"raw_forward_cashflow_visits\":"
        << row.compression_stats.raw_forward_cashflow_visits << ",";
    out << "\"compressed_forward_cashflow_visits\":"
        << row.compression_stats.compressed_forward_cashflow_visits << ",";
    out << "\"raw_reverse_scatter_ops\":"
        << row.compression_stats.raw_reverse_scatter_ops << ",";
    out << "\"compressed_reverse_scatter_ops\":"
        << row.compression_stats.compressed_reverse_scatter_ops << ",";
    out << "\"compile_overhead_ms\":"
        << row.compression_stats.compile_overhead_ms << ",";
    out << "\"compression_validation_mode\":\""
        << json_escape(row.compression_stats.validation_mode) << "\",";
    out << "\"compression_value_max_abs_diff\":"
        << row.compression_stats.value_max_abs_diff << ",";
    out << "\"compression_gradient_max_abs_diff\":"
        << row.compression_stats.gradient_max_abs_diff;
    out << "},\n";
    out << "      \"scheduling_stats\": {";
    out << "\"policy\":\""
        << json_escape(thread_scheduling_policy_name(
               row.scheduling_stats.policy))
        << "\",";
    out << "\"thread_count\":" << row.scheduling_stats.thread_count
        << ",";
    out << "\"thread_cost_min\":"
        << row.scheduling_stats.min_estimated_thread_cost << ",";
    out << "\"thread_cost_max\":"
        << row.scheduling_stats.max_estimated_thread_cost << ",";
    out << "\"thread_cost_mean\":"
        << row.scheduling_stats.mean_estimated_thread_cost << ",";
    out << "\"thread_cost_imbalance_ratio\":"
        << row.scheduling_stats.imbalance_ratio << ",";
    out << "\"thread_costs\":";
    write_vector_json(out, row.scheduling_stats.estimated_thread_costs);
    out << "},\n";
    out << "      \"timings\": {";
    out << "\"compile_ms\":" << row.compile_ms << ",";
    out << "\"setup_ms\":" << row.setup_ms << ",";
    out << "\"normal_generation_ms\":" << row.normal_generation_ms << ",";
    out << "\"path_kernel_ms\":" << row.path_kernel_ms << ",";
    out << "\"reverse_ms\":" << row.reverse_ms << ",";
    out << "\"reduction_ms\":" << row.reduction_ms << ",";
    out << "\"chain_rule_ms\":" << row.chain_rule_ms << ",";
    out << "\"total_ms\":" << row.total_ms << ",";
    out << "\"cold_total_ms\":" << row.cold_total_ms << ",";
    out << "\"warm_min_ms\":" << row.warm_min_ms << ",";
    out << "\"warm_median_ms\":" << row.warm_median_ms << ",";
    out << "\"warm_mean_ms\":" << row.warm_mean_ms << ",";
    out << "\"warm_std_ms\":" << row.warm_std_ms << ",";
    out << "\"warm_p95_ms\":" << row.warm_p95_ms << ",";
    out << "\"warm_p99_ms\":" << row.warm_p99_ms << ",";
    out << "\"warm_max_ms\":" << row.warm_max_ms << ",";
    out << "\"validation_ms\":" << row.validation_ms << ",";
    out << "\"prepared_min_ms\":" << row.prepared_min_ms << ",";
    out << "\"prepared_median_ms\":" << row.prepared_median_ms << ",";
    out << "\"prepared_mean_ms\":" << row.prepared_mean_ms << ",";
    out << "\"prepared_std_ms\":" << row.prepared_std_ms << ",";
    out << "\"prepared_p95_ms\":" << row.prepared_p95_ms << ",";
    out << "\"prepared_p99_ms\":" << row.prepared_p99_ms << ",";
    out << "\"prepared_max_ms\":" << row.prepared_max_ms << ",";
    out << "\"prepared_includes_normals\":"
        << (row.prepared_includes_normals ? "true" : "false");
    out << "},\n";
    out << "      \"correctness\": {";
    out << "\"validation_mode\":\"" << json_escape(row.validation_mode)
        << "\",";
    out << "\"reference_method\":\"" << json_escape(row.reference_method)
        << "\",";
    out << "\"cva_abs_diff_vs_reference\":"
        << row.cva_abs_diff_vs_reference << ",";
    out << "\"dva_abs_diff_vs_reference\":"
        << row.dva_abs_diff_vs_reference << ",";
    out << "\"bva_abs_diff_vs_reference\":"
        << row.bva_abs_diff_vs_reference << ",";
    out << "\"value_abs_diff\":" << row.value_abs_diff << ",";
    out << "\"epe_profile_max_abs_diff\":"
        << row.epe_profile_max_abs_diff << ",";
    out << "\"ene_profile_max_abs_diff\":"
        << row.ene_profile_max_abs_diff << ",";
    out << "\"gradient_max_abs_diff\":"
        << row.gradient_max_abs_diff_vs_reference << ",";
    out << "\"quote_gradient_max_abs_diff\":"
        << row.quote_gradient_max_abs_diff << ",";
    out << "\"selected_ois_quote_bump_error\":"
        << row.selected_ois_quote_bump_error << ",";
    out << "\"selected_projection_quote_bump_error\":"
        << row.selected_projection_quote_bump_error << ",";
    out << "\"selected_credit_spread_bump_error\":"
        << row.selected_credit_spread_bump_error << ",";
    out << "\"selected_swaption_vol_bump_error\":"
        << row.selected_swaption_vol_bump_error;
    out << "},\n";
    out << "      \"bermudan_diagnostics\": {";
    out << "\"exercise_model\":\""
        << json_escape(row.bermudan_stats.exercise_model) << "\",";
    out << "\"bermudan_exercise_dates\":"
        << row.bermudan_stats.exercise_dates << ",";
    out << "\"bermudan_avg_exercise_probability\":"
        << row.bermudan_stats.avg_exercise_probability << ",";
    out << "\"bermudan_max_near_boundary_fraction\":"
        << row.bermudan_stats.max_near_boundary_fraction << ",";
    out << "\"bermudan_reference_value_abs_diff\":"
        << row.bermudan_stats.reference_value_abs_diff << ",";
    out << "\"exercise_probability_by_date\":";
    write_vector_json(out,
                      row.bermudan_stats.exercise_probability_by_date);
    out << ",";
    out << "\"continuation_value_mean_by_date\":";
    write_vector_json(out,
                      row.bermudan_stats.continuation_value_mean_by_date);
    out << ",";
    out << "\"intrinsic_value_mean_by_date\":";
    write_vector_json(out,
                      row.bermudan_stats.intrinsic_value_mean_by_date);
    out << ",";
    out << "\"near_boundary_path_fraction_by_date\":";
    write_vector_json(out,
                      row.bermudan_stats.near_boundary_path_fraction_by_date);
    out << "},\n";
    out << "      \"options\": {";
    out << "\"preset\":\"" << json_escape(options.preset) << "\",";
    out << "\"methods\":\"" << json_escape(options.methods) << "\",";
    out << "\"xva_mode\":\"" << json_escape(row.xva_mode) << "\",";
    out << "\"repetitions\":" << options.repetitions << ",";
    out << "\"compression_policy\":\"" << json_escape(row.compression_policy)
        << "\",";
    out << "\"cashflow_compression_policy\":\""
        << json_escape(row.compression_policy) << "\",";
    out << "\"scheduling_policy\":\"" << json_escape(row.scheduling_policy)
        << "\",";
    out << "\"exposure_workspace_policy\":\""
        << json_escape(row.exposure_workspace_policy) << "\",";
    out << "\"prepared\":" << (options.prepared ? "true" : "false") << ",";
    out << "\"warmup_runs\":" << options.warmup_runs << ",";
    out << "\"timed_runs\":" << options.timed_runs << ",";
    out << "\"include_normal_generation\":"
        << (options.include_normal_generation ? "true" : "false") << ",";
    out << "\"credit_curve\":\""
        << json_escape(options.credit_curve_mode) << "\",";
    out << "\"rate_curves\":\"" << json_escape(options.rate_curve_mode)
        << "\",";
    out << "\"validation_mode\":\"" << json_escape(options.validation_mode)
        << "\"";
    out << "},\n";
    out << "      \"prepared_samples_ms\": ";
    write_vector_json(out, row.prepared_samples_ms);
    out << ",\n";
    out << "      \"warm_samples_ms\": ";
    write_vector_json(out, row.prepared_samples_ms);
    out << ",\n";
    out << "      \"outputs\": {";
    out << "\"cva\":" << row.cva << ",";
    out << "\"dva\":" << row.dva << ",";
    out << "\"bva\":" << row.bva << ",";
    out << "\"ois_quote_gradients\":";
    write_vector_json(out, row.ois_quote_gradients);
    out << ",";
    out << "\"projection_3m_quote_gradients\":";
    write_vector_json(out, row.projection_3m_quote_gradients);
    out << ",";
    out << "\"projection_6m_quote_gradients\":";
    write_vector_json(out, row.projection_6m_quote_gradients);
    out << ",";
    out << "\"counterparty_credit_spread_gradients\":";
    write_vector_json(out, row.counterparty_credit_spread_gradients);
    out << ",";
    out << "\"own_credit_spread_gradients\":";
    write_vector_json(out, row.own_credit_spread_gradients);
    out << ",";
    out << "\"gradients\":";
    write_vector_json(out, row.gradients);
    out << "}\n";
    out << "    }" << (i + 1 == rows.size() ? "\n" : ",\n");
  }
  out << "  ]\n";
  out << "}\n";
}

void write_benchmark_csv(std::ostream& out,
                         const std::vector<MethodRow>& rows) {
  write_csv_header(out);
  for (const MethodRow& row : rows) {
    write_csv_row(out, row);
  }
}

}  // namespace xva_bench
