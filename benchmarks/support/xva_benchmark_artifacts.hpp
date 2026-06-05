#pragma once

#include <cstddef>
#include <cstdint>
#include <ostream>
#include <string>
#include <vector>

#include "rates/engines/compiled/compiled_xva_options.hpp"
#include "rates/xva/xva_config.hpp"
#include "util/cpu_features.hpp"

namespace rates {
struct XvaBookDefinition;
}  // namespace rates

namespace xva_bench {

struct ComparisonOptions;
struct MethodRow;
struct MixedXvaBook;

struct WorkloadShapeStats {
  std::string book_name;

  std::size_t product_count = 0;
  std::size_t swap_count = 0;
  std::size_t european_swaption_count = 0;
  std::size_t bermudan_count = 0;

  std::size_t cashflow_count = 0;
  std::size_t event_count = 0;
  std::size_t exposure_count = 0;
  std::size_t netting_set_count = 0;
  std::size_t active_input_count = 0;

  double avg_trades_per_netting_set = 0.0;
  double p50_trades_per_netting_set = 0.0;
  double p95_trades_per_netting_set = 0.0;
  std::size_t max_trades_per_netting_set = 0;

  double avg_cashflows_per_product = 0.0;
  double p95_cashflows_per_product = 0.0;
  std::size_t max_cashflows_per_product = 0;

  std::uint64_t estimated_product_exposure_visits = 0;
  std::uint64_t estimated_cashflow_visits = 0;
  std::uint64_t estimated_reverse_scatter_ops = 0;
  std::size_t workspace_bytes = 0;
};

struct CompressionStats {
  bool enabled = false;
  std::string validation_mode = "none";
  std::size_t raw_cashflows = 0;
  std::size_t compressed_cashflows = 0;
  double compression_ratio = 1.0;

  std::uint64_t raw_forward_cashflow_visits = 0;
  std::uint64_t compressed_forward_cashflow_visits = 0;

  std::uint64_t raw_reverse_scatter_ops = 0;
  std::uint64_t compressed_reverse_scatter_ops = 0;

  double compile_overhead_ms = 0.0;
  double value_max_abs_diff = 0.0;
  double gradient_max_abs_diff = 0.0;
};

struct SchedulingStats {
  rates::ThreadSchedulingPolicy policy =
      rates::ThreadSchedulingPolicy::StaticEqualPathRanges;
  std::size_t thread_count = 0;
  double min_estimated_thread_cost = 0.0;
  double max_estimated_thread_cost = 0.0;
  double mean_estimated_thread_cost = 0.0;
  double imbalance_ratio = 0.0;
  std::vector<double> estimated_thread_costs;
};

struct CsaStats {
  bool mixed = false;
  std::string collateralization_mode = "Uncollateralized";
  std::string margin_call_convention = "Symmetric";

  double margin_period_of_risk_years = 0.0;
  double margin_call_frequency_years = 0.0;
  double counterparty_threshold = 0.0;
  double own_threshold = 0.0;
  double counterparty_mta = 0.0;
  double own_mta = 0.0;
  double counterparty_independent_amount = 0.0;
  double own_independent_amount = 0.0;
  double collateral_rate = 0.0;
  double collateral_spread = 0.0;
  bool rehypothecation_allowed = false;

  std::size_t num_uncollateralized_netting_sets = 0;
  std::size_t num_vm_netting_sets = 0;
  std::size_t num_vm_ia_netting_sets = 0;
  double avg_margin_period_of_risk_years = 0.0;
  double p95_margin_period_of_risk_years = 0.0;
};

struct BermudanExerciseStats {
  std::string exercise_model =
      "Frozen LSM-style exercise policy; benchmark diagnostic only";
  std::size_t exercise_dates = 0;
  double avg_exercise_probability = 0.0;
  double max_near_boundary_fraction = 0.0;
  double reference_value_abs_diff = 0.0;
  std::vector<double> exercise_probability_by_date;
  std::vector<double> continuation_value_mean_by_date;
  std::vector<double> intrinsic_value_mean_by_date;
  std::vector<double> near_boundary_path_fraction_by_date;
};

WorkloadShapeStats compute_workload_shape_stats(const MixedXvaBook& book,
                                                const std::string& book_name);
WorkloadShapeStats compute_workload_shape_stats(
    const rates::XvaBookDefinition& book);

CompressionStats compute_compression_stats(
    const MixedXvaBook& book,
    const std::vector<double>& exposure_times,
    rates::CashflowCompressionPolicy policy);

double estimate_netting_book_cost(const MixedXvaBook& book,
                                  const rates::XvaConfig* config = nullptr);
std::vector<std::vector<std::size_t>> make_cost_weighted_netting_groups(
    const std::vector<MixedXvaBook>& books,
    std::size_t thread_count,
    const rates::XvaConfig* config = nullptr);
SchedulingStats compute_scheduling_stats(
    const std::vector<MixedXvaBook>& books,
    std::size_t thread_count,
    rates::ThreadSchedulingPolicy policy,
    const rates::XvaConfig* config = nullptr);
CsaStats compute_csa_stats(const rates::XvaConfig& config,
                           std::size_t netting_set_count);
BermudanExerciseStats compute_bermudan_exercise_stats(
    const MixedXvaBook& book,
    std::size_t paths,
    std::uint64_t seed);

void write_benchmark_json(std::ostream& out,
                          const ComparisonOptions& options,
                          const std::vector<MethodRow>& rows,
                          const util::CpuFeatures& cpu_features,
                          std::size_t thread_count);

void write_benchmark_csv(std::ostream& out,
                         const std::vector<MethodRow>& rows);

}  // namespace xva_bench
