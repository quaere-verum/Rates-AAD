#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "benchmarks/support/xva_benchmark_artifacts.hpp"
#include "benchmarks/support/xva_book_factory.hpp"
#include "rates/curves/ibor_bootstrap.hpp"
#include "rates/curves/multi_curve.hpp"
#include "rates/curves/ois_bootstrap.hpp"
#include "rates/engines/compiled/compiled_xva_options.hpp"
#include "rates/models/hull_white_calibration.hpp"
#include "rates/xva/xva_config.hpp"

namespace xva_bench {

struct ComparisonOptions {
  std::size_t paths = 10000;
  std::size_t threads = 0;
  std::size_t risk_factors = 16;
  std::size_t exposure_dates = 10;
  std::string book = "mixed_netting_small";
  std::string methods = "fresh_tape,compiled";
  int repetitions = 3;
  std::uint64_t seed = 20260514;
  std::string output;
  std::string output_csv;
  std::string output_json;
  double bump_size = 1.0e-4;
  std::string preset = "quick";
  rates::XvaMode mode = rates::XvaMode::BilateralFirstToDefault;
  bool prepared = false;
  std::size_t warmup_runs = 3;
  std::size_t timed_runs = 30;
  bool include_normal_generation = true;
  std::string credit_curve_mode = "flat";
  std::string rate_curve_mode = "single";
  std::string validation_mode = "none";
  rates::CashflowCompressionPolicy cashflow_compression_policy =
      rates::CashflowCompressionPolicy::Conservative;
  rates::ThreadSchedulingPolicy scheduling_policy =
      rates::ThreadSchedulingPolicy::StaticEqualPathRanges;
  std::string exposure_workspace_policy = "auto";
};

struct MethodRow {
  std::string experiment;
  std::string book_name;
  std::string method;
  std::string xva_mode;
  std::size_t seed;
  std::size_t num_paths = 0;
  std::size_t num_threads = 0;
  std::size_t num_trades = 0;
  std::size_t num_swaps = 0;
  std::size_t num_european_swaptions = 0;
  std::size_t num_bermudans = 0;
  std::size_t num_netting_sets = 1;
  std::size_t num_exposure_dates = 0;
  std::size_t num_risk_factors = 0;
  double setup_seconds = 0.0;
  double calibration_seconds = 0.0;
  double book_setup_seconds = 0.0;
  double run_seconds = 0.0;
  double total_seconds = 0.0;
  double median_run_seconds = 0.0;
  double rng_seconds = 0.0;
  double forward_seconds = 0.0;
  double discount_factor_seconds = 0.0;
  double exposure_seconds = 0.0;
  double reverse_seconds = 0.0;
  double gradient_accum_seconds = 0.0;
  double reduction_seconds = 0.0;
  double compile_ms = 0.0;
  double setup_ms = 0.0;
  double normal_generation_ms = 0.0;
  double path_kernel_ms = 0.0;
  double reverse_ms = 0.0;
  double reduction_ms = 0.0;
  double chain_rule_ms = 0.0;
  double total_ms = 0.0;
  double cold_total_ms = 0.0;
  double warm_min_ms = 0.0;
  double warm_median_ms = 0.0;
  double warm_mean_ms = 0.0;
  double warm_std_ms = 0.0;
  double warm_p95_ms = 0.0;
  double warm_p99_ms = 0.0;
  double warm_max_ms = 0.0;
  double validation_ms = 0.0;
  double prepared_min_ms = 0.0;
  double prepared_median_ms = 0.0;
  double prepared_mean_ms = 0.0;
  double prepared_std_ms = 0.0;
  double prepared_p95_ms = 0.0;
  double prepared_p99_ms = 0.0;
  double prepared_max_ms = 0.0;
  bool prepared_includes_normals = true;
  std::string rate_curve_mode = "single";
  std::string rate_curve_bootstrap = "single curve par swap bootstrap";
  std::string validation_mode = "none";
  std::string compression_policy = "conservative";
  std::string scheduling_policy = "static";
  std::string exposure_workspace_policy = "dense";
  std::string dominant_runtime_component;
  double dominant_runtime_seconds = 0.0;
  double calibrated_mean_reversion = 0.0;
  double calibrated_sigma_mean = 0.0;
  double risk_free_value = 0.0;
  double cva = 0.0;
  double dva = 0.0;
  double bva = 0.0;
  double gradient_l1 = 0.0;
  double gradient_l2 = 0.0;
  double gradient_linf = 0.0;
  double par_quote_gradient_l1 = 0.0;
  double par_quote_gradient_linf = 0.0;
  std::string ois_quote_risk_status = "inactive_single_curve";
  double ois_quote_gradient_l1 = 0.0;
  double ois_quote_gradient_linf = 0.0;
  std::string projection_quote_risk_status = "inactive_simplified_projection";
  double projection_3m_quote_gradient_l1 = 0.0;
  double projection_3m_quote_gradient_linf = 0.0;
  double projection_6m_quote_gradient_l1 = 0.0;
  double projection_6m_quote_gradient_linf = 0.0;
  double swaption_vol_gradient_l1 = 0.0;
  double swaption_vol_gradient_linf = 0.0;
  double credit_spread_gradient_counterparty = 0.0;
  double credit_spread_gradient_own = 0.0;
  std::size_t credit_pillar_count = 0;
  double counterparty_credit_spread_gradient_l1 = 0.0;
  double counterparty_credit_spread_gradient_linf = 0.0;
  double own_credit_spread_gradient_l1 = 0.0;
  double own_credit_spread_gradient_linf = 0.0;
  double selected_par_quote_bump_error = 0.0;
  double selected_ois_quote_bump_error = 0.0;
  double selected_projection_quote_bump_error = 0.0;
  double selected_swaption_vol_bump_error = 0.0;
  double selected_credit_spread_bump_error = 0.0;
  double selected_counterparty_credit_pillar_bump_error = 0.0;
  double selected_own_credit_pillar_bump_error = 0.0;
  std::string reference_method;
  double cva_abs_diff_vs_reference = 0.0;
  double dva_abs_diff_vs_reference = 0.0;
  double bva_abs_diff_vs_reference = 0.0;
  double gradient_max_abs_diff_vs_reference = 0.0;
  double value_abs_diff = 0.0;
  double epe_profile_max_abs_diff = 0.0;
  double ene_profile_max_abs_diff = 0.0;
  double quote_gradient_max_abs_diff = 0.0;
  double paths_per_second = 0.0;
  double path_trades_per_second = 0.0;
  double path_trade_exposure_evals_per_second = 0.0;
  std::vector<double> gradients;
  std::vector<double> epe_profile;
  std::vector<double> ene_profile;
  std::vector<double> par_quote_gradients;
  std::vector<double> ois_quote_gradients;
  std::vector<double> projection_3m_quote_gradients;
  std::vector<double> projection_6m_quote_gradients;
  std::vector<double> swaption_vol_gradients;
  std::vector<double> counterparty_credit_spread_gradients;
  std::vector<double> own_credit_spread_gradients;
  std::vector<double> prepared_samples_ms;
  WorkloadShapeStats workload_shape;
  CompressionStats compression_stats;
  SchedulingStats scheduling_stats;
  CsaStats csa_stats;
  BermudanExerciseStats bermudan_stats;
};

void fill_kernel_timing(MethodRow& row, const mc::KernelTimingStats& timing);
std::vector<std::string> split_csv_list(const std::string& text);
std::size_t parse_size(const std::string& text);
double parse_bp(const std::string& text);
rates::XvaMode parse_xva_mode(const std::string& text);
const char* xva_mode_name(rates::XvaMode mode);
const char* compiled_event_time_method_label();
const char* compiled_avx512_method_label();
const char* compiled_avx2_method_label();
const char* compiled_avx2_partitioned_method_label();
const char* cashflow_compression_policy_name(
    rates::CashflowCompressionPolicy policy);
const char* thread_scheduling_policy_name(
    rates::ThreadSchedulingPolicy policy);
const char* exposure_workspace_policy_name(
    rates::ExposureWorkspacePolicy policy);
rates::ExposureWorkspacePolicy resolve_exposure_workspace_policy(
    const ComparisonOptions& options);
void apply_preset(ComparisonOptions& options);
ComparisonOptions parse_options(int argc, char** argv);
void apply_workload_family_defaults(ComparisonOptions& options);
std::vector<double> make_exposure_times(std::size_t count, double max_maturity);
bool suffix_number(const std::string& text,
                   const std::string& prefix,
                   std::size_t& value);
std::size_t netting_set_count_for_book(const std::string& book);
MixedXvaSpec spec_for_book(const ComparisonOptions& options);
bool methods_need_partitioned_books(const std::string& methods);
bool skip_expensive_market_bump_checks(const ComparisonOptions& options);
void refresh_max_steps(MixedXvaBook& book);
MixedXvaBook make_market_mixed_xva_book(
    const MixedXvaSpec& spec,
    const std::vector<double>& exposure_times,
    const rates::CurveDefinition& curve,
    const rates::ShortRateModel& model);
std::vector<MixedXvaBook> partition_netting_books(const MixedXvaBook& book,
                                                  std::size_t netting_sets);
void set_workload_netting_set(rates::CompiledRatesWorkload& workload,
                              std::uint32_t netting_set_id);
void assign_netting_set_ids(MixedXvaBook& book,
                            std::size_t netting_sets,
                            const std::string& book_name);
rates::XvaConfig make_xva_config(const std::vector<double>& exposure_times,
                                 const rates::CreditSpreadInputs& credit,
                                 rates::XvaMode mode);
rates::CreditSpreadCurveInputs make_credit_spread_curve_inputs(
    const std::vector<double>& exposure_times,
    const rates::CreditSpreadInputs& credit);
rates::XvaConfig make_xva_config(const std::vector<double>& exposure_times,
                                 const rates::CreditSpreadCurveInputs& credit,
                                 rates::XvaMode mode);
rates::OisQuoteInputs make_ois_quote_inputs(
    const rates::ParSwapMarketQuotes& quotes);
rates::IborSwapQuoteInputs make_ibor_quote_inputs(
    const rates::ParSwapMarketQuotes& quotes,
    double tenor_years,
    double basis_spread);
rates::MultiCurveDefinition make_simplified_multi_curve(
    const rates::OisQuoteInputs& ois_quotes,
    const rates::IborSwapQuoteInputs& projection_3m_quotes,
    const rates::IborSwapQuoteInputs& projection_6m_quotes);
void apply_csa_workload_terms(rates::XvaConfig& config,
                              const std::string& book,
                              std::size_t netting_set_count);
double gradient_l2(const std::vector<double>& gradients);
double gradient_linf(const std::vector<double>& gradients);

}  // namespace xva_bench
