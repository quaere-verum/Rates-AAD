#include "benchmarks/support/xva_method_config.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <sstream>
#include <stdexcept>
#include <thread>

#include "rates/xva/credit_curve.hpp"

namespace xva_bench {

void fill_kernel_timing(MethodRow& row, const mc::KernelTimingStats& timing) {
  row.rng_seconds = timing.rng_fill_seconds;
  row.forward_seconds = timing.forward_seconds;
  row.discount_factor_seconds = timing.discount_factor_seconds;
  row.exposure_seconds = timing.exposure_seconds;
  row.reverse_seconds = timing.reverse_seconds;
  row.gradient_accum_seconds = timing.accumulate_seconds;
  row.reduction_seconds = timing.merge_seconds;

  const auto consider = [&](const char* component, double seconds) {
    if (seconds > row.dominant_runtime_seconds) {
      row.dominant_runtime_component = component;
      row.dominant_runtime_seconds = seconds;
    }
  };
  consider("rng", row.rng_seconds);
  consider("forward", row.forward_seconds);
  consider("discount_factor", row.discount_factor_seconds);
  consider("exposure", row.exposure_seconds);
  consider("reverse", row.reverse_seconds);
  consider("gradient_accum", row.gradient_accum_seconds);
  consider("reduction", row.reduction_seconds);
}

std::vector<std::string> split_csv_list(const std::string& text) {
  std::vector<std::string> values;
  std::stringstream stream(text);
  std::string item;
  while (std::getline(stream, item, ',')) {
    if (!item.empty()) {
      values.push_back(item);
    }
  }
  return values;
}

std::size_t parse_size(const std::string& text) {
  std::size_t multiplier = 1;
  std::string value = text;
  if (!value.empty()) {
    const char suffix = static_cast<char>(std::tolower(value.back()));
    if (suffix == 'k' || suffix == 'm') {
      multiplier = suffix == 'k' ? 1000 : 1000000;
      value.pop_back();
    }
  }
  return static_cast<std::size_t>(std::stoull(value)) * multiplier;
}

double parse_bp(const std::string& text) {
  return std::stod(text) * 1.0e-4;
}

bool parse_bool(const std::string& text) {
  std::string value = text;
  std::transform(value.begin(), value.end(), value.begin(),
                 [](unsigned char ch) {
                   return static_cast<char>(std::tolower(ch));
                 });
  if (value == "true" || value == "1" || value == "yes" ||
      value == "on") {
    return true;
  }
  if (value == "false" || value == "0" || value == "no" ||
      value == "off") {
    return false;
  }
  throw std::invalid_argument("expected boolean value, got: " + text);
}

rates::CashflowCompressionPolicy parse_cashflow_compression_policy(
    const std::string& text) {
  if (text == "off") {
    return rates::CashflowCompressionPolicy::Off;
  }
  if (text == "none") {
    return rates::CashflowCompressionPolicy::Off;
  }
  if (text == "conservative") {
    return rates::CashflowCompressionPolicy::Conservative;
  }
  if (text == "aggressive-safe" || text == "aggressive_safe") {
    return rates::CashflowCompressionPolicy::AggressiveSafe;
  }
  throw std::invalid_argument("unknown cashflow compression policy: " + text);
}

rates::ThreadSchedulingPolicy parse_thread_scheduling_policy(
    const std::string& text) {
  if (text == "static" || text == "equal-path-ranges" ||
      text == "static-equal-path-ranges") {
    return rates::ThreadSchedulingPolicy::StaticEqualPathRanges;
  }
  if (text == "cost-weighted" || text == "cost_weighted" ||
      text == "cost-weighted-netting-sets") {
    return rates::ThreadSchedulingPolicy::CostWeightedNettingSets;
  }
  if (text == "cost-weighted-products" ||
      text == "cost_weighted_products") {
    return rates::ThreadSchedulingPolicy::CostWeightedProducts;
  }
  if (text == "hybrid" || text == "cost-weighted-hybrid" ||
      text == "cost_weighted_hybrid") {
    return rates::ThreadSchedulingPolicy::CostWeightedHybrid;
  }
  throw std::invalid_argument("unknown thread scheduling policy: " + text);
}

rates::ExposureWorkspacePolicy parse_exposure_workspace_policy(
    const std::string& text) {
  if (text == "dense") {
    return rates::ExposureWorkspacePolicy::Dense;
  }
  if (text == "sparse" || text == "sparse-active" ||
      text == "sparse_active") {
    return rates::ExposureWorkspacePolicy::SparseActive;
  }
  throw std::invalid_argument("unknown exposure workspace policy: " + text);
}

rates::XvaMode parse_xva_mode(const std::string& text) {
  if (text == "bilateral" || text == "BilateralFirstToDefault") {
    return rates::XvaMode::BilateralFirstToDefault;
  }
  if (text == "unilateral_cva" || text == "UnilateralCva") {
    return rates::XvaMode::UnilateralCva;
  }
  if (text == "unilateral_dva" || text == "UnilateralDva") {
    return rates::XvaMode::UnilateralDva;
  }
  throw std::invalid_argument("unknown xVA mode: " + text);
}

const char* xva_mode_name(rates::XvaMode mode) {
  switch (mode) {
    case rates::XvaMode::UnilateralCva:
      return "UnilateralCva";
    case rates::XvaMode::UnilateralDva:
      return "UnilateralDva";
    case rates::XvaMode::BilateralFirstToDefault:
      return "BilateralFirstToDefault";
  }
  return "Unknown";
}

const char* compiled_event_time_method_label() {
#if defined(RATES_AAD_ENABLE_AVX2)
  return "Compiled AVX2 batch-4 multi-netting";
#else
  return "Compiled scalar";
#endif
}

const char* compiled_avx512_method_label() {
  return "Compiled AVX-512 batch-8";
}

const char* compiled_avx2_method_label() {
  return "Compiled AVX2 batch-4 multi-netting";
}

const char* compiled_avx2_partitioned_method_label() {
  return "Compiled AVX2 batch-4 partitioned";
}

const char* cashflow_compression_policy_name(
    rates::CashflowCompressionPolicy policy) {
  switch (policy) {
    case rates::CashflowCompressionPolicy::Off:
      return "off";
    case rates::CashflowCompressionPolicy::Conservative:
      return "conservative";
    case rates::CashflowCompressionPolicy::AggressiveSafe:
      return "aggressive-safe";
  }
  return "unknown";
}

const char* thread_scheduling_policy_name(
    rates::ThreadSchedulingPolicy policy) {
  switch (policy) {
    case rates::ThreadSchedulingPolicy::StaticEqualPathRanges:
      return "static";
    case rates::ThreadSchedulingPolicy::CostWeightedNettingSets:
      return "cost-weighted";
    case rates::ThreadSchedulingPolicy::CostWeightedProducts:
      return "cost-weighted-products";
    case rates::ThreadSchedulingPolicy::CostWeightedHybrid:
      return "hybrid";
  }
  return "unknown";
}

const char* exposure_workspace_policy_name(
    rates::ExposureWorkspacePolicy policy) {
  switch (policy) {
    case rates::ExposureWorkspacePolicy::Dense:
      return "dense";
    case rates::ExposureWorkspacePolicy::SparseActive:
      return "sparse-active";
  }
  return "unknown";
}

rates::ExposureWorkspacePolicy resolve_exposure_workspace_policy(
    const ComparisonOptions& options) {
  if (options.exposure_workspace_policy != "auto") {
    return parse_exposure_workspace_policy(options.exposure_workspace_policy);
  }
  if (options.book == "sparse_netting_50k" ||
      options.book == "skewed_netting_50k" ||
      options.book == "mixed_production_csa_50k" ||
      options.book == "csa_mixed_agreements_50k") {
    return rates::ExposureWorkspacePolicy::SparseActive;
  }
  return rates::ExposureWorkspacePolicy::Dense;
}

bool is_csa_workload_book(const std::string& book) {
  return book == "csa_uncollateralized_10k" ||
         book == "csa_vm_symmetric_10k" ||
         book == "csa_vm_thresholded_10k" ||
         book == "csa_vm_mpor_10k" ||
         book == "csa_mixed_agreements_50k" ||
         book == "mixed_production_csa_50k";
}

void apply_preset(ComparisonOptions& options) {
  if (options.preset == "quick") {
    options.paths = 10000;
    options.risk_factors = 16;
    options.exposure_dates = 10;
    options.book = "mixed_netting_small";
    options.methods =
#ifdef RATES_AAD_ENABLE_SAVINE_AAD
        "fresh_tape,savine_aad,savine_aad_optimized,compiled_avx2_batch4_partitioned,compiled";
#else
        "fresh_tape,compiled_avx2_batch4_partitioned,compiled";
#endif
    options.repetitions = 3;
    options.validation_mode = "common_random_bump";
  } else if (options.preset == "validation") {
    options.paths = 10000;
    options.risk_factors = 16;
    options.exposure_dates = 10;
    options.book = "mixed_netting_small";
    options.methods =
#ifdef RATES_AAD_ENABLE_SAVINE_AAD
        "bump,fresh_tape,savine_aad,savine_aad_optimized,compiled_avx2_batch4_partitioned,compiled";
#else
        "bump,fresh_tape,compiled_avx2_batch4_partitioned,compiled";
#endif
    options.repetitions = 3;
    options.validation_mode = "common_random_bump";
  } else if (options.preset == "full") {
    options.paths = 100000;
    options.risk_factors = 64;
    options.exposure_dates = 30;
    options.book = "mixed_netting_100";
    options.methods =
#ifdef RATES_AAD_ENABLE_SAVINE_AAD
        "bump,fresh_tape,savine_aad,savine_aad_optimized,compiled_avx2_batch4_partitioned,compiled";
#else
        "bump,fresh_tape,compiled_avx2_batch4_partitioned,compiled";
#endif
    options.repetitions = 5;
    options.validation_mode = "scalar_reference";
  } else if (options.preset == "stress") {
    options.paths = 1000000;
    options.risk_factors = 64;
    options.exposure_dates = 30;
    options.book = "mixed_netting_100";
    options.methods = "compiled";
    options.repetitions = 3;
    options.validation_mode = "none";
  } else if (options.preset == "ing_based") {
    options.paths = 3000;
    options.threads = 16;
    options.risk_factors = 64;
    options.exposure_dates = 100;
    options.book = "ing_based";
    options.methods = "compiled";
    options.repetitions = 1;
    options.validation_mode = "none";
  } else if (options.preset == "production_warm_smoke") {
    options.paths = 10000;
    options.risk_factors = 64;
    options.exposure_dates = 50;
    options.book = "mixed_production_medium";
    options.methods = "compiled";
    options.repetitions = 1;
    options.prepared = true;
    options.warmup_runs = 5;
    options.timed_runs = 30;
    options.validation_mode = "none";
  } else if (options.preset == "production_cold_smoke") {
    options.paths = 10000;
    options.risk_factors = 64;
    options.exposure_dates = 50;
    options.book = "mixed_production_medium";
    options.methods = "compiled";
    options.repetitions = 1;
    options.prepared = true;
    options.warmup_runs = 0;
    options.timed_runs = 0;
    options.validation_mode = "none";
  } else if (options.preset == "synthetic_debug") {
    options.paths = 10000;
    options.risk_factors = 16;
    options.exposure_dates = 10;
    options.book = "mixed_netting_small";
    options.methods = "fresh_tape,compiled_scalar,compiled";
    options.repetitions = 3;
    options.validation_mode = "common_random_bump";
  } else if (is_csa_workload_book(options.preset)) {
    options.paths = 10000;
    options.threads = 16;
    options.risk_factors = 64;
    options.exposure_dates =
        options.preset == "csa_mixed_agreements_50k" ? 100 : 50;
    options.book = options.preset;
    options.methods = "compiled";
    options.repetitions = 1;
    options.validation_mode = "none";
  }
}

ComparisonOptions parse_options(int argc, char** argv) {
  ComparisonOptions options;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    const auto require_value = [&](const char* name) -> std::string {
      if (i + 1 >= argc) {
        throw std::invalid_argument(std::string("missing value for ") + name);
      }
      return argv[++i];
    };
    if (arg == "--preset") {
      options.preset = require_value("--preset");
      apply_preset(options);
    } else if (arg == "--paths") {
      options.paths = parse_size(require_value("--paths"));
    } else if (arg == "--threads") {
      options.threads = parse_size(require_value("--threads"));
    } else if (arg == "--risk-factors") {
      options.risk_factors = parse_size(require_value("--risk-factors"));
    } else if (arg == "--exposure-dates") {
      options.exposure_dates = parse_size(require_value("--exposure-dates"));
    } else if (arg == "--book") {
      options.book = require_value("--book");
    } else if (arg == "--methods") {
      options.methods = require_value("--methods");
    } else if (arg == "--repetitions") {
      options.repetitions = static_cast<int>(
          parse_size(require_value("--repetitions")));
    } else if (arg == "--seed") {
      options.seed = static_cast<std::uint64_t>(
          std::stoull(require_value("--seed")));
    } else if (arg == "--output") {
      options.output = require_value("--output");
    } else if (arg == "--output-csv") {
      options.output_csv = require_value("--output-csv");
    } else if (arg == "--output-json") {
      options.output_json = require_value("--output-json");
    } else if (arg == "--bump-size-bp") {
      options.bump_size = parse_bp(require_value("--bump-size-bp"));
    } else if (arg == "--xva-mode") {
      options.mode = parse_xva_mode(require_value("--xva-mode"));
    } else if (arg == "--prepared") {
      if (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0) {
        options.prepared = parse_bool(argv[++i]);
      } else {
        options.prepared = true;
      }
    } else if (arg == "--warmup-runs") {
      options.warmup_runs = parse_size(require_value("--warmup-runs"));
    } else if (arg == "--timed-runs") {
      options.timed_runs = parse_size(require_value("--timed-runs"));
    } else if (arg == "--include-normal-generation") {
      options.include_normal_generation =
          parse_bool(require_value("--include-normal-generation"));
    } else if (arg == "--credit-curve") {
      options.credit_curve_mode = require_value("--credit-curve");
      if (options.credit_curve_mode != "flat" &&
          options.credit_curve_mode != "piecewise") {
        throw std::invalid_argument(
            "unknown credit curve mode: " + options.credit_curve_mode);
      }
    } else if (arg == "--rate-curves") {
      options.rate_curve_mode = require_value("--rate-curves");
      if (options.rate_curve_mode != "single" &&
          options.rate_curve_mode != "multi") {
        throw std::invalid_argument(
            "unknown rate curve mode: " + options.rate_curve_mode);
      }
    } else if (arg == "--validation-mode") {
      options.validation_mode = require_value("--validation-mode");
      if (options.validation_mode != "none" &&
          options.validation_mode != "scalar_reference" &&
          options.validation_mode != "common_random_bump") {
        throw std::invalid_argument(
            "unknown validation mode: " + options.validation_mode);
      }
    } else if (arg == "--cashflow-compression") {
      options.cashflow_compression_policy =
          parse_cashflow_compression_policy(
              require_value("--cashflow-compression"));
    } else if (arg == "--scheduling") {
      options.scheduling_policy =
          parse_thread_scheduling_policy(require_value("--scheduling"));
    } else if (arg == "--exposure-workspace") {
      options.exposure_workspace_policy = require_value("--exposure-workspace");
      if (options.exposure_workspace_policy != "auto") {
        (void)parse_exposure_workspace_policy(
            options.exposure_workspace_policy);
      }
    } else {
      throw std::invalid_argument("unknown argument: " + arg);
    }
  }
  return options;
}

void apply_workload_family_defaults(ComparisonOptions& options) {
  const ComparisonOptions defaults;
  const auto set_if_default = [](auto& field, const auto& default_value,
                                 const auto& value) {
    if (field == default_value) {
      field = value;
    }
  };
  if (options.book == "sparse_netting_1k" ||
      options.book == "sparse_netting_10k" ||
      options.book == "sparse_netting_50k" ||
      options.book == "dense_netting_1k" ||
      options.book == "dense_netting_10k" ||
      options.book == "dense_netting_50k" ||
      options.book == "skewed_netting_50k" ||
      options.book == "swap_heavy_50k") {
    set_if_default(options.exposure_dates, defaults.exposure_dates,
                   std::size_t{30});
    set_if_default(options.risk_factors, defaults.risk_factors,
                   std::size_t{20});
  } else if (options.book == "long_maturity_1k" ||
             options.book == "long_maturity_5k" ||
             options.book == "long_maturity_10k" ||
             options.book == "bermudan_heavy_100" ||
             options.book == "bermudan_heavy_500" ||
             options.book == "bermudan_heavy_1000" ||
             options.book == "bermudan_heavy_2k") {
    set_if_default(options.exposure_dates, defaults.exposure_dates,
                   options.book.rfind("long_maturity_", 0) == 0
                       ? std::size_t{100}
                       : std::size_t{30});
    set_if_default(options.risk_factors, defaults.risk_factors,
                   std::size_t{64});
  } else if (options.book == "swaption_heavy_10k") {
    set_if_default(options.exposure_dates, defaults.exposure_dates,
                   std::size_t{30});
    set_if_default(options.risk_factors, defaults.risk_factors,
                   std::size_t{64});
  } else if (options.book == "mixed_production_small" ||
             options.book == "mixed_production_medium" ||
             options.book == "mixed_production_large" ||
             options.book == "mixed_production_50k" ||
             options.book == "mixed_production_csa_50k") {
    set_if_default(options.exposure_dates, defaults.exposure_dates,
                   std::size_t{60});
    set_if_default(options.risk_factors, defaults.risk_factors,
                   std::size_t{64});
  } else if (options.preset == "production_warm_smoke" ||
             options.preset == "production_cold_smoke") {
    set_if_default(options.exposure_dates, defaults.exposure_dates,
                   std::size_t{50});
    set_if_default(options.risk_factors, defaults.risk_factors,
                   std::size_t{64});
  } else if (options.book == "csa_uncollateralized_10k" ||
             options.book == "csa_vm_symmetric_10k" ||
             options.book == "csa_vm_thresholded_10k" ||
             options.book == "csa_vm_mpor_10k") {
    set_if_default(options.exposure_dates, defaults.exposure_dates,
                   std::size_t{50});
    set_if_default(options.risk_factors, defaults.risk_factors,
                   std::size_t{64});
  } else if (options.book == "csa_mixed_agreements_50k") {
    set_if_default(options.exposure_dates, defaults.exposure_dates,
                   std::size_t{100});
    set_if_default(options.risk_factors, defaults.risk_factors,
                   std::size_t{64});
  }
  if (options.seed == defaults.seed) {
    if (options.book.rfind("sparse_netting_", 0) == 0) {
      options.seed = 1;
    } else if (options.book.rfind("dense_netting_", 0) == 0) {
      options.seed = 2;
    } else if (options.book.rfind("skewed_netting_", 0) == 0) {
      options.seed = 7;
    } else if (options.book.rfind("swap_heavy_", 0) == 0) {
      options.seed = 8;
    } else if (options.book.rfind("swaption_heavy_", 0) == 0) {
      options.seed = 9;
    } else if (options.book.rfind("long_maturity_", 0) == 0) {
      options.seed = 3;
    } else if (options.book.rfind("bermudan_heavy_", 0) == 0) {
      options.seed = 4;
    } else if (options.book.rfind("mixed_production_", 0) == 0) {
      options.seed = 5;
    } else if (options.book.rfind("csa_", 0) == 0) {
      options.seed = 6;
    }
  }
}

std::vector<double> make_exposure_times(std::size_t count,
                                        double max_maturity) {
  std::vector<double> times;
  times.reserve(count);
  for (std::size_t i = 0; i < count; ++i) {
    times.push_back(max_maturity * static_cast<double>(i + 1) /
                    static_cast<double>(count));
  }
  return times;
}

bool suffix_number(const std::string& text,
                   const std::string& prefix,
                   std::size_t& value) {
  if (text.rfind(prefix, 0) != 0) {
    return false;
  }
  value = parse_size(text.substr(prefix.size()));
  return true;
}

std::size_t netting_set_count_for_book(const std::string& book) {
  if (book == "ing_based") {
    return 10001;
  }
  if (book == "csa_uncollateralized_10k" ||
      book == "csa_vm_symmetric_10k" ||
      book == "csa_vm_thresholded_10k" ||
      book == "csa_vm_mpor_10k") {
    return 1000;
  }
  if (book == "csa_mixed_agreements_50k") {
    return 10000;
  }
  if (book == "mixed_production_csa_50k") {
    return 50000;
  }
  if (book == "sparse_netting_1k") {
    return 200;
  }
  if (book == "sparse_netting_10k") {
    return 2000;
  }
  if (book == "sparse_netting_50k") {
    return 10000;
  }
  if (book == "dense_netting_1k" || book == "dense_netting_10k" ||
      book == "dense_netting_50k") {
    return 10;
  }
  if (book == "skewed_netting_50k") {
    return 10000;
  }
  if (book == "swap_heavy_50k") {
    return 1000;
  }
  if (book == "swaption_heavy_10k") {
    return 500;
  }
  if (book == "long_maturity_1k" || book == "long_maturity_5k" ||
      book == "long_maturity_10k" || book == "bermudan_heavy_100" ||
      book == "bermudan_heavy_500" || book == "bermudan_heavy_1000" ||
      book == "bermudan_heavy_2k") {
    return 100;
  }
  if (book == "mixed_production_small") {
    return 100;
  }
  if (book == "mixed_production_medium") {
    return 1000;
  }
  if (book == "mixed_production_large") {
    return 2000;
  }
  if (book == "mixed_production_50k") {
    return 5000;
  }
  if (book == "mixed_netting_100") {
    return 5;
  }
  if (book == "mixed_netting_small") {
    return 2;
  }
  if (book == "offsetting_swaps_unnetted") {
    return 2;
  }
  return 1;
}

MixedXvaSpec spec_for_book(const ComparisonOptions& options) {
  MixedXvaSpec spec;
  spec.paths = options.paths;
  spec.curve_nodes = std::max<std::size_t>(2, options.risk_factors);
  spec.active_inputs = options.risk_factors;
  spec.steps_per_year = 12;
  spec.max_maturity = 30.0;
  spec.repeats = options.repetitions;
  spec.seed = options.seed;

  if (options.book == "single_swap") {
    spec.swap_trades = 1;
    spec.european_swaption_trades = 0;
    spec.bermudan_trades = 0;
  } else if (options.book == "offsetting_swaps" ||
             options.book == "offsetting_swaps_netted" ||
             options.book == "offsetting_swaps_unnetted") {
    spec.swap_trades = 2;
    spec.european_swaption_trades = 0;
    spec.bermudan_trades = 0;
  } else if (options.book == "mixed_netting_small") {
    spec.swap_trades = 4;
    spec.european_swaption_trades = 2;
    spec.bermudan_trades = 1;
  } else if (options.book == "mixed_netting_100") {
    spec.swap_trades = 50;
    spec.european_swaption_trades = 30;
    spec.bermudan_trades = 20;
  } else if (options.book == "ing_based") {
    spec.swap_trades = 45000;
    spec.european_swaption_trades = 4000;
    spec.bermudan_trades = 1000;
  } else if (options.book == "csa_uncollateralized_10k" ||
             options.book == "csa_vm_symmetric_10k" ||
             options.book == "csa_vm_thresholded_10k" ||
             options.book == "csa_vm_mpor_10k") {
    spec.swap_trades = 7000;
    spec.european_swaption_trades = 2000;
    spec.bermudan_trades = 1000;
  } else if (options.book == "csa_mixed_agreements_50k") {
    spec.swap_trades = 45000;
    spec.european_swaption_trades = 4000;
    spec.bermudan_trades = 1000;
  } else if (options.book == "sparse_netting_1k") {
    spec.swap_trades = 1000;
    spec.european_swaption_trades = 0;
    spec.bermudan_trades = 0;
  } else if (options.book == "sparse_netting_10k") {
    spec.swap_trades = 10000;
    spec.european_swaption_trades = 0;
    spec.bermudan_trades = 0;
  } else if (options.book == "sparse_netting_50k") {
    spec.swap_trades = 50000;
    spec.european_swaption_trades = 0;
    spec.bermudan_trades = 0;
  } else if (options.book == "dense_netting_1k") {
    spec.swap_trades = 1000;
    spec.european_swaption_trades = 0;
    spec.bermudan_trades = 0;
  } else if (options.book == "dense_netting_10k") {
    spec.swap_trades = 10000;
    spec.european_swaption_trades = 0;
    spec.bermudan_trades = 0;
  } else if (options.book == "dense_netting_50k") {
    spec.swap_trades = 50000;
    spec.european_swaption_trades = 0;
    spec.bermudan_trades = 0;
  } else if (options.book == "skewed_netting_50k") {
    spec.swap_trades = 50000;
    spec.european_swaption_trades = 0;
    spec.bermudan_trades = 0;
  } else if (options.book == "swap_heavy_50k") {
    spec.swap_trades = 50000;
    spec.european_swaption_trades = 0;
    spec.bermudan_trades = 0;
  } else if (options.book == "swaption_heavy_10k") {
    spec.swap_trades = 1000;
    spec.european_swaption_trades = 9000;
    spec.bermudan_trades = 0;
  } else if (options.book == "long_maturity_1k") {
    spec.swap_trades = 1000;
    spec.european_swaption_trades = 0;
    spec.bermudan_trades = 0;
    spec.max_maturity = 50.0;
  } else if (options.book == "long_maturity_5k") {
    spec.swap_trades = 5000;
    spec.european_swaption_trades = 0;
    spec.bermudan_trades = 0;
    spec.max_maturity = 50.0;
  } else if (options.book == "long_maturity_10k") {
    spec.swap_trades = 10000;
    spec.european_swaption_trades = 0;
    spec.bermudan_trades = 0;
    spec.max_maturity = 50.0;
  } else if (options.book == "bermudan_heavy_100") {
    spec.swap_trades = 100;
    spec.european_swaption_trades = 0;
    spec.bermudan_trades = 100;
    spec.bermudan_exercise_dates = 10;
  } else if (options.book == "bermudan_heavy_500") {
    spec.swap_trades = 500;
    spec.european_swaption_trades = 0;
    spec.bermudan_trades = 500;
    spec.bermudan_exercise_dates = 10;
  } else if (options.book == "bermudan_heavy_1000") {
    spec.swap_trades = 1000;
    spec.european_swaption_trades = 0;
    spec.bermudan_trades = 1000;
    spec.bermudan_exercise_dates = 10;
  } else if (options.book == "bermudan_heavy_2k") {
    spec.swap_trades = 500;
    spec.european_swaption_trades = 0;
    spec.bermudan_trades = 2000;
    spec.bermudan_exercise_dates = 12;
  } else if (options.book == "mixed_production_small") {
    spec.swap_trades = 700;
    spec.european_swaption_trades = 200;
    spec.bermudan_trades = 100;
  } else if (options.book == "mixed_production_medium") {
    spec.swap_trades = 7000;
    spec.european_swaption_trades = 2000;
    spec.bermudan_trades = 1000;
  } else if (options.book == "mixed_production_large") {
    spec.swap_trades = 14000;
    spec.european_swaption_trades = 4000;
    spec.bermudan_trades = 2000;
  } else if (options.book == "mixed_production_50k" ||
             options.book == "mixed_production_csa_50k") {
    spec.swap_trades = 35000;
    spec.european_swaption_trades = 10000;
    spec.bermudan_trades = 5000;
  } else {
    std::size_t n = 0;
    if (suffix_number(options.book, "swap_ladder_", n)) {
      spec.swap_trades = n;
      spec.european_swaption_trades = 0;
      spec.bermudan_trades = 0;
    } else if (suffix_number(options.book, "european_swaption_", n)) {
      spec.swap_trades = 0;
      spec.european_swaption_trades = n;
      spec.bermudan_trades = 0;
    } else if (suffix_number(options.book, "bermudan_", n)) {
      spec.swap_trades = 0;
      spec.european_swaption_trades = 0;
      spec.bermudan_trades = n;
    } else {
      throw std::invalid_argument("unknown --book: " + options.book);
    }
  }
  return spec;
}

bool methods_need_partitioned_books(const std::string& methods) {
  for (const std::string& method : split_csv_list(methods)) {
    if (method == "compiled_avx2_batch4_partitioned" ||
        method == "compiled_avx2_batch4_old" ||
        method == "compiled_avx512_batch8" || method == "auto" ||
        method == "fresh_tape" || method == "bump" ||
        method == "bump_and_revalue") {
      return true;
    }
  }
  return false;
}

bool skip_expensive_market_bump_checks(const ComparisonOptions& options) {
  return options.preset == "ing_based" ||
         options.book.rfind("csa_", 0) == 0 ||
         options.book.rfind("sparse_netting_", 0) == 0 ||
         options.book.rfind("dense_netting_", 0) == 0 ||
         options.book.rfind("skewed_netting_", 0) == 0 ||
         options.book.rfind("swap_heavy_", 0) == 0 ||
         options.book.rfind("swaption_heavy_", 0) == 0 ||
         options.book.rfind("long_maturity_", 0) == 0 ||
         options.book.rfind("bermudan_heavy_", 0) == 0 ||
         options.book.rfind("mixed_production_", 0) == 0;
}

void refresh_max_steps(MixedXvaBook& book) {
  book.max_steps = 0;
  std::size_t active_inputs = book.curve.zero_rates.size();
  const auto update = [&book](const rates::CompiledRatesWorkload& workload) {
    book.max_steps = std::max(book.max_steps, workload.grid.steps);
  };
  for (const rates::CompiledRatesWorkload& workload : book.swaps) {
    update(workload);
    active_inputs = std::min(active_inputs, workload.active_inputs);
  }
  for (const rates::CompiledRatesWorkload& workload : book.swaptions) {
    update(workload);
    active_inputs = std::min(active_inputs, workload.active_inputs);
  }
  for (const rates::CompiledRatesWorkload& workload : book.bermudans) {
    update(workload);
    active_inputs = std::min(active_inputs, workload.active_inputs);
  }
  book.sparse_path = rates::make_sparse_path_data(
      book.curve, book.model, active_inputs, xva_book_requested_times(book));
}

MixedXvaBook make_market_mixed_xva_book(
    const MixedXvaSpec& spec,
    const std::vector<double>& exposure_times,
    const rates::CurveDefinition& curve,
    const rates::ShortRateModel& model) {
  MixedXvaBook book;
  book.curve = curve;
  book.model = model;
  book.exposure_times = exposure_times;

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

  refresh_max_steps(book);
  return book;
}

std::vector<MixedXvaBook> partition_netting_books(const MixedXvaBook& book,
                                                  std::size_t netting_sets) {
  const auto netting_set_for = [netting_sets](
      const rates::CompiledRatesWorkload& workload) {
    std::uint32_t netting_set = 0;
    if (!workload.products.empty()) {
      netting_set = workload.products.front().netting_set_id;
    } else if (!workload.cashflows.empty()) {
      netting_set = workload.cashflows.front().netting_set_id;
    } else if (!workload.exercises.empty()) {
      netting_set = workload.exercises.front().netting_set_id;
    }
    if (netting_sets == 0) {
      return std::size_t{0};
    }
    return std::min<std::size_t>(netting_set, netting_sets - 1);
  };
  std::vector<MixedXvaBook> books(netting_sets);
  for (MixedXvaBook& out : books) {
    out.curve = book.curve;
    out.model = book.model;
    out.exposure_times = book.exposure_times;
  }
  for (const rates::CompiledRatesWorkload& swap : book.swaps) {
    books[netting_set_for(swap)].swaps.push_back(swap);
  }
  for (const rates::CompiledRatesWorkload& swaption : book.swaptions) {
    books[netting_set_for(swaption)].swaptions.push_back(swaption);
  }
  for (std::size_t i = 0; i < book.bermudans.size(); ++i) {
    const std::size_t set = netting_set_for(book.bermudans[i]);
    books[set].bermudans.push_back(book.bermudans[i]);
    books[set].bermudan_policies.push_back(book.bermudan_policies[i]);
  }
  for (MixedXvaBook& out : books) {
    refresh_max_steps(out);
  }
  return books;
}

void set_workload_netting_set(rates::CompiledRatesWorkload& workload,
                              std::uint32_t netting_set_id) {
  for (rates::ProductDefinition& product : workload.products) {
    product.netting_set_id = netting_set_id;
  }
  for (rates::CashflowEvent& cashflow : workload.cashflows) {
    cashflow.netting_set_id = netting_set_id;
  }
  for (rates::ExerciseEvent& exercise : workload.exercises) {
    exercise.netting_set_id = netting_set_id;
  }
  workload.netting_sets.clear();
  workload.netting_sets.push_back(rates::NettingSetDefinition{
      netting_set_id, 0, static_cast<std::uint32_t>(workload.products.size())});
  for (rates::ExposureEvent& exposure : workload.exposure_events) {
    exposure.netting_set_id = netting_set_id;
  }
}

std::uint32_t netting_set_for_trade(const std::string& book,
                                    std::size_t trade_index,
                                    std::size_t trade_count,
                                    std::size_t netting_sets) {
  if (netting_sets == 0) {
    return 0;
  }
  if (book == "skewed_netting_50k") {
    const std::size_t dominant_count = trade_count * 50 / 100;
    if (trade_index < dominant_count) {
      return 0;
    }
    const std::size_t remaining_sets =
        netting_sets > 1 ? netting_sets - 1 : 1;
    return static_cast<std::uint32_t>(
        1 + (trade_index - dominant_count) % remaining_sets);
  }
  return static_cast<std::uint32_t>(trade_index % netting_sets);
}

void assign_netting_set_ids(MixedXvaBook& book,
                            std::size_t netting_sets,
                            const std::string& book_name) {
  if (netting_sets == 0) {
    netting_sets = 1;
  }
  const std::size_t trade_count =
      book.swaps.size() + book.swaptions.size() + book.bermudans.size();
  std::size_t trade_index = 0;
  for (std::size_t i = 0; i < book.swaps.size(); ++i) {
    set_workload_netting_set(
        book.swaps[i], netting_set_for_trade(
                           book_name, trade_index++, trade_count,
                           netting_sets));
  }
  for (std::size_t i = 0; i < book.swaptions.size(); ++i) {
    set_workload_netting_set(
        book.swaptions[i], netting_set_for_trade(
                              book_name, trade_index++, trade_count,
                              netting_sets));
  }
  for (std::size_t i = 0; i < book.bermudans.size(); ++i) {
    set_workload_netting_set(
        book.bermudans[i], netting_set_for_trade(
                             book_name, trade_index++, trade_count,
                             netting_sets));
  }
}

rates::XvaConfig make_xva_config(const std::vector<double>& exposure_times,
                                 const rates::CreditSpreadInputs& credit,
                                 rates::XvaMode mode) {
  const rates::FlatHazardCreditCurve counterparty =
      rates::flat_hazard_from_spread(credit.counterparty_spread,
                                     credit.counterparty_recovery);
  const rates::FlatHazardCreditCurve own =
      rates::flat_hazard_from_spread(credit.own_spread, credit.own_recovery);
  return rates::XvaConfig{
      exposure_times, rates::piecewise_from_flat_hazard(counterparty),
      rates::piecewise_from_flat_hazard(own), mode};
}

rates::CreditSpreadCurveInputs make_credit_spread_curve_inputs(
    const std::vector<double>& exposure_times,
    const rates::CreditSpreadInputs& credit) {
  const double max_time = exposure_times.empty() ? 30.0 : exposure_times.back();
  const std::vector<double> candidates{1.0, 3.0, 5.0, 10.0, 30.0};
  rates::CreditSpreadCurveInputs inputs;
  inputs.counterparty_recovery = credit.counterparty_recovery;
  inputs.own_recovery = credit.own_recovery;
  for (double pillar : candidates) {
    if (pillar < max_time - 1.0e-14) {
      inputs.pillar_times.push_back(pillar);
    }
  }
  if (inputs.pillar_times.empty() ||
      std::abs(inputs.pillar_times.back() - max_time) > 1.0e-14) {
    inputs.pillar_times.push_back(max_time);
  }

  const std::size_t pillars = inputs.pillar_times.size();
  inputs.counterparty_spreads.reserve(pillars);
  inputs.own_spreads.reserve(pillars);
  for (std::size_t i = 0; i < pillars; ++i) {
    const double x = pillars == 1
                         ? 0.0
                         : static_cast<double>(i) /
                               static_cast<double>(pillars - 1);
    inputs.counterparty_spreads.push_back(
        credit.counterparty_spread * (0.85 + 0.30 * x));
    inputs.own_spreads.push_back(credit.own_spread * (0.90 + 0.20 * x));
  }
  return inputs;
}

rates::XvaConfig make_xva_config(const std::vector<double>& exposure_times,
                                 const rates::CreditSpreadCurveInputs& credit,
                                 rates::XvaMode mode) {
  return rates::xva_config_from_credit_spread_curve(exposure_times, credit,
                                                    mode);
}

rates::OisQuoteInputs make_ois_quote_inputs(
    const rates::ParSwapMarketQuotes& quotes) {
  rates::OisQuoteInputs inputs;
  inputs.maturities = quotes.maturities;
  inputs.rates = quotes.par_rates;
  return inputs;
}

rates::IborSwapQuoteInputs make_ibor_quote_inputs(
    const rates::ParSwapMarketQuotes& quotes,
    double tenor_years,
    double basis_spread) {
  rates::IborSwapQuoteInputs inputs;
  inputs.maturities = quotes.maturities;
  inputs.fixed_rates.reserve(quotes.par_rates.size());
  for (double rate : quotes.par_rates) {
    inputs.fixed_rates.push_back(rate + basis_spread);
  }
  inputs.tenor_years = tenor_years;
  return inputs;
}

rates::MultiCurveDefinition make_simplified_multi_curve(
    const rates::OisQuoteInputs& ois_quotes,
    const rates::IborSwapQuoteInputs& projection_3m_quotes,
    const rates::IborSwapQuoteInputs& projection_6m_quotes) {
  rates::MultiCurveDefinition curves{
      rates::bootstrap_ois_curve(ois_quotes),
      rates::bootstrap_ibor_projection_curve(projection_3m_quotes),
      rates::bootstrap_ibor_projection_curve(projection_6m_quotes)};
  rates::validate_multi_curve_definition(curves);
  return curves;
}

rates::CsaTerms symmetric_vm_terms(double threshold,
                                   double mta,
                                   double mpor_years) {
  rates::CsaTerms terms;
  terms.mode = rates::CollateralizationMode::VariationMargin;
  terms.margin_call_convention = rates::MarginCallConvention::Symmetric;
  terms.counterparty_threshold = threshold;
  terms.own_threshold = threshold;
  terms.counterparty_min_transfer_amount = mta;
  terms.own_min_transfer_amount = mta;
  terms.margin_period_of_risk_years = mpor_years;
  terms.margin_call_frequency_years = 1.0 / 252.0;
  terms.collateral_rate = 0.02;
  terms.rehypothecation_allowed = true;
  return terms;
}

rates::CsaTerms vm_independent_amount_terms() {
  rates::CsaTerms terms = symmetric_vm_terms(0.005, 0.002, 0.0);
  terms.mode =
      rates::CollateralizationMode::VariationMarginWithIndependentAmount;
  terms.counterparty_independent_amount = 0.003;
  terms.own_independent_amount = 0.002;
  return terms;
}

void apply_csa_workload_terms(rates::XvaConfig& config,
                              const std::string& book,
                              std::size_t netting_set_count) {
  config.csa_by_netting_set.clear();
  if (book == "csa_uncollateralized_10k") {
    config.csa_by_netting_set = {rates::uncollateralized_csa_terms()};
  } else if (book == "csa_vm_symmetric_10k") {
    config.csa_by_netting_set = {symmetric_vm_terms(0.0, 0.0, 0.0)};
  } else if (book == "csa_vm_thresholded_10k") {
    config.csa_by_netting_set = {symmetric_vm_terms(0.02, 0.005, 0.0)};
  } else if (book == "csa_vm_mpor_10k") {
    config.csa_by_netting_set =
        {symmetric_vm_terms(0.0, 0.0, 10.0 / 252.0)};
  } else if (book == "csa_mixed_agreements_50k" ||
             book == "mixed_production_csa_50k") {
    const std::size_t effective_netting_sets =
        std::max<std::size_t>(netting_set_count, 1);
    config.csa_by_netting_set.reserve(effective_netting_sets);
    const std::size_t uncollateralized_count =
        effective_netting_sets * 40 / 100;
    const std::size_t symmetric_count = effective_netting_sets * 35 / 100;
    const std::size_t thresholded_count = effective_netting_sets * 15 / 100;
    for (std::size_t netting_set = 0; netting_set < effective_netting_sets;
         ++netting_set) {
      if (netting_set < uncollateralized_count) {
        config.csa_by_netting_set.push_back(
            rates::uncollateralized_csa_terms());
      } else if (netting_set < uncollateralized_count + symmetric_count) {
        config.csa_by_netting_set.push_back(
            symmetric_vm_terms(0.0, 0.0, 0.0));
      } else if (netting_set < uncollateralized_count + symmetric_count +
                                  thresholded_count) {
        config.csa_by_netting_set.push_back(
            symmetric_vm_terms(0.02, 0.005, 0.0));
      } else {
        config.csa_by_netting_set.push_back(vm_independent_amount_terms());
      }
    }
  }
}

double gradient_l2(const std::vector<double>& gradients) {
  double sum = 0.0;
  for (double g : gradients) {
    sum += g * g;
  }
  return std::sqrt(sum);
}

double gradient_linf(const std::vector<double>& gradients) {
  double max_value = 0.0;
  for (double g : gradients) {
    max_value = std::max(max_value, std::abs(g));
  }
  return max_value;
}

}  // namespace xva_bench
