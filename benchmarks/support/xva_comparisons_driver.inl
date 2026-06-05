#include "benchmarks/support/xva_comparisons_driver.hpp"

// Shared mixed-book xVA comparison support and driver implementation.

#include <algorithm>
#include <filesystem>
#include <fstream>

#include "benchmarks/support/xva_benchmark_artifacts.hpp"
#include "benchmarks/support/xva_bump_revalue.hpp"
#include "benchmarks/support/xva_exposure_engine.hpp"
#include "benchmarks/support/xva_market_risk_output.hpp"
#include "benchmarks/support/xva_method_config.hpp"
#include "benchmarks/support/xva_savine_adapter.hpp"
#include "rates/benchmarks/synthetic_market.hpp"
#include "util/cpu_features.hpp"

int run_bench_xva_comparisons(int argc, char** argv) {
  using namespace xva_bench;

  try {
    ComparisonOptions options = parse_options(argc, argv);
    if (argc == 1) {
      apply_preset(options);
    }
    apply_workload_family_defaults(options);
    const util::CpuFeatures cpu_features = util::detect_cpu_features();

    const MixedXvaSpec spec = spec_for_book(options);
    const std::vector<double> exposure_times =
        make_exposure_times(options.exposure_dates, spec.max_maturity);
    const std::size_t threads =
        mc::resolve_thread_count(options.threads, options.paths);
    const bool synthetic_debug = options.preset == "synthetic_debug";
    const bool use_common_random_bump_validation =
        options.validation_mode == "common_random_bump";
    const bool use_scalar_reference_validation =
        options.validation_mode == "scalar_reference";
    const bool use_cost_weighted_scheduling =
        options.scheduling_policy !=
        rates::ThreadSchedulingPolicy::StaticEqualPathRanges;
    const rates::ExposureWorkspacePolicy exposure_workspace_policy =
        resolve_exposure_workspace_policy(options);
    const bool need_partitioned_books =
        methods_need_partitioned_books(options.methods) ||
        use_common_random_bump_validation || use_cost_weighted_scheduling;
    rates::MarketScenario scenario =
        rates::make_synthetic_market_scenario(options.risk_factors,
                                              spec.max_maturity);
    const bool use_multi_curve = options.rate_curve_mode == "multi";

    rates::MarketCalibrationResult calibration;
    double calibration_seconds = 0.0;
    if (!synthetic_debug) {
      calibration_seconds = time_call([&] {
        calibration =
            rates::calibrate_market_scenario(scenario, spec.steps_per_year);
      });
    }
    const rates::CreditSpreadCurveInputs credit_curve =
        make_credit_spread_curve_inputs(exposure_times, scenario.credit);
    const bool use_piecewise_credit_curve =
        options.credit_curve_mode == "piecewise";
    rates::XvaConfig xva_config =
        use_piecewise_credit_curve
            ? make_xva_config(exposure_times, credit_curve, options.mode)
            : make_xva_config(exposure_times, scenario.credit, options.mode);
    const std::size_t configured_netting_sets =
        netting_set_count_for_book(options.book);
    apply_csa_workload_terms(xva_config, options.book,
                             configured_netting_sets);

    MixedXvaBook book;
    std::vector<MixedXvaBook> netting_books;
    const double book_setup_seconds = time_call([&] {
      if (synthetic_debug) {
        book = make_mixed_xva_book(spec, exposure_times);
      } else {
        book = make_market_mixed_xva_book(spec, exposure_times,
                                          calibration.curve,
                                          calibration.path_model);
      }
      assign_netting_set_ids(book, configured_netting_sets, options.book);
      if (need_partitioned_books) {
        netting_books = partition_netting_books(book, configured_netting_sets);
      }
    });
    if (synthetic_debug) {
      scenario.curve_quotes = rates::par_swap_quotes_from_zero_curve(book.curve);
      calibration.curve = book.curve;
      calibration.zero_rate_quote_jacobian =
          rates::zero_rate_quote_jacobian_fd(scenario.curve_quotes);
      calibration.hull_white.mean_reversion = book.model.mean_reversion;
      calibration.hull_white.sigma_expiries = scenario.swaption_cube.expiries;
      calibration.hull_white.sigma_buckets.assign(
          scenario.swaption_cube.expiries.size(), book.model.sigma);
      calibration.path_model = book.model;
      calibration.path_sigma_vol_quote_jacobian =
          rates::path_sigma_vol_quote_jacobian(scenario.swaption_cube);
    }
    const rates::OisQuoteInputs ois_quotes =
        make_ois_quote_inputs(scenario.curve_quotes);
    const rates::IborSwapQuoteInputs projection_3m_quotes =
        make_ibor_quote_inputs(scenario.curve_quotes, 0.25, 0.0012);
    const rates::IborSwapQuoteInputs projection_6m_quotes =
        make_ibor_quote_inputs(scenario.curve_quotes, 0.50, 0.0022);
    if (use_multi_curve) {
      (void)make_simplified_multi_curve(
          ois_quotes, projection_3m_quotes, projection_6m_quotes);
    }

    double path_sigma_gradient = 0.0;
    double validation_seconds = 0.0;
    SelectedBumpChecks bump_checks;
    XvaRunResult scalar_reference;
    bool has_scalar_reference = false;
    const bool has_vol_products =
        spec.european_swaption_trades != 0 || spec.bermudan_trades != 0;
    if (has_vol_products &&
        !calibration.path_sigma_vol_quote_jacobian.empty()) {
      validation_seconds += time_call([&] {
        const double sigma_bump = 1.0e-5;
        const MixedXvaBook sigma_up_book =
            bumped_model_sigma_book(book, sigma_bump);
        const MixedXvaBook sigma_down_book =
            bumped_model_sigma_book(book, -sigma_bump);
        const double sigma_up_value =
            run_optimized_xva_parallel(sigma_up_book, spec, xva_config,
                                       threads)
                .xva.cva_minus_dva;
        const double sigma_down_value =
            run_optimized_xva_parallel(sigma_down_book, spec, xva_config,
                                       threads)
                .xva.cva_minus_dva;
        path_sigma_gradient =
            (sigma_up_value - sigma_down_value) / (2.0 * sigma_bump);
      });
    }
    if (use_scalar_reference_validation) {
      validation_seconds += time_call([&] {
        scalar_reference =
            run_event_time_xva_scalar_parallel(book, spec, xva_config,
                                               threads);
        has_scalar_reference = true;
      });
    }
    if (use_common_random_bump_validation) {
      validation_seconds += time_call([&] {
        bump_checks = selected_market_bump_checks(
            scenario, spec, options, exposure_times, threads);
      });
    }

    std::vector<MethodRow> rows;
    for (const std::string& method : split_csv_list(options.methods)) {
      if (method == "compiled") {
        const std::string compiled_label =
            options.cashflow_compression_policy !=
                    rates::CashflowCompressionPolicy::Off
                ? compiled_event_time_method_label()
                : "Compiled AVX2 batch-4 uncompressed";
        if (options.prepared) {
          const PreparedXvaRunResult prepared =
              run_prepared_optimized_xva_benchmark(
                  book, spec, xva_config, threads, options.warmup_runs,
                  options.timed_runs, options.include_normal_generation,
                  options.cashflow_compression_policy,
                  options.scheduling_policy,
                  exposure_workspace_policy);
          TimedXvaRunResult timed;
          timed.result = prepared.result;
          const bool has_warm_samples = !prepared.prepared_samples_ms.empty();
          timed.median_seconds =
              (has_warm_samples ? prepared.prepared_stats.median_ms
                                : prepared.cold_total_ms) /
              1000.0;
          timed.best_seconds =
              (has_warm_samples ? prepared.prepared_stats.min_ms
                                : prepared.cold_total_ms) /
              1000.0;
          timed.worst_seconds =
              (has_warm_samples ? prepared.prepared_stats.max_ms
                                : prepared.cold_total_ms) /
              1000.0;
          const MarketRiskReport market_risk = make_market_risk_report(
              scenario, calibration, timed.result.xva, path_sigma_gradient,
              exposure_times, credit_curve, use_piecewise_credit_curve,
              ois_quotes, projection_3m_quotes, projection_6m_quotes,
              use_multi_curve, options.mode);
          MethodRow row = make_row(
              options, spec,
              compiled_label + " prepared",
              timed, calibration_seconds, book_setup_seconds, calibration,
              market_risk, bump_checks, scenario, exposure_times, threads);
          row.compile_ms = prepared.compile_ms;
          row.cold_total_ms = prepared.cold_total_ms;
          row.warm_min_ms = prepared.prepared_stats.min_ms;
          row.warm_median_ms = prepared.prepared_stats.median_ms;
          row.warm_mean_ms = prepared.prepared_stats.mean_ms;
          row.warm_std_ms = prepared.prepared_stats.stddev_ms;
          row.warm_p95_ms = prepared.prepared_stats.p95_ms;
          row.warm_p99_ms = prepared.prepared_stats.p99_ms;
          row.warm_max_ms = prepared.prepared_stats.max_ms;
          row.prepared_min_ms = prepared.prepared_stats.min_ms;
          row.prepared_median_ms = prepared.prepared_stats.median_ms;
          row.prepared_mean_ms = prepared.prepared_stats.mean_ms;
          row.prepared_std_ms = prepared.prepared_stats.stddev_ms;
          row.prepared_p95_ms = prepared.prepared_stats.p95_ms;
          row.prepared_p99_ms = prepared.prepared_stats.p99_ms;
          row.prepared_max_ms = prepared.prepared_stats.max_ms;
          row.prepared_includes_normals =
              prepared.prepared_includes_normals;
          row.prepared_samples_ms = prepared.prepared_samples_ms;
          rows.push_back(std::move(row));
        } else {
          const TimedXvaRunResult timed =
              run_method_timed(options.repetitions, [&] {
                if (use_cost_weighted_scheduling) {
                  return run_over_scheduled_netting_books(
                      netting_books, spec.active_inputs,
                      options.exposure_dates, threads,
                      options.scheduling_policy,
                      &xva_config,
                      [&](const MixedXvaBook& netting_book,
                          std::size_t worker_threads) {
                        return options.cashflow_compression_policy !=
                                       rates::CashflowCompressionPolicy::Off
                                   ? run_event_time_xva_avx2_batch4_multi_netting_parallel(
                                         netting_book, spec, xva_config,
                                         worker_threads,
                                         exposure_workspace_policy)
                                   : run_event_time_xva_avx2_batch4_parallel(
                                         netting_book, spec, xva_config,
                                         worker_threads,
                                         exposure_workspace_policy);
                      });
                }
                return options.cashflow_compression_policy !=
                               rates::CashflowCompressionPolicy::Off
                           ? run_event_time_xva_avx2_batch4_multi_netting_parallel(
                                 book, spec, xva_config, threads,
                                 exposure_workspace_policy)
                           : run_event_time_xva_avx2_batch4_parallel(
                                 book, spec, xva_config, threads,
                                 exposure_workspace_policy);
              });
          const MarketRiskReport market_risk = make_market_risk_report(
              scenario, calibration, timed.result.xva, path_sigma_gradient,
              exposure_times, credit_curve, use_piecewise_credit_curve,
              ois_quotes, projection_3m_quotes, projection_6m_quotes,
              use_multi_curve, options.mode);
          rows.push_back(make_row(options, spec, compiled_label,
                                  timed, calibration_seconds,
                                  book_setup_seconds, calibration, market_risk,
                                  bump_checks, scenario, exposure_times,
                                  threads));
        }
      } else if (method == "compiled_avx2_batch4_partitioned" ||
                 method == "compiled_avx2_batch4_old") {
        if (!cpu_features.supports_avx2()) {
          std::cerr << "Skipping compiled_avx2_batch4_partitioned: CPU/OS AVX2 support unavailable.\n";
          continue;
        }
        const TimedXvaRunResult timed =
            run_method_timed(options.repetitions, [&] {
              if (use_cost_weighted_scheduling) {
                return run_over_scheduled_netting_books(
                    netting_books, spec.active_inputs,
                    options.exposure_dates, threads,
                    options.scheduling_policy,
                    &xva_config,
                    [&](const MixedXvaBook& netting_book,
                        std::size_t worker_threads) {
                      return run_event_time_xva_avx2_batch4_parallel(
                          netting_book, spec, xva_config, worker_threads,
                          exposure_workspace_policy);
                    });
              }
              return run_over_netting_books(
                  netting_books, spec.active_inputs, options.exposure_dates,
                  [&](const MixedXvaBook& netting_book) {
                    return run_event_time_xva_avx2_batch4_parallel(
                        netting_book, spec, xva_config, threads,
                        exposure_workspace_policy);
                  });
            });
        const MarketRiskReport market_risk = make_market_risk_report(
            scenario, calibration, timed.result.xva, path_sigma_gradient,
            exposure_times, credit_curve, use_piecewise_credit_curve,
            ois_quotes, projection_3m_quotes, projection_6m_quotes,
            use_multi_curve, options.mode);
        rows.push_back(make_row(options, spec, compiled_avx2_partitioned_method_label(),
                                timed, calibration_seconds,
                                book_setup_seconds, calibration, market_risk,
                                bump_checks, scenario, exposure_times,
                                threads));
      } else if (method == "compiled_avx2_batch4") {
        if (!cpu_features.supports_avx2()) {
          std::cerr << "Skipping compiled_avx2_batch4: CPU/OS AVX2 support unavailable.\n";
          continue;
        }
        const TimedXvaRunResult timed =
            run_method_timed(options.repetitions, [&] {
              return run_event_time_xva_avx2_batch4_multi_netting_parallel(
                  book, spec, xva_config, threads,
                  exposure_workspace_policy);
            });
        const MarketRiskReport market_risk = make_market_risk_report(
            scenario, calibration, timed.result.xva, path_sigma_gradient,
            exposure_times, credit_curve, use_piecewise_credit_curve,
            ois_quotes, projection_3m_quotes, projection_6m_quotes,
            use_multi_curve, options.mode);
        rows.push_back(make_row(options, spec, compiled_avx2_method_label(),
                                timed, calibration_seconds,
                                book_setup_seconds, calibration, market_risk,
                                bump_checks, scenario, exposure_times,
                                threads));
      } else if (method == "compiled_avx512_batch8") {
#if defined(RATES_AAD_ENABLE_AVX512)
        if (!cpu_features.supports_avx512_minimum()) {
          std::cerr << "Skipping compiled_avx512_batch8: AVX512F/ZMM support unavailable.\n";
          continue;
        }
        if (!cpu_features.supports_avx512_full()) {
          std::cerr << "AVX-512 feature note: AVX512F is present but one of DQ/BW/VL is missing.\n";
        }
        const TimedXvaRunResult timed =
            run_method_timed(options.repetitions, [&] {
              return run_over_netting_books(
                  netting_books, spec.active_inputs, options.exposure_dates,
                  [&](const MixedXvaBook& netting_book) {
                    return run_event_time_xva_avx512_batch8_parallel(
                        netting_book, spec, xva_config, threads);
                  });
            });
        const MarketRiskReport market_risk = make_market_risk_report(
            scenario, calibration, timed.result.xva, path_sigma_gradient,
            exposure_times, credit_curve, use_piecewise_credit_curve,
            ois_quotes, projection_3m_quotes, projection_6m_quotes,
            use_multi_curve, options.mode);
        rows.push_back(make_row(options, spec, compiled_avx512_method_label(),
                                timed, calibration_seconds,
                                book_setup_seconds, calibration, market_risk,
                                bump_checks, scenario, exposure_times,
                                threads));
#else
        std::cerr << "Skipping compiled_avx512_batch8: benchmark was not built with RATES_AAD_ENABLE_AVX512.\n";
#endif
      } else if (method == "compiled_plan") {
        if (!book.swaptions.empty() || !book.bermudans.empty()) {
          std::cerr << "Skipping compiled_plan: public plan benchmark currently supports swap-only books.\n";
          continue;
        }
        const TimedXvaRunResult timed =
            run_method_timed(options.repetitions, [&] {
              return run_public_compiled_xva_plan_parallel(
                  book, spec, xva_config, threads);
            });
        const MarketRiskReport market_risk = make_market_risk_report(
            scenario, calibration, timed.result.xva, path_sigma_gradient,
            exposure_times, credit_curve, use_piecewise_credit_curve,
            ois_quotes, projection_3m_quotes, projection_6m_quotes,
            use_multi_curve, options.mode);
        rows.push_back(make_row(options, spec, "Compiled public xVA plan",
                                timed, calibration_seconds,
                                book_setup_seconds, calibration, market_risk,
                                bump_checks, scenario, exposure_times,
                                threads));
      } else if (method == "auto") {
        struct AutoCandidate {
          std::string label;
          TimedXvaRunResult timed;
        };
        std::vector<AutoCandidate> candidates;
        candidates.push_back(AutoCandidate{
            "Compiled auto scalar",
            run_method_timed(options.repetitions, [&] {
              return run_over_netting_books(
                  netting_books, spec.active_inputs, options.exposure_dates,
                  [&](const MixedXvaBook& netting_book) {
                    return run_event_time_xva_scalar_parallel(
                        netting_book, spec, xva_config, threads);
                  });
            })});
        if (cpu_features.supports_avx2()) {
          candidates.push_back(AutoCandidate{
              "Compiled auto AVX2 batch-4 multi-netting",
              run_method_timed(options.repetitions, [&] {
                return run_event_time_xva_avx2_batch4_multi_netting_parallel(
                    book, spec, xva_config, threads,
                    exposure_workspace_policy);
              })});
        }
#if defined(RATES_AAD_ENABLE_AVX512)
        if (cpu_features.supports_avx512_minimum()) {
          candidates.push_back(AutoCandidate{
              "Compiled auto AVX-512 batch-8",
              run_method_timed(options.repetitions, [&] {
                return run_over_netting_books(
                    netting_books, spec.active_inputs, options.exposure_dates,
                    [&](const MixedXvaBook& netting_book) {
                      return run_event_time_xva_avx512_batch8_parallel(
                          netting_book, spec, xva_config, threads);
                    });
              })});
        }
#endif
        const XvaRunResult& reference = candidates.front().timed.result;
        AutoCandidate* best = nullptr;
        for (AutoCandidate& candidate : candidates) {
          const XvaRunResult& result = candidate.timed.result;
          const bool matches =
              std::abs(result.xva.cva - reference.xva.cva) <= 1.0e-10 &&
              std::abs(result.xva.dva - reference.xva.dva) <= 1.0e-10 &&
              std::abs(result.xva.cva_minus_dva -
                       reference.xva.cva_minus_dva) <= 1.0e-10 &&
              max_abs_diff(result.xva.gradients,
                           reference.xva.gradients) <= 1.0e-8;
          if (!matches) {
            std::cerr << "Skipping auto candidate after validation failure: "
                      << candidate.label << '\n';
            continue;
          }
          if (best == nullptr ||
              candidate.timed.median_seconds < best->timed.median_seconds) {
            best = &candidate;
          }
        }
        if (best == nullptr) {
          throw std::runtime_error("auto compiled event-time selection found no valid candidate");
        }
        const MarketRiskReport market_risk = make_market_risk_report(
            scenario, calibration, best->timed.result.xva, path_sigma_gradient,
            exposure_times, credit_curve, use_piecewise_credit_curve,
            ois_quotes, projection_3m_quotes, projection_6m_quotes,
            use_multi_curve, options.mode);
        rows.push_back(make_row(options, spec, best->label, best->timed,
                                calibration_seconds, book_setup_seconds,
                                calibration, market_risk, bump_checks,
                                scenario, exposure_times, threads));
      } else if (method == "compiled_scalar") {
        const TimedXvaRunResult timed =
            run_method_timed(options.repetitions, [&] {
              return run_event_time_xva_scalar_parallel(
                  book, spec, xva_config, threads);
            });
        const MarketRiskReport market_risk = make_market_risk_report(
            scenario, calibration, timed.result.xva, path_sigma_gradient,
            exposure_times, credit_curve, use_piecewise_credit_curve,
            ois_quotes, projection_3m_quotes, projection_6m_quotes,
            use_multi_curve, options.mode);
        rows.push_back(make_row(options, spec, "Compiled scalar",
                                timed, calibration_seconds,
                                book_setup_seconds, calibration, market_risk,
                                bump_checks, scenario, exposure_times,
                                threads));
      } else if (method == "fresh_tape") {
        const TimedXvaRunResult timed =
            run_method_timed(options.repetitions, [&] {
              return run_over_netting_books(
                  netting_books, spec.active_inputs, options.exposure_dates,
                  [&](const MixedXvaBook& netting_book) {
                    return run_naive_event_time_xva_parallel(
                        netting_book, spec, xva_config, threads);
                  });
            });
        const MarketRiskReport market_risk = make_market_risk_report(
            scenario, calibration, timed.result.xva, path_sigma_gradient,
            exposure_times, credit_curve, use_piecewise_credit_curve,
            ois_quotes, projection_3m_quotes, projection_6m_quotes,
            use_multi_curve, options.mode);
        rows.push_back(make_row(options, spec, "Fresh dynamic-tape AAD",
                                timed, calibration_seconds,
                                book_setup_seconds, calibration, market_risk,
                                bump_checks, scenario, exposure_times,
                                threads));
      } else if (method == "savine_aad") {
#ifdef RATES_AAD_ENABLE_SAVINE_AAD
        if (!savine_xva_supports_config(xva_config)) {
          std::cerr << "Skipping savine_aad: Savine mcParallelSimulAAD "
                       "benchmark does not support collateralized CSA "
                       "workloads.\n";
          continue;
        }
        const TimedXvaRunResult timed =
            run_method_timed(options.repetitions, [&] {
              return run_savine_xva_parallel(book, spec, xva_config, threads);
            });
        const MarketRiskReport market_risk = make_market_risk_report(
            scenario, calibration, timed.result.xva, path_sigma_gradient,
            exposure_times, credit_curve, use_piecewise_credit_curve,
            ois_quotes, projection_3m_quotes, projection_6m_quotes,
            use_multi_curve, options.mode);
        rows.push_back(make_row(options, spec, "Savine mcParallelSimulAAD",
                                timed, calibration_seconds,
                                book_setup_seconds, calibration, market_risk,
                                bump_checks, scenario, exposure_times,
                                threads));
#else
        std::cerr << "Skipping savine_aad: configure with "
                     "RATES_AAD_SAVINE_ROOT pointing to Savine's AAD core.\n";
#endif
      } else if (method == "savine_aad_optimized") {
#ifdef RATES_AAD_ENABLE_SAVINE_AAD
        if (!savine_xva_supports_config(xva_config)) {
          std::cerr << "Skipping savine_aad_optimized: Savine "
                       "mcParallelSimulAAD benchmark does not support "
                       "collateralized CSA workloads.\n";
          continue;
        }
        const TimedXvaRunResult timed =
            run_method_timed(options.repetitions, [&] {
              return run_savine_optimized_xva_parallel(book, spec, xva_config,
                                                       threads);
            });
        const MarketRiskReport market_risk = make_market_risk_report(
            scenario, calibration, timed.result.xva, path_sigma_gradient,
            exposure_times, credit_curve, use_piecewise_credit_curve,
            ois_quotes, projection_3m_quotes, projection_6m_quotes,
            use_multi_curve, options.mode);
        rows.push_back(make_row(
            options, spec,
            "Savine mcParallelSimulAAD + optimized product traversal",
            timed, calibration_seconds, book_setup_seconds, calibration,
            market_risk, bump_checks, scenario, exposure_times, threads));
#else
        std::cerr << "Skipping savine_aad_optimized: configure with "
                     "RATES_AAD_SAVINE_ROOT pointing to Savine's AAD core.\n";
#endif
      } else if (method == "bump" || method == "bump_and_revalue") {
        const TimedXvaRunResult timed =
            run_method_timed(options.repetitions, [&] {
              return run_over_netting_books(
                  netting_books, spec.active_inputs, options.exposure_dates,
                  [&](const MixedXvaBook& netting_book) {
                    return run_bump_revalue(netting_book, spec, xva_config,
                                            threads, options.bump_size);
                  });
            });
        const MarketRiskReport market_risk = make_market_risk_report(
            scenario, calibration, timed.result.xva, path_sigma_gradient,
            exposure_times, credit_curve, use_piecewise_credit_curve,
            ois_quotes, projection_3m_quotes, projection_6m_quotes,
            use_multi_curve, options.mode);
        rows.push_back(make_row(options, spec, "Central bump-and-revalue",
                                timed, calibration_seconds,
                                book_setup_seconds, calibration, market_risk,
                                bump_checks, scenario, exposure_times,
                                threads));
      } else if (method == "topology_replay") {
        std::cerr << "Skipping topology_replay: no xVA topology-replay "
                     "runner is available for mixed callable books yet.\n";
      } else {
        throw std::invalid_argument("unknown method: " + method);
      }
    }
    validation_seconds += time_call([&] {
      if (has_scalar_reference) {
        apply_scalar_reference_diffs(rows, scalar_reference);
      } else {
        fill_reference_diffs(rows);
      }
    });
    const WorkloadShapeStats workload_shape =
        compute_workload_shape_stats(book, options.book);
    const CompressionStats compression_stats = compute_compression_stats(
        book, xva_config.exposure_times,
        options.cashflow_compression_policy);
    std::vector<MixedXvaBook> scheduling_books = netting_books;
    if (scheduling_books.empty()) {
      scheduling_books.push_back(book);
    }
    const SchedulingStats scheduling_stats = compute_scheduling_stats(
        scheduling_books, threads, options.scheduling_policy, &xva_config);
    const CsaStats csa_stats = compute_csa_stats(
        xva_config, workload_shape.netting_set_count);
    const BermudanExerciseStats bermudan_stats =
        compute_bermudan_exercise_stats(book, options.paths, options.seed);
    for (MethodRow& row : rows) {
      row.workload_shape = workload_shape;
      row.compression_stats = compression_stats;
      if (!row.compression_stats.enabled) {
        row.compression_stats.validation_mode = "off";
      } else if (row.validation_mode == "scalar_reference" &&
                 !row.reference_method.empty()) {
        row.compression_stats.validation_mode = "scalar_reference";
        row.compression_stats.value_max_abs_diff =
            std::max({row.cva_abs_diff_vs_reference,
                      row.dva_abs_diff_vs_reference,
                      row.bva_abs_diff_vs_reference});
        row.compression_stats.gradient_max_abs_diff =
            row.gradient_max_abs_diff_vs_reference;
      } else {
        row.compression_stats.validation_mode = "not_run";
      }
      row.scheduling_stats = scheduling_stats;
      row.csa_stats = csa_stats;
      row.bermudan_stats = bermudan_stats;
      row.validation_ms = validation_seconds * 1000.0;
    }

    const std::string csv_output =
        !options.output_csv.empty() ? options.output_csv : options.output;
    if (!csv_output.empty()) {
      const std::filesystem::path out_path(csv_output);
      if (out_path.has_parent_path()) {
        std::filesystem::create_directories(out_path.parent_path());
      }
      std::ofstream out(csv_output);
      write_benchmark_csv(out, rows);
    }
    if (!options.output_json.empty()) {
      const std::filesystem::path out_path(options.output_json);
      if (out_path.has_parent_path()) {
        std::filesystem::create_directories(out_path.parent_path());
      }
      std::ofstream out(options.output_json);
      write_benchmark_json(out, options, rows, cpu_features, threads);
    }
    if (csv_output.empty()) {
      print_build_metadata("bench_xva_comparisons");
      std::cout << "logical_threads=" << mc::logical_thread_count() << '\n';
      std::cout << "threads=" << threads << '\n';
      write_benchmark_csv(std::cout, rows);
    }
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
  return 0;
}




