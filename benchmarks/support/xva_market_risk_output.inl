#include "benchmarks/support/xva_market_risk_output.hpp"

#include "rates/xva/credit_spread_risk.hpp"
#include "rates/xva/xva_valuation.hpp"

namespace xva_bench {

MixedXvaBook bumped_model_sigma_book(const MixedXvaBook& book,
                                     double sigma_bump) {
  MixedXvaBook bumped = book;
  bumped.model.sigma += sigma_bump;
  const auto bump_workload = [sigma_bump](rates::CompiledRatesWorkload& w) {
    w.model.sigma += sigma_bump;
  };
  for (rates::CompiledRatesWorkload& workload : bumped.swaps) {
    bump_workload(workload);
  }
  for (rates::CompiledRatesWorkload& workload : bumped.swaptions) {
    bump_workload(workload);
  }
  for (rates::CompiledRatesWorkload& workload : bumped.bermudans) {
    bump_workload(workload);
  }
  refresh_max_steps(bumped);
  return bumped;
}

std::vector<MixedXvaBook> bumped_model_sigma_books(
    const std::vector<MixedXvaBook>& books,
    double sigma_bump) {
  std::vector<MixedXvaBook> bumped;
  bumped.reserve(books.size());
  for (const MixedXvaBook& book : books) {
    bumped.push_back(bumped_model_sigma_book(book, sigma_bump));
  }
  return bumped;
}

XvaRunResult combine_xva_results(const std::vector<XvaRunResult>& results,
                                 std::size_t active_inputs,
                                 std::size_t exposure_dates) {
  XvaRunResult combined;
  combined.xva.epe_profile.assign(exposure_dates, 0.0);
  combined.xva.ene_profile.assign(exposure_dates, 0.0);
  combined.xva.gradients.assign(active_inputs, 0.0);
  for (const XvaRunResult& result : results) {
    combined.xva.cva += result.xva.cva;
    combined.xva.dva += result.xva.dva;
    combined.xva.cva_minus_dva += result.xva.cva_minus_dva;
    combined.standard_error +=
        result.standard_error * result.standard_error;
    combined.average_tape_nodes += result.average_tape_nodes;
    combined.timing.merge(result.timing);
    for (std::size_t i = 0; i < exposure_dates; ++i) {
      combined.xva.epe_profile[i] += result.xva.epe_profile[i];
      combined.xva.ene_profile[i] += result.xva.ene_profile[i];
    }
    for (std::size_t i = 0; i < active_inputs; ++i) {
      combined.xva.gradients[i] += result.xva.gradients[i];
    }
  }
  combined.standard_error = std::sqrt(combined.standard_error);
  return combined;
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
    rates::XvaMode mode) {
  MarketRiskReport report;
  report.par_quote_gradients =
      rates::map_zero_rate_gradients_to_quote_gradients(
          xva.gradients, calibration.zero_rate_quote_jacobian,
          scenario.curve_quotes.par_rates.size());
  if (use_multi_curve) {
    report.ois_quote_gradients = rates::map_zero_rate_gradients_to_quote_gradients(
        xva.gradients, rates::ois_zero_rate_quote_jacobian_fd(ois_quotes),
        ois_quotes.rates.size());
    report.projection_3m_quote_gradients.assign(
        projection_3m_quotes.fixed_rates.size(), 0.0);
    report.projection_6m_quote_gradients.assign(
        projection_6m_quotes.fixed_rates.size(), 0.0);
  }
  report.swaption_vol_gradients.resize(
      calibration.path_sigma_vol_quote_jacobian.size(), 0.0);
  for (std::size_t i = 0; i < report.swaption_vol_gradients.size(); ++i) {
    report.swaption_vol_gradients[i] =
        path_sigma_gradient * calibration.path_sigma_vol_quote_jacobian[i];
  }
  report.credit_spread_gradients = rates::flat_credit_spread_gradients(
      exposure_times, xva.epe_profile, xva.ene_profile,
      scenario.credit.counterparty_spread, scenario.credit.own_spread,
      scenario.credit.counterparty_recovery, scenario.credit.own_recovery,
      mode);
  if (use_piecewise_credit_curve) {
    report.credit_spread_pillar_gradients =
        rates::credit_spread_pillar_gradients_fd(
            exposure_times, xva.epe_profile, xva.ene_profile, credit_curve,
            mode);
  }
  return report;
}

double run_market_scenario_bva(const rates::MarketScenario& scenario,
                               const MixedXvaSpec& spec,
                               const ComparisonOptions& options,
                               const std::vector<double>& exposure_times,
                               std::size_t threads) {
  const rates::MarketCalibrationResult calibration =
      rates::calibrate_market_scenario(scenario, spec.steps_per_year);
  MixedXvaBook book =
      make_market_mixed_xva_book(spec, exposure_times, calibration.curve,
                                 calibration.path_model);
  assign_netting_set_ids(book, netting_set_count_for_book(options.book),
                         options.book);
  const std::vector<MixedXvaBook> netting_books =
      partition_netting_books(book, netting_set_count_for_book(options.book));
  const rates::CreditSpreadCurveInputs credit_curve =
      make_credit_spread_curve_inputs(exposure_times, scenario.credit);
  rates::XvaConfig xva_config =
      options.credit_curve_mode == "piecewise"
          ? make_xva_config(exposure_times, credit_curve, options.mode)
          : make_xva_config(exposure_times, scenario.credit, options.mode);
  apply_csa_workload_terms(xva_config, options.book,
                           netting_set_count_for_book(options.book));
  return run_over_netting_books(
             netting_books, spec.active_inputs, options.exposure_dates,
             [&](const MixedXvaBook& netting_book) {
               return run_optimized_xva_parallel(netting_book, spec,
                                                 xva_config, threads);
             })
      .xva.cva_minus_dva;
}

SelectedBumpChecks selected_market_bump_checks(
    const rates::MarketScenario& scenario,
    const MixedXvaSpec& spec,
    const ComparisonOptions& options,
    const std::vector<double>& exposure_times,
    std::size_t threads) {
  SelectedBumpChecks checks;
  checks.enabled = true;
  const double par_bump = 1.0e-6;
  rates::MarketScenario par_up = scenario;
  rates::MarketScenario par_down = scenario;
  par_up.curve_quotes.par_rates[0] += par_bump;
  par_down.curve_quotes.par_rates[0] =
      std::max(0.0, par_down.curve_quotes.par_rates[0] - par_bump);
  checks.ois_quote_fd =
      (run_market_scenario_bva(par_up, spec, options, exposure_times,
                               threads) -
       run_market_scenario_bva(par_down, spec, options, exposure_times,
                               threads)) /
      (par_up.curve_quotes.par_rates[0] - par_down.curve_quotes.par_rates[0]);
  checks.projection_quote_fd = 0.0;

  const double vol_bump = 1.0e-4;
  rates::MarketScenario vol_up = scenario;
  rates::MarketScenario vol_down = scenario;
  vol_up.swaption_cube.vols[0] += vol_bump;
  vol_down.swaption_cube.vols[0] =
      std::max(0.0, vol_down.swaption_cube.vols[0] - vol_bump);
  checks.swaption_vol_fd =
      (run_market_scenario_bva(vol_up, spec, options, exposure_times,
                               threads) -
       run_market_scenario_bva(vol_down, spec, options, exposure_times,
                               threads)) /
      (vol_up.swaption_cube.vols[0] - vol_down.swaption_cube.vols[0]);

  const double credit_bump = 1.0e-6;
  rates::MarketScenario credit_up = scenario;
  rates::MarketScenario credit_down = scenario;
  credit_up.credit.counterparty_spread += credit_bump;
  credit_down.credit.counterparty_spread =
      std::max(0.0, credit_down.credit.counterparty_spread - credit_bump);
  checks.credit_spread_fd =
      (run_market_scenario_bva(credit_up, spec, options, exposure_times,
                               threads) -
       run_market_scenario_bva(credit_down, spec, options, exposure_times,
                               threads)) /
      (credit_up.credit.counterparty_spread -
       credit_down.credit.counterparty_spread);
  return checks;
}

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
                   std::size_t threads) {
  const std::size_t trades = spec.swap_trades +
                             spec.european_swaption_trades +
                             spec.bermudan_trades;
  MethodRow row;
  row.experiment = options.preset;
  row.book_name = options.book;
  row.method = method;
  row.xva_mode = xva_mode_name(options.mode);
  row.rate_curve_mode =
      options.rate_curve_mode == "multi" ? "multi_curve" : "single_curve";
  row.rate_curve_bootstrap =
      options.rate_curve_mode == "multi"
          ? rates::simplified_multi_curve_bootstrap_label()
          : "single curve par swap bootstrap";
  row.validation_mode = options.validation_mode;
  row.seed = spec.seed;
  row.num_paths = spec.paths;
  row.num_threads = threads;
  row.num_trades = trades;
  row.num_swaps = spec.swap_trades;
  row.num_european_swaptions = spec.european_swaption_trades;
  row.num_bermudans = spec.bermudan_trades;
  row.num_netting_sets = netting_set_count_for_book(options.book);
  row.num_exposure_dates = options.exposure_dates;
  row.num_risk_factors = spec.active_inputs;
  row.calibration_seconds = calibration_seconds;
  row.book_setup_seconds = book_setup_seconds;
  row.setup_seconds = calibration_seconds + book_setup_seconds;
  row.run_seconds = timed.median_seconds;
  row.total_seconds = row.setup_seconds + timed.median_seconds;
  row.median_run_seconds = timed.median_seconds;
  fill_kernel_timing(row, timed.result.timing);
  row.compile_ms = 0.0;
  row.setup_ms = row.setup_seconds * 1000.0;
  row.normal_generation_ms = row.rng_seconds * 1000.0;
  row.path_kernel_ms = (row.forward_seconds + row.discount_factor_seconds +
                        row.exposure_seconds) *
                       1000.0;
  row.reverse_ms = row.reverse_seconds * 1000.0;
  row.reduction_ms = row.reduction_seconds * 1000.0;
  row.chain_rule_ms = row.gradient_accum_seconds * 1000.0;
  row.total_ms = row.total_seconds * 1000.0;
  row.cold_total_ms = row.run_seconds * 1000.0;
  row.calibrated_mean_reversion = calibration.hull_white.mean_reversion;
  row.calibrated_sigma_mean = calibration.path_model.sigma;
  row.cva = timed.result.xva.cva;
  row.dva = timed.result.xva.dva;
  row.bva = timed.result.xva.cva_minus_dva;
  row.gradient_l1 = gradient_l1(timed.result.xva.gradients);
  row.gradient_l2 = gradient_l2(timed.result.xva.gradients);
  row.gradient_linf = gradient_linf(timed.result.xva.gradients);
  row.par_quote_gradient_l1 = gradient_l1(market_risk.par_quote_gradients);
  row.par_quote_gradient_linf = gradient_linf(market_risk.par_quote_gradients);
  row.ois_quote_gradient_l1 = gradient_l1(market_risk.ois_quote_gradients);
  row.ois_quote_gradient_linf =
      gradient_linf(market_risk.ois_quote_gradients);
  row.ois_quote_risk_status =
      market_risk.ois_quote_gradients.empty()
          ? "inactive_single_curve_use_par_quote_gradients"
          : "active_discount_curve_proxy";
  row.projection_3m_quote_gradient_l1 =
      gradient_l1(market_risk.projection_3m_quote_gradients);
  row.projection_3m_quote_gradient_linf =
      gradient_linf(market_risk.projection_3m_quote_gradients);
  row.projection_6m_quote_gradient_l1 =
      gradient_l1(market_risk.projection_6m_quote_gradients);
  row.projection_6m_quote_gradient_linf =
      gradient_linf(market_risk.projection_6m_quote_gradients);
  row.projection_quote_risk_status =
      market_risk.projection_3m_quote_gradients.empty() &&
              market_risk.projection_6m_quote_gradients.empty()
          ? "inactive_no_projection_curve_risk"
          : "reported_zero_in_simplified_multi_curve";
  row.swaption_vol_gradient_l1 =
      gradient_l1(market_risk.swaption_vol_gradients);
  row.swaption_vol_gradient_linf =
      gradient_linf(market_risk.swaption_vol_gradients);
  row.credit_spread_gradient_counterparty =
      market_risk.credit_spread_gradients
          .cva_minus_dva_counterparty_spread;
  row.credit_spread_gradient_own =
      market_risk.credit_spread_gradients.cva_minus_dva_own_spread;
  row.credit_pillar_count =
      market_risk.credit_spread_pillar_gradients.pillar_times.size();
  row.counterparty_credit_spread_gradients =
      market_risk.credit_spread_pillar_gradients
          .cva_minus_dva_counterparty_spreads;
  row.own_credit_spread_gradients =
      market_risk.credit_spread_pillar_gradients
          .cva_minus_dva_own_spreads;
  row.counterparty_credit_spread_gradient_l1 =
      gradient_l1(row.counterparty_credit_spread_gradients);
  row.counterparty_credit_spread_gradient_linf =
      gradient_linf(row.counterparty_credit_spread_gradients);
  row.own_credit_spread_gradient_l1 =
      gradient_l1(row.own_credit_spread_gradients);
  row.own_credit_spread_gradient_linf =
      gradient_linf(row.own_credit_spread_gradients);
  if (bump_checks.enabled && !market_risk.par_quote_gradients.empty()) {
    row.selected_par_quote_bump_error =
        std::abs(market_risk.par_quote_gradients[0] -
                 bump_checks.ois_quote_fd);
  }
  if (bump_checks.enabled) {
    if (!market_risk.ois_quote_gradients.empty()) {
      row.selected_ois_quote_bump_error =
          std::abs(market_risk.ois_quote_gradients[0] -
                   bump_checks.ois_quote_fd);
    } else if (!market_risk.par_quote_gradients.empty()) {
      row.selected_ois_quote_bump_error =
          std::abs(market_risk.par_quote_gradients[0] -
                   bump_checks.ois_quote_fd);
    }
    if (!market_risk.projection_3m_quote_gradients.empty()) {
      row.selected_projection_quote_bump_error =
          std::abs(market_risk.projection_3m_quote_gradients[0] -
                   bump_checks.projection_quote_fd);
    }
  }
  if (bump_checks.enabled && !market_risk.swaption_vol_gradients.empty()) {
    row.selected_swaption_vol_bump_error =
        std::abs(market_risk.swaption_vol_gradients[0] -
                 bump_checks.swaption_vol_fd);
  }
  if (bump_checks.enabled && row.credit_pillar_count == 0) {
    row.selected_credit_spread_bump_error =
        std::abs(row.credit_spread_gradient_counterparty -
                 bump_checks.credit_spread_fd);
  }
  if (row.credit_pillar_count != 0) {
    const rates::CreditSpreadCurveInputs credit_curve =
        make_credit_spread_curve_inputs(exposure_times, scenario.credit);
    const double pillar_bump = 1.0e-6;
    const auto pillar_value = [&](const rates::CreditSpreadCurveInputs& credit) {
      return rates::value_xva_profile_for_credit_risk(
                 rates::xva_config_from_credit_spread_curve(
                     exposure_times, credit, options.mode),
                 timed.result.xva.epe_profile, timed.result.xva.ene_profile)
          .cva_minus_dva;
    };
    rates::CreditSpreadCurveInputs up = credit_curve;
    rates::CreditSpreadCurveInputs down = credit_curve;
    up.counterparty_spreads[0] += pillar_bump;
    down.counterparty_spreads[0] =
        std::max(0.0, down.counterparty_spreads[0] - pillar_bump);
    const double c_fd =
        (pillar_value(up) - pillar_value(down)) /
        (up.counterparty_spreads[0] - down.counterparty_spreads[0]);
    row.selected_counterparty_credit_pillar_bump_error =
        std::abs(row.counterparty_credit_spread_gradients[0] - c_fd);

    up = credit_curve;
    down = credit_curve;
    up.own_spreads[0] += pillar_bump;
    down.own_spreads[0] =
        std::max(0.0, down.own_spreads[0] - pillar_bump);
    const double o_fd =
        (pillar_value(up) - pillar_value(down)) /
        (up.own_spreads[0] - down.own_spreads[0]);
    row.selected_own_credit_pillar_bump_error =
        std::abs(row.own_credit_spread_gradients[0] - o_fd);
  }
  row.paths_per_second = static_cast<double>(spec.paths) / timed.median_seconds;
  row.path_trades_per_second =
      static_cast<double>(spec.paths * trades) / timed.median_seconds;
  row.path_trade_exposure_evals_per_second =
      static_cast<double>(spec.paths * trades * options.exposure_dates) /
      timed.median_seconds;
  row.compression_policy =
      cashflow_compression_policy_name(options.cashflow_compression_policy);
  row.scheduling_policy =
      thread_scheduling_policy_name(options.scheduling_policy);
  row.exposure_workspace_policy =
      exposure_workspace_policy_name(resolve_exposure_workspace_policy(options));
  row.gradients = timed.result.xva.gradients;
  row.epe_profile = timed.result.xva.epe_profile;
  row.ene_profile = timed.result.xva.ene_profile;
  row.par_quote_gradients = market_risk.par_quote_gradients;
  row.ois_quote_gradients = market_risk.ois_quote_gradients;
  row.projection_3m_quote_gradients =
      market_risk.projection_3m_quote_gradients;
  row.projection_6m_quote_gradients =
      market_risk.projection_6m_quote_gradients;
  row.swaption_vol_gradients = market_risk.swaption_vol_gradients;
  return row;
}

void fill_reference_diffs(std::vector<MethodRow>& rows) {
  for (MethodRow& row : rows) {
    row.reference_method.clear();
  }
}

void apply_scalar_reference_diffs(std::vector<MethodRow>& rows,
                                  const XvaRunResult& reference) {
  for (MethodRow& row : rows) {
    row.reference_method = "scalar_reference";
    row.cva_abs_diff_vs_reference = std::abs(row.cva - reference.xva.cva);
    row.dva_abs_diff_vs_reference = std::abs(row.dva - reference.xva.dva);
    row.bva_abs_diff_vs_reference =
        std::abs(row.bva - reference.xva.cva_minus_dva);
    row.gradient_max_abs_diff_vs_reference =
        max_abs_diff(row.gradients, reference.xva.gradients);
    row.value_abs_diff = row.bva_abs_diff_vs_reference;
    row.epe_profile_max_abs_diff =
        max_abs_diff(row.epe_profile, reference.xva.epe_profile);
    row.ene_profile_max_abs_diff =
        max_abs_diff(row.ene_profile, reference.xva.ene_profile);
  }
}

void write_csv_header(std::ostream& out) {
  out << "experiment,book_name,method,xva_mode,seed,"
         "rate_curve_mode,rate_curve_bootstrap,validation_mode,"
         "num_paths,num_threads,num_trades,num_swaps,num_european_swaptions,"
         "num_bermudans,num_netting_sets,num_exposure_dates,num_risk_factors,"
         "setup_seconds,calibration_seconds,book_setup_seconds,run_seconds,"
         "total_seconds,median_run_seconds,rng_seconds,forward_seconds,"
         "discount_factor_seconds,exposure_seconds,reverse_seconds,"
         "gradient_accum_seconds,reduction_seconds,dominant_runtime_component,"
         "dominant_runtime_seconds,calibrated_mean_reversion,"
         "calibrated_sigma_mean,risk_free_value,cva,dva,bva,gradient_l1,"
         "gradient_l2,gradient_linf,par_quote_gradient_l1,"
         "par_quote_gradient_linf,ois_quote_risk_status,ois_quote_gradient_l1,"
         "ois_quote_gradient_linf,projection_3m_quote_gradient_l1,"
         "projection_3m_quote_gradient_linf,projection_6m_quote_gradient_l1,"
         "projection_6m_quote_gradient_linf,projection_quote_risk_status,"
         "swaption_vol_gradient_l1,"
         "swaption_vol_gradient_linf,credit_spread_gradient_counterparty,"
         "credit_spread_gradient_own,credit_pillar_count,"
         "counterparty_credit_spread_gradient_l1,"
         "counterparty_credit_spread_gradient_linf,"
         "own_credit_spread_gradient_l1,own_credit_spread_gradient_linf,"
         "selected_par_quote_bump_error,selected_ois_quote_bump_error,"
         "selected_projection_quote_bump_error,"
         "selected_swaption_vol_bump_error,selected_credit_spread_bump_error,"
         "selected_counterparty_credit_pillar_bump_error,"
         "selected_own_credit_pillar_bump_error,"
         "reference_method,cva_abs_diff_vs_reference,dva_abs_diff_vs_reference,"
         "bva_abs_diff_vs_reference,gradient_max_abs_diff_vs_reference,"
         "value_abs_diff,epe_profile_max_abs_diff,ene_profile_max_abs_diff,"
         "quote_gradient_max_abs_diff,compile_ms,setup_ms,"
         "normal_generation_ms,path_kernel_ms,reverse_ms,reduction_ms,"
         "chain_rule_ms,total_ms,cold_total_ms,warm_min_ms,"
         "warm_median_ms,warm_mean_ms,warm_std_ms,warm_p95_ms,"
         "warm_p99_ms,warm_max_ms,validation_ms,prepared_min_ms,"
         "prepared_median_ms,prepared_mean_ms,prepared_std_ms,"
         "prepared_p95_ms,prepared_p99_ms,prepared_max_ms,"
         "prepared_includes_normals,cashflow_compression_policy,"
         "scheduling_policy,exposure_workspace_policy,thread_cost_min,thread_cost_max,"
         "thread_cost_mean,thread_cost_imbalance_ratio,"
         "collateralization_mode,margin_call_convention,"
         "margin_period_of_risk_years,margin_call_frequency_years,"
         "counterparty_threshold,own_threshold,counterparty_mta,own_mta,"
         "counterparty_independent_amount,own_independent_amount,"
         "collateral_rate,collateral_spread,rehypothecation_allowed,"
         "num_uncollateralized_netting_sets,num_vm_netting_sets,"
         "num_vm_ia_netting_sets,avg_margin_period_of_risk_years,"
         "p95_margin_period_of_risk_years,"
         "compression_enabled,raw_cashflows,compressed_cashflows,"
         "compression_ratio,raw_forward_cashflow_visits,"
         "compressed_forward_cashflow_visits,raw_reverse_scatter_ops,"
         "compressed_reverse_scatter_ops,compression_compile_overhead_ms,"
         "compression_validation_mode,compression_value_max_abs_diff,"
         "compression_gradient_max_abs_diff,"
         "bermudan_exercise_model,bermudan_exercise_dates,"
         "bermudan_avg_exercise_probability,"
         "bermudan_max_near_boundary_fraction,"
         "bermudan_reference_value_abs_diff,"
         "product_count,swap_count,"
         "european_swaption_count,bermudan_count,cashflow_count,event_count,"
         "exposure_count,netting_set_count,active_input_count,"
         "avg_trades_per_netting_set,p50_trades_per_netting_set,"
         "p95_trades_per_netting_set,max_trades_per_netting_set,"
         "avg_cashflows_per_product,p95_cashflows_per_product,"
         "max_cashflows_per_product,estimated_product_exposure_visits,"
         "estimated_cashflow_visits,estimated_reverse_scatter_ops,"
         "workspace_bytes,"
         "paths_per_second,path_trades_per_second,"
         "path_trade_exposure_evals_per_second\n";
}

void write_csv_row(std::ostream& out, const MethodRow& row) {
  out << row.experiment << ',' << row.book_name << ',' << row.method << ','
      << row.xva_mode << ',' << row.seed << ',' << row.rate_curve_mode << ','
      << row.rate_curve_bootstrap << ',' << row.validation_mode << ','
      << row.num_paths << ','
      << row.num_threads << ',' << row.num_trades << ',' << row.num_swaps << ','
      << row.num_european_swaptions << ',' << row.num_bermudans << ','
      << row.num_netting_sets << ',' << row.num_exposure_dates << ','
      << row.num_risk_factors << ',' << row.setup_seconds << ','
      << row.calibration_seconds << ',' << row.book_setup_seconds << ','
      << row.run_seconds << ',' << row.total_seconds << ','
      << row.median_run_seconds << ',' << row.rng_seconds << ','
      << row.forward_seconds << ',' << row.discount_factor_seconds << ','
      << row.exposure_seconds << ',' << row.reverse_seconds << ','
      << row.gradient_accum_seconds << ',' << row.reduction_seconds << ','
      << row.dominant_runtime_component << ','
      << row.dominant_runtime_seconds << ','
      << row.calibrated_mean_reversion << ','
      << row.calibrated_sigma_mean << ',' << row.risk_free_value << ','
      << row.cva << ',' << row.dva << ',' << row.bva << ','
      << row.gradient_l1 << ',' << row.gradient_l2 << ','
      << row.gradient_linf << ',' << row.par_quote_gradient_l1 << ','
      << row.par_quote_gradient_linf << ',' << row.ois_quote_risk_status
      << ',' << row.ois_quote_gradient_l1
      << ',' << row.ois_quote_gradient_linf << ','
      << row.projection_3m_quote_gradient_l1 << ','
      << row.projection_3m_quote_gradient_linf << ','
      << row.projection_6m_quote_gradient_l1 << ','
      << row.projection_6m_quote_gradient_linf << ','
      << row.projection_quote_risk_status << ','
      << row.swaption_vol_gradient_l1 << ','
      << row.swaption_vol_gradient_linf << ','
      << row.credit_spread_gradient_counterparty << ','
      << row.credit_spread_gradient_own << ',' << row.credit_pillar_count
      << ',' << row.counterparty_credit_spread_gradient_l1 << ','
      << row.counterparty_credit_spread_gradient_linf << ','
      << row.own_credit_spread_gradient_l1 << ','
      << row.own_credit_spread_gradient_linf << ','
      << row.selected_par_quote_bump_error << ','
      << row.selected_ois_quote_bump_error << ','
      << row.selected_projection_quote_bump_error << ','
      << row.selected_swaption_vol_bump_error << ','
      << row.selected_credit_spread_bump_error << ','
      << row.selected_counterparty_credit_pillar_bump_error << ','
      << row.selected_own_credit_pillar_bump_error << ','
      << row.reference_method << ','
      << row.cva_abs_diff_vs_reference << ','
      << row.dva_abs_diff_vs_reference << ','
      << row.bva_abs_diff_vs_reference << ','
      << row.gradient_max_abs_diff_vs_reference << ','
      << row.value_abs_diff << ',' << row.epe_profile_max_abs_diff << ','
      << row.ene_profile_max_abs_diff << ','
      << row.quote_gradient_max_abs_diff << ',' << row.compile_ms << ','
      << row.setup_ms << ',' << row.normal_generation_ms << ','
      << row.path_kernel_ms << ',' << row.reverse_ms << ','
      << row.reduction_ms << ',' << row.chain_rule_ms << ','
      << row.total_ms << ',' << row.cold_total_ms << ','
      << row.warm_min_ms << ',' << row.warm_median_ms << ','
      << row.warm_mean_ms << ',' << row.warm_std_ms << ','
      << row.warm_p95_ms << ',' << row.warm_p99_ms << ','
      << row.warm_max_ms << ',' << row.validation_ms << ','
      << row.prepared_min_ms << ',' << row.prepared_median_ms << ','
      << row.prepared_mean_ms << ',' << row.prepared_std_ms << ','
      << row.prepared_p95_ms << ',' << row.prepared_p99_ms << ','
      << row.prepared_max_ms << ','
      << (row.prepared_includes_normals ? "true" : "false") << ','
      << row.compression_policy << ',' << row.scheduling_policy << ','
      << row.exposure_workspace_policy << ','
      << row.scheduling_stats.min_estimated_thread_cost << ','
      << row.scheduling_stats.max_estimated_thread_cost << ','
      << row.scheduling_stats.mean_estimated_thread_cost << ','
      << row.scheduling_stats.imbalance_ratio << ','
      << row.csa_stats.collateralization_mode << ','
      << row.csa_stats.margin_call_convention << ','
      << row.csa_stats.margin_period_of_risk_years << ','
      << row.csa_stats.margin_call_frequency_years << ','
      << row.csa_stats.counterparty_threshold << ','
      << row.csa_stats.own_threshold << ','
      << row.csa_stats.counterparty_mta << ','
      << row.csa_stats.own_mta << ','
      << row.csa_stats.counterparty_independent_amount << ','
      << row.csa_stats.own_independent_amount << ','
      << row.csa_stats.collateral_rate << ','
      << row.csa_stats.collateral_spread << ','
      << (row.csa_stats.rehypothecation_allowed ? "true" : "false") << ','
      << row.csa_stats.num_uncollateralized_netting_sets << ','
      << row.csa_stats.num_vm_netting_sets << ','
      << row.csa_stats.num_vm_ia_netting_sets << ','
      << row.csa_stats.avg_margin_period_of_risk_years << ','
      << row.csa_stats.p95_margin_period_of_risk_years << ','
      << (row.compression_stats.enabled ? "true" : "false") << ','
      << row.compression_stats.raw_cashflows << ','
      << row.compression_stats.compressed_cashflows << ','
      << row.compression_stats.compression_ratio << ','
      << row.compression_stats.raw_forward_cashflow_visits << ','
      << row.compression_stats.compressed_forward_cashflow_visits << ','
      << row.compression_stats.raw_reverse_scatter_ops << ','
      << row.compression_stats.compressed_reverse_scatter_ops << ','
      << row.compression_stats.compile_overhead_ms << ','
      << row.compression_stats.validation_mode << ','
      << row.compression_stats.value_max_abs_diff << ','
      << row.compression_stats.gradient_max_abs_diff << ','
      << row.bermudan_stats.exercise_model << ','
      << row.bermudan_stats.exercise_dates << ','
      << row.bermudan_stats.avg_exercise_probability << ','
      << row.bermudan_stats.max_near_boundary_fraction << ','
      << row.bermudan_stats.reference_value_abs_diff << ','
      << row.workload_shape.product_count << ','
      << row.workload_shape.swap_count << ','
      << row.workload_shape.european_swaption_count << ','
      << row.workload_shape.bermudan_count << ','
      << row.workload_shape.cashflow_count << ','
      << row.workload_shape.event_count << ','
      << row.workload_shape.exposure_count << ','
      << row.workload_shape.netting_set_count << ','
      << row.workload_shape.active_input_count << ','
      << row.workload_shape.avg_trades_per_netting_set << ','
      << row.workload_shape.p50_trades_per_netting_set << ','
      << row.workload_shape.p95_trades_per_netting_set << ','
      << row.workload_shape.max_trades_per_netting_set << ','
      << row.workload_shape.avg_cashflows_per_product << ','
      << row.workload_shape.p95_cashflows_per_product << ','
      << row.workload_shape.max_cashflows_per_product << ','
      << row.workload_shape.estimated_product_exposure_visits << ','
      << row.workload_shape.estimated_cashflow_visits << ','
      << row.workload_shape.estimated_reverse_scatter_ops << ','
      << row.workload_shape.workspace_bytes << ','
      << row.paths_per_second << ',' << row.path_trades_per_second << ','
      << row.path_trade_exposure_evals_per_second << '\n';
}

}  // namespace xva_bench
