#include "benchmarks/support/xva_exposure_scalar.hpp"
#include "benchmarks/support/xva_exposure_bermudan.hpp"
#include "benchmarks/support/xva_exposure_reductions.hpp"
#include "benchmarks/support/xva_mixed_mc_methods.hpp"
#include "rates/xva/csa_exposure.hpp"

namespace xva_bench {

void xva_forward_event_dfs(const rates::CompiledRatesWorkload& workload,
                           const double* normals,
                           XvaTradeWorkspace& workspace) {
  const double dt = workload.grid.dt;
  const double phi = std::exp(-workload.model.mean_reversion * dt);
  const double shock_scale = workload.model.sigma * std::sqrt(dt);
  double factor = 0.0;
  double log_df = 0.0;
  for (std::size_t step = 0; step < workload.grid.steps; ++step) {
    factor = phi * factor + shock_scale * normals[step];
    log_df -= dt * (workload.curve_steps.zero_rate[step] + factor);
    const std::size_t begin = workload.grid.first_event_at_step[step];
    const std::size_t end = begin + workload.grid.event_count_at_step[step];
    for (std::size_t event = begin; event < end; ++event) {
      workspace.event_dfs[event] = std::exp(log_df);
    }
  }
}

void xva_reverse_event_adjoints(const rates::CompiledRatesWorkload& workload,
                                XvaTradeWorkspace& workspace) {
  std::fill(workspace.gradient.begin(), workspace.gradient.end(), 0.0);
  double log_adjoint_carry = 0.0;
  for (std::size_t step = workload.grid.steps; step > 0; --step) {
    const std::size_t step_index = step - 1;
    const std::size_t begin = workload.grid.first_event_at_step[step_index];
    const std::size_t end = begin + workload.grid.event_count_at_step[step_index];
    for (std::size_t event = end; event > begin; --event) {
      const std::size_t index = event - 1;
      log_adjoint_carry +=
          workspace.event_df_adjoints[index] * workspace.event_dfs[index];
    }
    const double zero_adjoint = -workload.grid.dt * log_adjoint_carry;
    if (workload.curve_steps.scatter_count[step_index] >= 1) {
      workspace.gradient[workload.curve_steps.scatter_first_idx[step_index]] +=
          workload.curve_steps.scatter_first_weight[step_index] * zero_adjoint;
      if (workload.curve_steps.scatter_count[step_index] == 2) {
        workspace.gradient[workload.curve_steps.scatter_second_idx[step_index]] +=
            workload.curve_steps.scatter_second_weight[step_index] * zero_adjoint;
      }
    }
  }
}

double swap_future_mtm(const rates::CompiledRatesWorkload& workload,
                       std::uint32_t exposure_event,
                       const XvaTradeWorkspace& workspace) {
  const std::uint32_t exposure_step = workload.grid.step_index[exposure_event];
  const rates::ProductDefinition& product = workload.products.front();
  if (exposure_step >= product.maturity_step) {
    return 0.0;
  }
  double mtm = product.value_offset * workspace.event_dfs[exposure_event];
  for (const rates::CashflowEvent& cashflow : workload.cashflows) {
    if (cashflow.event_step > exposure_step) {
      mtm += cashflow.amount * workspace.event_dfs[cashflow.event_index];
    }
  }
  return mtm;
}

void add_swap_future_adjoints(const rates::CompiledRatesWorkload& workload,
                              std::uint32_t exposure_event,
                              double coeff,
                              XvaTradeWorkspace& workspace) {
  const std::uint32_t exposure_step = workload.grid.step_index[exposure_event];
  const rates::ProductDefinition& product = workload.products.front();
  if (exposure_step >= product.maturity_step) {
    return;
  }
  workspace.event_df_adjoints[exposure_event] += coeff * product.value_offset;
  for (const rates::CashflowEvent& cashflow : workload.cashflows) {
    if (cashflow.event_step > exposure_step) {
      workspace.event_df_adjoints[cashflow.event_index] +=
          coeff * cashflow.amount;
    }
  }
}

double european_future_mtm(const rates::CompiledRatesWorkload& workload,
                           std::uint32_t exposure_event,
                           const XvaTradeWorkspace& workspace) {
  const rates::ExerciseEvent& exercise = workload.exercises.front();
  if (workload.grid.step_index[exposure_event] >= exercise.event_step) {
    return 0.0;
  }
  double intrinsic = 0.0;
  const std::size_t begin = exercise.first_underlying_cashflow;
  const std::size_t end = begin + exercise.underlying_cashflow_count;
  for (std::size_t cashflow = begin; cashflow < end; ++cashflow) {
    intrinsic += workload.cashflows[cashflow].amount *
                 workspace.event_dfs[workload.cashflows[cashflow].event_index];
  }
  return intrinsic > 0.0 ? intrinsic : 0.0;
}

void add_european_future_adjoints(const rates::CompiledRatesWorkload& workload,
                                  std::uint32_t exposure_event,
                                  double coeff,
                                  const XvaTradeWorkspace& read_workspace,
                                  XvaTradeWorkspace& workspace) {
  const rates::ExerciseEvent& exercise = workload.exercises.front();
  if (workload.grid.step_index[exposure_event] >= exercise.event_step ||
      european_future_mtm(workload, exposure_event, read_workspace) <= 0.0) {
    return;
  }
  const std::size_t begin = exercise.first_underlying_cashflow;
  const std::size_t end = begin + exercise.underlying_cashflow_count;
  for (std::size_t cashflow = begin; cashflow < end; ++cashflow) {
    const rates::CashflowEvent& event = workload.cashflows[cashflow];
    workspace.event_df_adjoints[event.event_index] += coeff * event.amount;
  }
}

void add_swap_profile_to_net(const XvaTradeExposureSchedule& schedule,
                             const XvaTradeWorkspace& workspace,
                             std::vector<double>& net_values) {
  const std::size_t exposures = schedule.event_indices.size();
  const std::size_t net_offset =
      net_values.size() == exposures ? 0 : schedule.netting_set_id * exposures;
  double running_cashflow_value = 0.0;
  const std::vector<std::uint32_t>& event_steps =
      schedule.cashflow_run_event_steps.empty()
          ? schedule.cashflow_event_steps
          : schedule.cashflow_run_event_steps;
  const std::vector<std::uint32_t>& event_indices =
      schedule.cashflow_run_event_indices.empty()
          ? schedule.cashflow_event_indices
          : schedule.cashflow_run_event_indices;
  const std::vector<double>& amounts =
      schedule.cashflow_run_amounts.empty() ? schedule.cashflow_amounts
                                            : schedule.cashflow_run_amounts;
  const std::uint32_t* const cashflow_event_steps = event_steps.data();
  const std::uint32_t* const cashflow_event_indices = event_indices.data();
  const double* const cashflow_amounts = amounts.data();
  std::size_t cashflow_cursor = amounts.size();
  for (std::size_t exposure = schedule.event_indices.size(); exposure > 0;) {
    --exposure;
    const std::uint32_t exposure_step = schedule.event_steps[exposure];
    while (cashflow_cursor > 0 &&
           cashflow_event_steps[cashflow_cursor - 1] > exposure_step) {
      running_cashflow_value +=
          cashflow_amounts[cashflow_cursor - 1] *
          workspace.event_dfs[cashflow_event_indices[cashflow_cursor - 1]];
      --cashflow_cursor;
    }
    const double value_offset =
        schedule.exposure_value_offsets.empty()
            ? schedule.value_offset
            : schedule.exposure_value_offsets[exposure];
    if (!schedule.exposure_value_offsets.empty() ||
        exposure_step < schedule.maturity_step) {
      net_values[net_offset + exposure] +=
          value_offset * workspace.event_dfs[schedule.event_indices[exposure]] +
          running_cashflow_value;
    }
  }
}

void add_swap_profile_adjoints(const XvaTradeExposureSchedule& schedule,
                               const std::vector<double>& exposure_coefficients,
                               XvaTradeWorkspace& workspace) {
  const std::size_t exposures = schedule.event_indices.size();
  const std::size_t net_offset = exposure_coefficients.size() == exposures
                                     ? 0
                                     : schedule.netting_set_id * exposures;
  double prefix_coeff = 0.0;
  std::size_t exposure_cursor = 0;
  const std::vector<std::uint32_t>& event_steps =
      schedule.cashflow_run_event_steps.empty()
          ? schedule.cashflow_event_steps
          : schedule.cashflow_run_event_steps;
  const std::vector<std::uint32_t>& event_indices =
      schedule.cashflow_run_event_indices.empty()
          ? schedule.cashflow_event_indices
          : schedule.cashflow_run_event_indices;
  const std::vector<double>& amounts =
      schedule.cashflow_run_amounts.empty() ? schedule.cashflow_amounts
                                            : schedule.cashflow_run_amounts;
  const std::uint32_t* const cashflow_event_steps = event_steps.data();
  const std::uint32_t* const cashflow_event_indices = event_indices.data();
  const double* const cashflow_amounts = amounts.data();
  for (std::size_t cashflow = 0; cashflow < amounts.size(); ++cashflow) {
    while (exposure_cursor < schedule.event_steps.size() &&
           schedule.event_steps[exposure_cursor] <
               cashflow_event_steps[cashflow]) {
      if (schedule.event_steps[exposure_cursor] < schedule.maturity_step) {
        prefix_coeff += exposure_coefficients[net_offset + exposure_cursor];
      }
      ++exposure_cursor;
    }
    if (prefix_coeff != 0.0) {
      workspace.event_df_adjoints[cashflow_event_indices[cashflow]] +=
          prefix_coeff * cashflow_amounts[cashflow];
    }
  }

  for (std::size_t exposure = 0; exposure < schedule.event_indices.size();
       ++exposure) {
    const double value_offset =
        schedule.exposure_value_offsets.empty()
            ? schedule.value_offset
            : schedule.exposure_value_offsets[exposure];
    const double coeff = exposure_coefficients[net_offset + exposure];
    if (coeff != 0.0 &&
        (!schedule.exposure_value_offsets.empty() ||
         schedule.event_steps[exposure] < schedule.maturity_step)) {
      workspace.event_df_adjoints[schedule.event_indices[exposure]] +=
          coeff * value_offset;
    }
  }
}

double european_exercise_intrinsic(const XvaTradeExposureSchedule& schedule,
                                   const XvaTradeWorkspace& workspace) {
  double intrinsic = 0.0;
  if (!schedule.exercise_first_run.empty()) {
    const std::size_t begin = schedule.exercise_first_run.front();
    const std::size_t end = begin + schedule.exercise_run_count.front();
    for (std::size_t run = begin; run < end; ++run) {
      intrinsic += schedule.cashflow_run_amounts[run] *
                   workspace.event_dfs[schedule.cashflow_run_event_indices[run]];
    }
  } else {
    const std::size_t begin = schedule.exercise_first_cashflow.front();
    const std::size_t end = begin + schedule.exercise_cashflow_count.front();
    const std::uint32_t* const cashflow_event_indices =
        schedule.cashflow_event_indices.data();
    const double* const cashflow_amounts = schedule.cashflow_amounts.data();
    for (std::size_t cashflow = begin; cashflow < end; ++cashflow) {
      intrinsic += cashflow_amounts[cashflow] *
                   workspace.event_dfs[cashflow_event_indices[cashflow]];
    }
  }
  return intrinsic;
}

void add_european_profile_to_net(const XvaTradeExposureSchedule& schedule,
                                 double intrinsic,
                                 std::vector<double>& net_values) {
  if (intrinsic <= 0.0) {
    return;
  }
  const std::size_t exposures = schedule.event_indices.size();
  const std::size_t net_offset =
      net_values.size() == exposures ? 0 : schedule.netting_set_id * exposures;
  for (std::size_t exposure = 0;
       exposure < schedule.first_exercise_live_exposure_count;
       ++exposure) {
    net_values[net_offset + exposure] += intrinsic;
  }
}

void add_european_profile_adjoints(
    const XvaTradeExposureSchedule& schedule,
    const std::vector<double>& exposure_coefficients,
    double intrinsic,
    XvaTradeWorkspace& workspace) {
  if (intrinsic <= 0.0) {
    return;
  }
  const std::size_t exposures = schedule.event_indices.size();
  const std::size_t net_offset = exposure_coefficients.size() == exposures
                                     ? 0
                                     : schedule.netting_set_id * exposures;
  double coeff_sum = 0.0;
  for (std::size_t exposure = 0;
       exposure < schedule.first_exercise_live_exposure_count;
       ++exposure) {
    coeff_sum += exposure_coefficients[net_offset + exposure];
  }
  if (coeff_sum == 0.0) {
    return;
  }
  if (!schedule.exercise_first_run.empty()) {
    const std::size_t begin = schedule.exercise_first_run.front();
    const std::size_t end = begin + schedule.exercise_run_count.front();
    for (std::size_t run = begin; run < end; ++run) {
      workspace.event_df_adjoints[schedule.cashflow_run_event_indices[run]] +=
          coeff_sum * schedule.cashflow_run_amounts[run];
    }
  } else {
    const std::size_t begin = schedule.exercise_first_cashflow.front();
    const std::size_t end = begin + schedule.exercise_cashflow_count.front();
    const std::uint32_t* const cashflow_event_indices =
        schedule.cashflow_event_indices.data();
    const double* const cashflow_amounts = schedule.cashflow_amounts.data();
    for (std::size_t cashflow = begin; cashflow < end; ++cashflow) {
      workspace.event_df_adjoints[cashflow_event_indices[cashflow]] +=
          coeff_sum * cashflow_amounts[cashflow];
    }
  }
}

aad::FastActive sparse_active_log_discount(
    const rates::SparsePathData& path,
    const std::vector<aad::FastActive>& zero_rates,
    std::size_t point,
    const aad::TapeMath& math) {
  const rates::SparsePathPointData& p = path.points[point];
  aad::FastActive zero_rate = zero_rates[p.left];
  if (p.left != p.right) {
    zero_rate = math.linear_combination_2(
        p.w_left, zero_rates[p.left], p.w_right, zero_rates[p.right]);
  }
  return math.mul(-path.grid.times[point], zero_rate);
}

void sparse_active_forward_discount_factors(
    const MixedXvaBook& book,
    const std::vector<aad::FastActive>& zero_rates,
    const double* normals,
    std::vector<aad::FastActive>& dfs,
    const aad::TapeMath& math) {
  const rates::SparsePathData& path = book.sparse_path;
  if (dfs.size() != path.grid.times.size()) {
    dfs.resize(path.grid.times.size());
  }
  dfs[0] = math.constant(1.0);
  aad::FastActive previous_log_d0 = math.constant(0.0);
  aad::FastActive log_df = math.constant(0.0);
  double x = 0.0;
  for (std::size_t interval = 0; interval < path.intervals.size(); ++interval) {
    const rates::SparsePathIntervalData& step = path.intervals[interval];
    const double z1 = normals[2 * interval];
    const double z2 = normals[2 * interval + 1];
    const double eta = step.eta_z1 * z1;
    const double integral_x =
        step.beta * x + step.integral_z1 * z1 + step.integral_z2 * z2;
    x = step.phi * x + eta;

    const aad::FastActive next_log_d0 =
        sparse_active_log_discount(path, zero_rates, interval + 1, math);
    log_df = math.add(log_df, math.add_scaled(next_log_d0, -1.0,
                                              previous_log_d0));
    log_df = math.add(log_df, math.constant(-integral_x));
    dfs[interval + 1] = math.exp(log_df);
    previous_log_d0 = next_log_d0;
  }
}

void active_add_swap_profile_to_net(
    const XvaTradeExposureSchedule& schedule,
    const std::vector<aad::FastActive>& dfs,
    std::vector<aad::FastActive>& net_values,
    const aad::TapeMath& math) {
  aad::FastActive running_cashflow_value = math.constant(0.0);
  const std::vector<std::uint32_t>& event_steps =
      schedule.cashflow_run_event_steps.empty()
          ? schedule.cashflow_event_steps
          : schedule.cashflow_run_event_steps;
  const std::vector<std::uint32_t>& event_indices =
      schedule.cashflow_run_event_indices.empty()
          ? schedule.cashflow_event_indices
          : schedule.cashflow_run_event_indices;
  const std::vector<double>& amounts =
      schedule.cashflow_run_amounts.empty() ? schedule.cashflow_amounts
                                            : schedule.cashflow_run_amounts;
  std::size_t cashflow_cursor = amounts.size();
  for (std::size_t exposure = schedule.event_indices.size(); exposure > 0;) {
    --exposure;
    const std::uint32_t exposure_step = schedule.event_steps[exposure];
    while (cashflow_cursor > 0 &&
           event_steps[cashflow_cursor - 1] > exposure_step) {
      running_cashflow_value = math.add_scaled(
          running_cashflow_value, amounts[cashflow_cursor - 1],
          dfs[event_indices[cashflow_cursor - 1]]);
      --cashflow_cursor;
    }
    if (exposure_step < schedule.maturity_step) {
      net_values[exposure] = math.add(
          net_values[exposure],
          math.add_scaled(running_cashflow_value, schedule.value_offset,
                          dfs[schedule.event_indices[exposure]]));
    }
  }
}

aad::FastActive active_european_exercise_intrinsic(
    const XvaTradeExposureSchedule& schedule,
    const std::vector<aad::FastActive>& dfs,
    const aad::TapeMath& math) {
  aad::FastActive intrinsic = math.constant(0.0);
  const std::size_t begin = schedule.exercise_first_run.front();
  const std::size_t end = begin + schedule.exercise_run_count.front();
  for (std::size_t run = begin; run < end; ++run) {
    intrinsic = math.add_scaled(
        intrinsic, schedule.cashflow_run_amounts[run],
        dfs[schedule.cashflow_run_event_indices[run]]);
  }
  return intrinsic;
}

void active_add_european_profile_to_net(
    const XvaTradeExposureSchedule& schedule,
    const aad::FastActive& intrinsic,
    std::vector<aad::FastActive>& net_values,
    const aad::TapeMath& math) {
  if (intrinsic.value <= 0.0) {
    return;
  }
  for (std::size_t exposure = 0;
       exposure < schedule.first_exercise_live_exposure_count; ++exposure) {
    net_values[exposure] = math.add(net_values[exposure], intrinsic);
  }
}

aad::FastActive active_csa_collateral_target(
    const rates::CsaTerms& terms,
    const aad::FastActive& margin_value,
    const aad::FastActive& previous_collateral,
    const aad::TapeMath& math) {
  if (rates::csa_counterparty_posts_allowed(terms) &&
      margin_value.value >
          terms.counterparty_threshold +
              terms.counterparty_min_transfer_amount) {
    return math.fma(1.0, margin_value,
                    -terms.counterparty_threshold +
                        rates::csa_counterparty_independent_amount(terms));
  }
  if (rates::csa_own_posts_allowed(terms) &&
      margin_value.value < -terms.own_threshold -
                             terms.own_min_transfer_amount) {
    return math.fma(1.0, margin_value,
                    terms.own_threshold -
                        rates::csa_own_independent_amount(terms));
  }
  return previous_collateral;
}

void active_apply_csa_exposure_path(
    const rates::CsaTerms& terms,
    const std::vector<double>& exposure_times,
    const std::vector<aad::FastActive>& raw_net_mtm,
    const rates::XvaDefaultWeights& default_weights,
    double counterparty_lgd,
    double own_lgd,
    XvaWorkerPartial& partial,
    aad::FastActive& objective,
    const aad::TapeMath& math) {
  if (rates::csa_is_uncollateralized(terms)) {
    for (std::size_t exposure = 0; exposure < raw_net_mtm.size(); ++exposure) {
      const aad::FastActive& net = raw_net_mtm[exposure];
      partial.epe_sum[exposure] += std::max(net.value, 0.0);
      partial.ene_sum[exposure] += std::max(-net.value, 0.0);
      if (net.value > 0.0) {
        objective = math.add_scaled(
            objective,
            counterparty_lgd * default_weights.cva_default_weights[exposure],
            net);
      } else if (net.value < 0.0) {
        objective = math.add_scaled(
            objective,
            own_lgd * default_weights.dva_default_weights[exposure], net);
      }
    }
    return;
  }

  std::vector<aad::FastActive> collateral(
      raw_net_mtm.size(),
      math.constant(rates::csa_independent_collateral(terms)));
  aad::FastActive previous_collateral =
      math.constant(rates::csa_independent_collateral(terms));
  for (std::size_t exposure = 0; exposure < raw_net_mtm.size(); ++exposure) {
    const std::size_t observation = rates::csa_margin_observation_index(
        exposure_times, exposure, terms.margin_period_of_risk_years);
    if (observation != rates::CsaExposurePathScratch::no_observation()) {
      collateral[exposure] = active_csa_collateral_target(
          terms, raw_net_mtm[observation], previous_collateral, math);
    }
    const aad::FastActive collateralized =
        math.add_scaled(raw_net_mtm[exposure], -1.0, collateral[exposure]);
    partial.epe_sum[exposure] += std::max(collateralized.value, 0.0);
    partial.ene_sum[exposure] += std::max(-collateralized.value, 0.0);
    if (collateralized.value > 0.0) {
      objective = math.add_scaled(
          objective,
          counterparty_lgd * default_weights.cva_default_weights[exposure],
          collateralized);
    } else if (collateralized.value < 0.0) {
      objective = math.add_scaled(
          objective,
          own_lgd * default_weights.dva_default_weights[exposure],
          collateralized);
    }
    previous_collateral = collateral[exposure];
  }
}

void run_event_time_xva_worker_range(
    const MixedXvaBook& book,
    const MixedXvaSpec& spec,
    const rates::XvaConfig& xva_config,
    const rates::XvaDefaultWeights& default_weights,
    const XvaCompiledExposureSchedules& schedules,
    const XvaExposureWorkspacePlan& workspace_plan,
    std::size_t first_path,
    std::size_t path_count,
    XvaWorkerPartial& partial) {
  (void)workspace_plan;
  mc::KernelTimingContext timing_context(&partial.timing);
  XvaBenchmarkRng rng;
  const std::size_t sobol_dimension = book.sparse_path.grid.sobol_dimension();
  rng.reserve_dimension(sobol_dimension);
  rng.begin_path_range(spec.seed, first_path, path_count, sobol_dimension);

  XvaTradeWorkspace workspace(book.sparse_path.grid.times.size(),
                              spec.active_inputs);
  const std::size_t exposures = xva_config.exposure_times.size();
  const std::size_t netting_sets = schedule_netting_set_count(schedules);
  rates::validate_csa_terms_for_netting_sets(xva_config, netting_sets);
  std::vector<double> normals(sobol_dimension, 0.0);
  std::vector<double> net_values(netting_sets * exposures, 0.0);
  std::vector<double> exposure_coefficients(netting_sets * exposures, 0.0);
  std::vector<double> netting_set_raw_values(exposures, 0.0);
  std::vector<double> netting_set_coefficients(exposures, 0.0);
  rates::CsaExposurePathScratch csa_scratch;
  std::vector<double> swaption_intrinsics(book.swaptions.size(), 0.0);
  std::vector<std::vector<double>> bermudan_exercise_intrinsics;
  std::vector<std::vector<double>> bermudan_exercise_coefficients;
  bermudan_exercise_intrinsics.reserve(book.bermudans.size());
  bermudan_exercise_coefficients.reserve(book.bermudans.size());

  for (const XvaTradeExposureSchedule& schedule : schedules.bermudans) {
    bermudan_exercise_intrinsics.emplace_back(
        schedule.exercise_event_steps.size(), 0.0);
    bermudan_exercise_coefficients.emplace_back(
        schedule.exercise_event_steps.size(), 0.0);
  }

  const double lgd_c = 1.0 - xva_config.counterparty.recovery;
  const double lgd_o = 1.0 - xva_config.own.recovery;
  partial.timing.paths += path_count;

  for (std::size_t local = 0; local < path_count; ++local) {
    {
      mc::CurrentKernelTimingScope timing(mc::KernelTimingBucket::RngFill);
      rng.next_path_normals(normals.data());
    }
    {
      mc::CurrentKernelTimingScope timing(mc::KernelTimingBucket::DiscountFactor);
      std::fill(workspace.event_df_adjoints.begin(),
                workspace.event_df_adjoints.end(), 0.0);
      rates::sparse_path_forward_discount_factors(
          book.sparse_path, normals.data(), workspace.event_dfs);
    }

    double path_objective = 0.0;
    {
      mc::CurrentKernelTimingScope timing(mc::KernelTimingBucket::Exposure);
      std::fill(net_values.begin(), net_values.end(), 0.0);
      std::fill(exposure_coefficients.begin(), exposure_coefficients.end(), 0.0);

      for (std::size_t trade = 0; trade < schedules.swaps.size(); ++trade) {
        add_swap_profile_to_net(schedules.swaps[trade], workspace, net_values);
      }
      for (std::size_t trade = 0; trade < schedules.swaptions.size(); ++trade) {
        const double intrinsic =
            european_exercise_intrinsic(schedules.swaptions[trade], workspace);
        swaption_intrinsics[trade] = intrinsic;
        add_european_profile_to_net(schedules.swaptions[trade], intrinsic,
                                    net_values);
      }
      for (std::size_t trade = 0; trade < schedules.bermudans.size(); ++trade) {
        fill_bermudan_intrinsics(schedules.bermudans[trade], workspace,
                                 bermudan_exercise_intrinsics[trade]);
        add_bermudan_profile_to_net(
            book.bermudan_policies[trade], schedules.bermudans[trade],
            bermudan_exercise_intrinsics[trade], net_values);
      }

      for (std::size_t netting_set = 0; netting_set < netting_sets;
           ++netting_set) {
        const std::size_t offset = netting_set * exposures;
        for (std::size_t exposure = 0; exposure < exposures; ++exposure) {
          netting_set_raw_values[exposure] = net_values[offset + exposure];
        }
        const rates::CsaTerms& csa_terms =
            rates::csa_terms_for_netting_set(xva_config, netting_set,
                                             netting_sets);
        rates::apply_csa_exposure_path(
            csa_terms, xva_config.exposure_times, netting_set_raw_values,
            default_weights, lgd_c, lgd_o, partial.epe_sum, partial.ene_sum,
            path_objective, netting_set_coefficients, csa_scratch);
        for (std::size_t exposure = 0; exposure < exposures; ++exposure) {
          exposure_coefficients[offset + exposure] =
              netting_set_coefficients[exposure];
        }
      }

      for (std::size_t trade = 0; trade < schedules.swaps.size(); ++trade) {
        add_swap_profile_adjoints(schedules.swaps[trade],
                                  exposure_coefficients, workspace);
      }
      for (std::size_t trade = 0; trade < schedules.swaptions.size(); ++trade) {
        add_european_profile_adjoints(
            schedules.swaptions[trade], exposure_coefficients,
            swaption_intrinsics[trade], workspace);
      }
      for (std::size_t trade = 0; trade < schedules.bermudans.size(); ++trade) {
        add_bermudan_profile_adjoints(
            book.bermudan_policies[trade], schedules.bermudans[trade],
            exposure_coefficients, bermudan_exercise_intrinsics[trade],
            bermudan_exercise_coefficients[trade], workspace);
      }
    }

    {
      mc::CurrentKernelTimingScope timing(mc::KernelTimingBucket::Reverse);
      rates::sparse_path_reverse_zero_rate_adjoints(
        book.sparse_path, workspace.event_dfs, workspace.event_df_adjoints,
        workspace.log_df_adjoints, workspace.gradient);
    }
    {
      mc::CurrentKernelTimingScope timing(mc::KernelTimingBucket::Accumulate);
      partial.accumulator.add(path_objective, workspace.gradient);
    }
  }
}


void run_naive_event_time_xva_worker_range(
    const MixedXvaBook& book,
    const MixedXvaSpec& spec,
    const rates::XvaConfig& xva_config,
    const rates::XvaDefaultWeights& default_weights,
    std::size_t first_path,
    std::size_t path_count,
    XvaWorkerPartial& partial) {
  mc::KernelTimingContext timing_context(&partial.timing);
  XvaBenchmarkRng rng;
  const std::size_t sobol_dimension = book.sparse_path.grid.sobol_dimension();
  rng.reserve_dimension(sobol_dimension);
  rng.begin_path_range(spec.seed, first_path, path_count, sobol_dimension);

  aad::Context context(262144);
  std::vector<aad::FastActive> zero_rates(book.curve.zero_rates.size());
  std::vector<aad::FastActive> dfs(book.sparse_path.grid.times.size());
  std::vector<aad::FastActive> net_values(xva_config.exposure_times.size());
  std::vector<double> normals(sobol_dimension, 0.0);
  std::vector<double> gradient(spec.active_inputs, 0.0);
  std::vector<aad::FastActive> swaption_intrinsics(book.swaptions.size());
  std::vector<std::vector<aad::FastActive>> bermudan_exercise_intrinsics;

  const XvaCompiledExposureSchedules schedules =
      make_sparse_xva_exposure_schedules(book, xva_config.exposure_times);
  rates::validate_csa_terms_for_netting_sets(xva_config, 1);
  bermudan_exercise_intrinsics.reserve(book.bermudans.size());
  for (const XvaTradeExposureSchedule& schedule : schedules.bermudans) {
    bermudan_exercise_intrinsics.emplace_back(
        schedule.exercise_event_steps.size());
  }

  const double lgd_c = 1.0 - xva_config.counterparty.recovery;
  const double lgd_o = 1.0 - xva_config.own.recovery;
  partial.timing.paths += path_count;

  for (std::size_t local = 0; local < path_count; ++local) {
    {
      mc::CurrentKernelTimingScope timing(mc::KernelTimingBucket::RngFill);
      rng.next_path_normals(normals.data());
    }

    aad::FastActive objective;
    std::size_t tape_nodes = 0;
    {
      mc::CurrentKernelTimingScope timing(mc::KernelTimingBucket::Forward);
      context.reset();
      const aad::TapeMath math(context.tape());
      for (std::size_t i = 0; i < book.curve.zero_rates.size(); ++i) {
        zero_rates[i] =
            i < spec.active_inputs
                ? math.variable(book.curve.zero_rates[i])
                : math.constant(book.curve.zero_rates[i]);
      }

      {
        mc::CurrentKernelTimingScope discount_timing(
            mc::KernelTimingBucket::DiscountFactor);
        sparse_active_forward_discount_factors(
            book, zero_rates, normals.data(), dfs, math);
      }

      objective = math.constant(0.0);
      {
        mc::CurrentKernelTimingScope exposure_timing(
            mc::KernelTimingBucket::Exposure);
        for (aad::FastActive& net : net_values) {
          net = math.constant(0.0);
        }

        for (std::size_t trade = 0; trade < schedules.swaps.size(); ++trade) {
          active_add_swap_profile_to_net(schedules.swaps[trade], dfs,
                                         net_values, math);
        }
        for (std::size_t trade = 0; trade < schedules.swaptions.size();
             ++trade) {
          swaption_intrinsics[trade] = active_european_exercise_intrinsic(
              schedules.swaptions[trade], dfs, math);
          active_add_european_profile_to_net(
              schedules.swaptions[trade], swaption_intrinsics[trade],
              net_values, math);
        }
        for (std::size_t trade = 0; trade < schedules.bermudans.size();
             ++trade) {
          active_fill_bermudan_intrinsics(
              schedules.bermudans[trade], dfs,
              bermudan_exercise_intrinsics[trade], math);
          active_add_bermudan_profile_to_net(
              book.bermudan_policies[trade], schedules.bermudans[trade],
              bermudan_exercise_intrinsics[trade], net_values, math);
        }

        active_apply_csa_exposure_path(
            rates::csa_terms_for_netting_set(xva_config, 0, 1),
            xva_config.exposure_times, net_values, default_weights, lgd_c,
            lgd_o, partial, objective, math);
      }
      tape_nodes = context.tape().node_count();
    }

    {
      mc::CurrentKernelTimingScope timing(mc::KernelTimingBucket::Reverse);
      context.mark_output_and_reverse_fresh(objective);
      for (std::size_t i = 0; i < spec.active_inputs; ++i) {
        gradient[i] = context.tape().derivative(static_cast<int>(i + 1));
      }
    }
    {
      mc::CurrentKernelTimingScope timing(mc::KernelTimingBucket::Accumulate);
      partial.accumulator.add(objective.value, gradient, tape_nodes);
    }
  }
}


void run_xva_profile_worker_range(const MixedXvaBook& book,
                                  const MixedXvaSpec& spec,
                                  const rates::XvaConfig& xva_config,
                                  const rates::XvaDefaultWeights& default_weights,
                                  std::size_t first_path,
                                  std::size_t path_count,
                                  XvaWorkerPartial& partial) {
  mc::KernelTimingContext timing_context(&partial.timing);
  XvaBenchmarkRng rng;
  rng.reserve_dimension(book.max_steps);
  rng.begin_path_range(spec.seed, first_path, path_count, book.max_steps);
  XvaWorkerWorkspace workspace(book);
  partial.timing.paths += path_count;

  const XvaCompiledExposureSchedules schedules =
      make_xva_exposure_schedules(book, xva_config.exposure_times);
  rates::validate_csa_terms_for_netting_sets(xva_config, 1);
  std::vector<double> net_value_coefficients(xva_config.exposure_times.size(),
                                             0.0);
  rates::CsaExposurePathScratch csa_scratch;
  const double lgd_c = 1.0 - xva_config.counterparty.recovery;
  const double lgd_o = 1.0 - xva_config.own.recovery;

  for (std::size_t local = 0; local < path_count; ++local) {
    {
      mc::CurrentKernelTimingScope timing(mc::KernelTimingBucket::RngFill);
      rng.next_path_normals(workspace.normals.data());
    }
    {
      mc::CurrentKernelTimingScope timing(mc::KernelTimingBucket::DiscountFactor);
      for (std::size_t trade = 0; trade < book.swaps.size(); ++trade) {
        std::fill(workspace.swap_workspaces[trade].event_df_adjoints.begin(),
                  workspace.swap_workspaces[trade].event_df_adjoints.end(), 0.0);
        xva_forward_event_dfs(book.swaps[trade], workspace.normals.data(),
                              workspace.swap_workspaces[trade]);
      }
      for (std::size_t trade = 0; trade < book.swaptions.size(); ++trade) {
        std::fill(workspace.swaption_workspaces[trade].event_df_adjoints.begin(),
                  workspace.swaption_workspaces[trade].event_df_adjoints.end(), 0.0);
        xva_forward_event_dfs(book.swaptions[trade], workspace.normals.data(),
                              workspace.swaption_workspaces[trade]);
      }
      for (std::size_t trade = 0; trade < book.bermudans.size(); ++trade) {
        std::fill(workspace.bermudan_workspaces[trade].event_df_adjoints.begin(),
                  workspace.bermudan_workspaces[trade].event_df_adjoints.end(), 0.0);
        xva_forward_event_dfs(book.bermudans[trade], workspace.normals.data(),
                              workspace.bermudan_workspaces[trade]);
      }
    }

    double path_objective = 0.0;
    {
      mc::CurrentKernelTimingScope timing(mc::KernelTimingBucket::Exposure);
      std::fill(workspace.net_values.begin(), workspace.net_values.end(), 0.0);
      std::fill(workspace.exposure_coefficients.begin(),
                workspace.exposure_coefficients.end(), 0.0);

      for (std::size_t trade = 0; trade < book.swaps.size(); ++trade) {
        add_swap_profile_to_net(schedules.swaps[trade],
                                workspace.swap_workspaces[trade],
                                workspace.net_values);
      }
      for (std::size_t trade = 0; trade < book.swaptions.size(); ++trade) {
        const double intrinsic = european_exercise_intrinsic(
            schedules.swaptions[trade], workspace.swaption_workspaces[trade]);
        workspace.swaption_intrinsics[trade] = intrinsic;
        add_european_profile_to_net(
            schedules.swaptions[trade], intrinsic, workspace.net_values);
      }
      for (std::size_t trade = 0; trade < book.bermudans.size(); ++trade) {
        fill_bermudan_intrinsics(
            schedules.bermudans[trade], workspace.bermudan_workspaces[trade],
            workspace.bermudan_exercise_intrinsics[trade]);
        add_bermudan_profile_to_net(
            book.bermudan_policies[trade], schedules.bermudans[trade],
            workspace.bermudan_exercise_intrinsics[trade],
            workspace.net_values);
      }

      rates::apply_csa_exposure_path(
          rates::csa_terms_for_netting_set(xva_config, 0, 1),
          xva_config.exposure_times, workspace.net_values, default_weights,
          lgd_c, lgd_o, partial.epe_sum, partial.ene_sum, path_objective,
          net_value_coefficients, csa_scratch);
      workspace.exposure_coefficients = net_value_coefficients;

      for (std::size_t trade = 0; trade < book.swaps.size(); ++trade) {
        add_swap_profile_adjoints(
            schedules.swaps[trade], workspace.exposure_coefficients,
            workspace.swap_workspaces[trade]);
      }
      for (std::size_t trade = 0; trade < book.swaptions.size(); ++trade) {
        add_european_profile_adjoints(
            schedules.swaptions[trade], workspace.exposure_coefficients,
            workspace.swaption_intrinsics[trade],
            workspace.swaption_workspaces[trade]);
      }
      for (std::size_t trade = 0; trade < book.bermudans.size(); ++trade) {
        add_bermudan_profile_adjoints(
            book.bermudan_policies[trade], schedules.bermudans[trade],
            workspace.exposure_coefficients,
            workspace.bermudan_exercise_intrinsics[trade],
            workspace.bermudan_exercise_coefficients[trade],
            workspace.bermudan_workspaces[trade]);
      }
    }

    std::fill(workspace.net_gradient.begin(), workspace.net_gradient.end(), 0.0);
    {
      mc::CurrentKernelTimingScope timing(mc::KernelTimingBucket::Reverse);
      for (std::size_t trade = 0; trade < book.swaps.size(); ++trade) {
        xva_reverse_event_adjoints(book.swaps[trade],
                                   workspace.swap_workspaces[trade]);
        for (std::size_t i = 0; i < workspace.swap_workspaces[trade].gradient.size(); ++i) {
          workspace.net_gradient[i] += workspace.swap_workspaces[trade].gradient[i];
        }
      }
      for (std::size_t trade = 0; trade < book.swaptions.size(); ++trade) {
        xva_reverse_event_adjoints(book.swaptions[trade],
                                   workspace.swaption_workspaces[trade]);
        for (std::size_t i = 0; i < workspace.swaption_workspaces[trade].gradient.size(); ++i) {
          workspace.net_gradient[i] += workspace.swaption_workspaces[trade].gradient[i];
        }
      }
      for (std::size_t trade = 0; trade < book.bermudans.size(); ++trade) {
        xva_reverse_event_adjoints(book.bermudans[trade],
                                   workspace.bermudan_workspaces[trade]);
        for (std::size_t i = 0; i < workspace.bermudan_workspaces[trade].gradient.size(); ++i) {
          workspace.net_gradient[i] += workspace.bermudan_workspaces[trade].gradient[i];
        }
      }
    }
    {
      mc::CurrentKernelTimingScope timing(mc::KernelTimingBucket::Accumulate);
      partial.accumulator.add(path_objective, workspace.net_gradient);
    }
  }
}

void run_partitioned_xva_worker_range(const MixedXvaBook& book,
                                 const MixedXvaSpec& spec,
                                 const rates::XvaConfig& xva_config,
                                 const rates::XvaDefaultWeights& default_weights,
                                 std::size_t first_path,
                                 std::size_t path_count,
                                 XvaWorkerPartial& partial) {
  mc::KernelTimingContext timing_context(&partial.timing);
  XvaBenchmarkRng rng;
  rng.reserve_dimension(book.max_steps);
  rng.begin_path_range(spec.seed, first_path, path_count, book.max_steps);
  XvaWorkerWorkspace workspace(book);
  partial.timing.paths += path_count;

  std::vector<std::vector<std::uint32_t>> swap_exposure_events;
  std::vector<std::vector<std::uint32_t>> swaption_exposure_events;
  std::vector<std::vector<std::uint32_t>> bermudan_exposure_events;
  for (const rates::CompiledRatesWorkload& workload : book.swaps) {
    swap_exposure_events.push_back(
        xva_bench::exposure_event_indices(workload, xva_config.exposure_times));
  }
  for (const rates::CompiledRatesWorkload& workload : book.swaptions) {
    swaption_exposure_events.push_back(
        xva_bench::exposure_event_indices(workload, xva_config.exposure_times));
  }
  for (const rates::CompiledRatesWorkload& workload : book.bermudans) {
    bermudan_exposure_events.push_back(
        xva_bench::exposure_event_indices(workload, xva_config.exposure_times));
  }
  const double lgd_c = 1.0 - xva_config.counterparty.recovery;
  const double lgd_o = 1.0 - xva_config.own.recovery;

  for (std::size_t local = 0; local < path_count; ++local) {
    {
      mc::CurrentKernelTimingScope timing(mc::KernelTimingBucket::RngFill);
      rng.next_path_normals(workspace.normals.data());
    }
    {
      mc::CurrentKernelTimingScope timing(mc::KernelTimingBucket::DiscountFactor);
      for (std::size_t trade = 0; trade < book.swaps.size(); ++trade) {
        std::fill(workspace.swap_workspaces[trade].event_df_adjoints.begin(),
                  workspace.swap_workspaces[trade].event_df_adjoints.end(), 0.0);
        xva_forward_event_dfs(book.swaps[trade], workspace.normals.data(),
                              workspace.swap_workspaces[trade]);
      }
      for (std::size_t trade = 0; trade < book.swaptions.size(); ++trade) {
        std::fill(workspace.swaption_workspaces[trade].event_df_adjoints.begin(),
                  workspace.swaption_workspaces[trade].event_df_adjoints.end(), 0.0);
        xva_forward_event_dfs(book.swaptions[trade], workspace.normals.data(),
                              workspace.swaption_workspaces[trade]);
      }
      for (std::size_t trade = 0; trade < book.bermudans.size(); ++trade) {
        std::fill(workspace.bermudan_workspaces[trade].event_df_adjoints.begin(),
                  workspace.bermudan_workspaces[trade].event_df_adjoints.end(), 0.0);
        xva_forward_event_dfs(book.bermudans[trade], workspace.normals.data(),
                              workspace.bermudan_workspaces[trade]);
      }
    }

    double path_objective = 0.0;
    {
      mc::CurrentKernelTimingScope timing(mc::KernelTimingBucket::Exposure);
      for (std::size_t exposure = 0;
           exposure < xva_config.exposure_times.size(); ++exposure) {
        double net_value = 0.0;
        for (std::size_t trade = 0; trade < book.swaps.size(); ++trade) {
          net_value += swap_future_mtm(
              book.swaps[trade], swap_exposure_events[trade][exposure],
              workspace.swap_workspaces[trade]);
        }
        for (std::size_t trade = 0; trade < book.swaptions.size(); ++trade) {
          net_value += european_future_mtm(
              book.swaptions[trade], swaption_exposure_events[trade][exposure],
              workspace.swaption_workspaces[trade]);
        }
        for (std::size_t trade = 0; trade < book.bermudans.size(); ++trade) {
          net_value += bermudan_future_mtm(
              book.bermudans[trade], book.bermudan_policies[trade],
              bermudan_exposure_events[trade][exposure],
              workspace.bermudan_workspaces[trade]);
        }

        partial.epe_sum[exposure] += std::max(net_value, 0.0);
        partial.ene_sum[exposure] += std::max(-net_value, 0.0);
        double coeff = 0.0;
        if (net_value > 0.0) {
          coeff = lgd_c * default_weights.cva_default_weights[exposure];
          path_objective += coeff * net_value;
        } else if (net_value < 0.0) {
          coeff = lgd_o * default_weights.dva_default_weights[exposure];
          path_objective += coeff * net_value;
        }
        if (coeff != 0.0) {
          for (std::size_t trade = 0; trade < book.swaps.size(); ++trade) {
            add_swap_future_adjoints(
                book.swaps[trade], swap_exposure_events[trade][exposure],
                coeff, workspace.swap_workspaces[trade]);
          }
          for (std::size_t trade = 0; trade < book.swaptions.size(); ++trade) {
            add_european_future_adjoints(
                book.swaptions[trade],
                swaption_exposure_events[trade][exposure], coeff,
                workspace.swaption_workspaces[trade],
                workspace.swaption_workspaces[trade]);
          }
          for (std::size_t trade = 0; trade < book.bermudans.size(); ++trade) {
            add_bermudan_future_adjoints(
                book.bermudans[trade], book.bermudan_policies[trade],
                bermudan_exposure_events[trade][exposure], coeff,
                workspace.bermudan_workspaces[trade],
                workspace.bermudan_workspaces[trade]);
          }
        }
      }
    }

    std::fill(workspace.net_gradient.begin(), workspace.net_gradient.end(), 0.0);
    {
      mc::CurrentKernelTimingScope timing(mc::KernelTimingBucket::Reverse);
      for (std::size_t trade = 0; trade < book.swaps.size(); ++trade) {
        xva_reverse_event_adjoints(book.swaps[trade],
                                   workspace.swap_workspaces[trade]);
        for (std::size_t i = 0; i < workspace.swap_workspaces[trade].gradient.size(); ++i) {
          workspace.net_gradient[i] += workspace.swap_workspaces[trade].gradient[i];
        }
      }
      for (std::size_t trade = 0; trade < book.swaptions.size(); ++trade) {
        xva_reverse_event_adjoints(book.swaptions[trade],
                                   workspace.swaption_workspaces[trade]);
        for (std::size_t i = 0; i < workspace.swaption_workspaces[trade].gradient.size(); ++i) {
          workspace.net_gradient[i] += workspace.swaption_workspaces[trade].gradient[i];
        }
      }
      for (std::size_t trade = 0; trade < book.bermudans.size(); ++trade) {
        xva_reverse_event_adjoints(book.bermudans[trade],
                                   workspace.bermudan_workspaces[trade]);
        for (std::size_t i = 0; i < workspace.bermudan_workspaces[trade].gradient.size(); ++i) {
          workspace.net_gradient[i] += workspace.bermudan_workspaces[trade].gradient[i];
        }
      }
    }
    {
      mc::CurrentKernelTimingScope timing(mc::KernelTimingBucket::Accumulate);
      partial.accumulator.add(path_objective, workspace.net_gradient);
    }
  }
}

XvaRunResult run_event_time_xva_scalar_parallel(
    const MixedXvaBook& book,
    const MixedXvaSpec& spec,
    const rates::XvaConfig& xva_config,
    std::size_t requested_threads) {
  const XvaCompiledExposureSchedules schedules =
    make_sparse_xva_exposure_schedules(book, xva_config.exposure_times);
  const XvaExposureWorkspacePlan workspace_plan =
      make_xva_exposure_workspace_plan(
          schedules, xva_config.exposure_times.size(),
          rates::ExposureWorkspacePolicy::Dense,
          !xva_config.csa_by_netting_set.empty());
  const rates::XvaDefaultWeights default_weights =
      rates::make_xva_default_weights(xva_config);
  const std::size_t threads =
      mc::resolve_thread_count(requested_threads, spec.paths);
  std::vector<XvaWorkerPartial> partials;
  partials.reserve(threads);
  for (std::size_t i = 0; i < threads; ++i) {
    partials.emplace_back(spec.active_inputs, xva_config.exposure_times.size());
  }

  std::vector<std::thread> workers;
  workers.reserve(threads);
  for (std::size_t worker = 0; worker < threads; ++worker) {
    const mc::PathRange range = mc::range_for_worker(spec.paths, worker, threads);
    workers.emplace_back([&, worker, range] {
      run_event_time_xva_worker_range(book, spec, xva_config, default_weights,
                                      schedules, workspace_plan, range.begin,
                                      range.count, partials[worker]);
    });
  }
  for (std::thread& worker : workers) {
    worker.join();
  }
  return reduce_xva_partials(xva_config, spec, partials);
}

XvaRunResult run_naive_event_time_xva_parallel(
    const MixedXvaBook& book,
    const MixedXvaSpec& spec,
    const rates::XvaConfig& xva_config,
    std::size_t requested_threads) {
  const rates::XvaDefaultWeights default_weights =
      rates::make_xva_default_weights(xva_config);
  const std::size_t threads =
      mc::resolve_thread_count(requested_threads, spec.paths);
  std::vector<XvaWorkerPartial> partials;
  partials.reserve(threads);
  for (std::size_t i = 0; i < threads; ++i) {
    partials.emplace_back(spec.active_inputs, xva_config.exposure_times.size());
  }

  std::vector<std::thread> workers;
  workers.reserve(threads);
  for (std::size_t worker = 0; worker < threads; ++worker) {
    const mc::PathRange range = mc::range_for_worker(spec.paths, worker, threads);
    workers.emplace_back([&, worker, range] {
      run_naive_event_time_xva_worker_range(
          book, spec, xva_config, default_weights, range.begin, range.count,
          partials[worker]);
    });
  }
  for (std::thread& worker : workers) {
    worker.join();
  }
  return reduce_xva_partials(xva_config, spec, partials);
}

XvaRunResult run_partitioned_optimized_xva_parallel(
    const MixedXvaBook& book,
    const MixedXvaSpec& spec,
    const rates::XvaConfig& xva_config,
    std::size_t requested_threads) {
  const rates::XvaDefaultWeights default_weights =
      rates::make_xva_default_weights(xva_config);
  const std::size_t threads =
      mc::resolve_thread_count(requested_threads, spec.paths);
  std::vector<XvaWorkerPartial> partials;
  partials.reserve(threads);
  for (std::size_t i = 0; i < threads; ++i) {
    partials.emplace_back(spec.active_inputs, xva_config.exposure_times.size());
  }

  std::vector<std::thread> workers;
  workers.reserve(threads);
  for (std::size_t worker = 0; worker < threads; ++worker) {
    const mc::PathRange range = mc::range_for_worker(spec.paths, worker, threads);
    workers.emplace_back([&, worker, range] {
      run_partitioned_xva_worker_range(book, spec, xva_config, default_weights,
                                  range.begin, range.count, partials[worker]);
    });
  }
  for (std::thread& worker : workers) {
    worker.join();
  }
  return reduce_xva_partials(xva_config, spec, partials);
}

XvaRunResult run_scalar_optimized_xva_parallel(
    const MixedXvaBook& book,
    const MixedXvaSpec& spec,
    const rates::XvaConfig& xva_config,
    std::size_t requested_threads) {
  const rates::XvaDefaultWeights default_weights =
      rates::make_xva_default_weights(xva_config);
  const std::size_t threads =
      mc::resolve_thread_count(requested_threads, spec.paths);
  std::vector<XvaWorkerPartial> partials;
  partials.reserve(threads);
  for (std::size_t i = 0; i < threads; ++i) {
    partials.emplace_back(spec.active_inputs, xva_config.exposure_times.size());
  }

  std::vector<std::thread> workers;
  workers.reserve(threads);
  for (std::size_t worker = 0; worker < threads; ++worker) {
    const mc::PathRange range = mc::range_for_worker(spec.paths, worker, threads);
    workers.emplace_back([&, worker, range] {
      run_xva_profile_worker_range(book, spec, xva_config, default_weights,
                                   range.begin, range.count, partials[worker]);
    });
  }
  for (std::thread& worker : workers) {
    worker.join();
  }
  return reduce_xva_partials(xva_config, spec, partials);
}

aad::FastActive naive_swap_future_mtm_active(
    const rates::CompiledRatesWorkload& workload,
    std::uint32_t exposure_event,
    NaiveTradeWorkspace& workspace,
    const aad::TapeMath& math) {
  const std::uint32_t exposure_step = workload.grid.step_index[exposure_event];
  const rates::ProductDefinition& product = workload.products.front();
  if (exposure_step >= product.maturity_step) {
    return math.constant(0.0);
  }
  aad::FastActive mtm =
      math.mul(product.value_offset, workspace.event_dfs[exposure_event]);
  for (const rates::CashflowEvent& cashflow : workload.cashflows) {
    if (cashflow.event_step > exposure_step) {
      mtm = math.add_scaled(
          mtm, cashflow.amount, workspace.event_dfs[cashflow.event_index]);
    }
  }
  return mtm;
}

aad::FastActive naive_european_future_mtm_active(
    const rates::CompiledRatesWorkload& workload,
    std::uint32_t exposure_event,
    NaiveTradeWorkspace& workspace,
    const aad::TapeMath& math) {
  const rates::ExerciseEvent& exercise = workload.exercises.front();
  if (workload.grid.step_index[exposure_event] >= exercise.event_step) {
    return math.constant(0.0);
  }
  aad::FastActive intrinsic = math.constant(0.0);
  const std::size_t begin = exercise.first_underlying_cashflow;
  const std::size_t end = begin + exercise.underlying_cashflow_count;
  for (std::size_t cashflow = begin; cashflow < end; ++cashflow) {
    const rates::CashflowEvent& event = workload.cashflows[cashflow];
    intrinsic = math.add_scaled(
        intrinsic, event.amount, workspace.event_dfs[event.event_index]);
  }
  return intrinsic.value > 0.0 ? intrinsic : math.constant(0.0);
}

void run_naive_xva_worker_range(const MixedXvaBook& book,
                                const MixedXvaSpec& spec,
                                const rates::XvaConfig& xva_config,
                                const rates::XvaDefaultWeights& default_weights,
                                std::size_t first_path,
                                std::size_t path_count,
                                XvaWorkerPartial& partial) {
  mc::KernelTimingContext timing_context(&partial.timing);
  XvaBenchmarkRng rng;
  rng.reserve_dimension(book.max_steps);
  rng.begin_path_range(spec.seed, first_path, path_count, book.max_steps);
  NaiveWorkerWorkspace workspace(book);
  partial.timing.paths += path_count;

  std::vector<std::vector<std::uint32_t>> swap_exposure_events;
  std::vector<std::vector<std::uint32_t>> swaption_exposure_events;
  std::vector<std::vector<std::uint32_t>> bermudan_exposure_events;
  for (const rates::CompiledRatesWorkload& workload : book.swaps) {
    swap_exposure_events.push_back(
        xva_bench::exposure_event_indices(workload, xva_config.exposure_times));
  }
  for (const rates::CompiledRatesWorkload& workload : book.swaptions) {
    swaption_exposure_events.push_back(
        xva_bench::exposure_event_indices(workload, xva_config.exposure_times));
  }
  for (const rates::CompiledRatesWorkload& workload : book.bermudans) {
    bermudan_exposure_events.push_back(
        xva_bench::exposure_event_indices(workload, xva_config.exposure_times));
  }
  const double lgd_c = 1.0 - xva_config.counterparty.recovery;
  const double lgd_o = 1.0 - xva_config.own.recovery;

  for (std::size_t local = 0; local < path_count; ++local) {
    {
      mc::CurrentKernelTimingScope timing(mc::KernelTimingBucket::RngFill);
      rng.next_path_normals(workspace.normals.data());
    }

    aad::FastActive objective;
    std::size_t tape_nodes = 0;
    {
      mc::CurrentKernelTimingScope timing(mc::KernelTimingBucket::Forward);
      workspace.context.reset();
      const aad::TapeMath math(workspace.context.tape());
      for (std::size_t i = 0; i < book.curve.zero_rates.size(); ++i) {
        workspace.zero_rates[i] =
            i < spec.active_inputs
                ? math.variable(book.curve.zero_rates[i])
                : math.constant(book.curve.zero_rates[i]);
      }
      for (std::size_t trade = 0; trade < book.swaps.size(); ++trade) {
        naive_forward_event_dfs(book.swaps[trade], workspace.zero_rates,
                                workspace.normals.data(),
                                workspace.swap_workspaces[trade], math);
      }
      for (std::size_t trade = 0; trade < book.swaptions.size(); ++trade) {
        naive_forward_event_dfs(book.swaptions[trade], workspace.zero_rates,
                                workspace.normals.data(),
                                workspace.swaption_workspaces[trade], math);
      }
      for (std::size_t trade = 0; trade < book.bermudans.size(); ++trade) {
        naive_forward_event_dfs(book.bermudans[trade], workspace.zero_rates,
                                workspace.normals.data(),
                                workspace.bermudan_workspaces[trade], math);
      }

      objective = math.constant(0.0);
      for (std::size_t exposure = 0;
           exposure < xva_config.exposure_times.size(); ++exposure) {
        aad::FastActive net = math.constant(0.0);
        for (std::size_t trade = 0; trade < book.swaps.size(); ++trade) {
          net = math.add(net, naive_swap_future_mtm_active(
                                  book.swaps[trade],
                                  swap_exposure_events[trade][exposure],
                                  workspace.swap_workspaces[trade], math));
        }
        for (std::size_t trade = 0; trade < book.swaptions.size(); ++trade) {
          net = math.add(net, naive_european_future_mtm_active(
                                  book.swaptions[trade],
                                  swaption_exposure_events[trade][exposure],
                                  workspace.swaption_workspaces[trade], math));
        }
        for (std::size_t trade = 0; trade < book.bermudans.size(); ++trade) {
          net = math.add(net, naive_bermudan_future_mtm_active(
                                  book.bermudans[trade],
                                  book.bermudan_policies[trade],
                                  bermudan_exposure_events[trade][exposure],
                                  workspace.bermudan_workspaces[trade], math));
        }
        partial.epe_sum[exposure] += std::max(net.value, 0.0);
        partial.ene_sum[exposure] += std::max(-net.value, 0.0);
        if (net.value > 0.0) {
          objective = math.add_scaled(
              objective,
              lgd_c * default_weights.cva_default_weights[exposure], net);
        } else if (net.value < 0.0) {
          objective = math.add_scaled(
              objective,
              lgd_o * default_weights.dva_default_weights[exposure], net);
        }
      }
      tape_nodes = workspace.context.tape().node_count();
    }

    {
      mc::CurrentKernelTimingScope timing(mc::KernelTimingBucket::Reverse);
      workspace.context.mark_output_and_reverse_fresh(objective);
      for (std::size_t i = 0; i < spec.active_inputs; ++i) {
        workspace.gradient[i] =
            workspace.context.tape().derivative(static_cast<int>(i + 1));
      }
    }
    {
      mc::CurrentKernelTimingScope timing(mc::KernelTimingBucket::Accumulate);
      partial.accumulator.add(objective.value, workspace.gradient, tape_nodes);
    }
  }
}

XvaRunResult run_naive_xva_parallel(const MixedXvaBook& book,
                                    const MixedXvaSpec& spec,
                                    const rates::XvaConfig& xva_config,
                                    std::size_t requested_threads) {
  const rates::XvaDefaultWeights default_weights =
      rates::make_xva_default_weights(xva_config);
  const std::size_t threads =
      mc::resolve_thread_count(requested_threads, spec.paths);
  std::vector<XvaWorkerPartial> partials;
  partials.reserve(threads);
  for (std::size_t i = 0; i < threads; ++i) {
    partials.emplace_back(spec.active_inputs, xva_config.exposure_times.size());
  }
  std::vector<std::thread> workers;
  workers.reserve(threads);
  for (std::size_t worker = 0; worker < threads; ++worker) {
    const mc::PathRange range = mc::range_for_worker(spec.paths, worker, threads);
    workers.emplace_back([&, worker, range] {
      run_naive_xva_worker_range(book, spec, xva_config, default_weights,
                                 range.begin, range.count, partials[worker]);
    });
  }
  for (std::thread& worker : workers) {
    worker.join();
  }
  return reduce_xva_partials(xva_config, spec, partials);
}

}  // namespace xva_bench
