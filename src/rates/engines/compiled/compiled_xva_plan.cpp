#include "rates/engines/compiled/compiled_xva_plan.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <thread>
#include <utility>

#include "execution/execution.hpp"
#include "rates/engines/compiled/detail/compiled_xva_exposure_detail.hpp"
#include "rates/engines/kernels/compiled_portfolio_kernel_scalar.hpp"
#include "rates/xva/csa_exposure.hpp"
#include "rates/xva/default_weights.hpp"
#include "rates/xva/xva_valuation.hpp"
#include "rng/sobol_normal.hpp"

namespace rates {
namespace {

struct ScheduledExposure {
  std::size_t exposure_index = 0;
  std::uint32_t netting_set_id = 0;
  std::uint32_t event_step = 0;
  std::uint32_t event_index = 0;
};

struct RunPartial {
  RunPartial(std::size_t exposure_count, std::size_t gradient_count)
      : epe_sum(exposure_count, 0.0),
        ene_sum(exposure_count, 0.0),
        gradient_sum(gradient_count, 0.0) {}

  std::vector<double> epe_sum;
  std::vector<double> ene_sum;
  std::vector<double> gradient_sum;
  std::size_t paths = 0;
};

bool near(double lhs, double rhs, double tolerance = 1.0e-12) noexcept {
  return std::fabs(lhs - rhs) <= tolerance;
}

std::size_t compiled_exposure_workload_count(
    const CompiledXvaExposureBook& book) noexcept {
  return book.swaps.size() + book.swaptions.size() + book.bermudans.size();
}

template <class Func>
void for_each_compiled_exposure_workload(const CompiledXvaExposureBook& book,
                                         Func&& func) {
  for (const CompiledRatesWorkload& workload : book.swaps) {
    func(workload);
  }
  for (const CompiledRatesWorkload& workload : book.swaptions) {
    func(workload);
  }
  for (const CompiledRatesWorkload& workload : book.bermudans) {
    func(workload);
  }
}

std::size_t compiled_exposure_workspace_bytes(
    const CompiledXvaExposureBook& book,
    std::size_t active_inputs,
    std::size_t exposure_count) {
  std::size_t bytes = book.max_steps * sizeof(double);
  bytes += book.curve.zero_rates.size() * sizeof(double);
  bytes += exposure_count * 2 * sizeof(double);
  for_each_compiled_exposure_workload(
      book, [&](const CompiledRatesWorkload& workload) {
        const std::size_t event_count = workload.grid.times.size();
        bytes += event_count * 3 * sizeof(double);
        bytes += active_inputs * sizeof(double);
        bytes += workload.cashflows.size() *
                 (sizeof(CashflowEvent) + 2 * sizeof(double));
        bytes += workload.exercises.size() * 2 * sizeof(double);
      });
  return bytes;
}

std::size_t compiled_exposure_simd_width(bool use_simd) noexcept {
  if (!use_simd) {
    return 1;
  }
#if defined(RATES_AAD_ENABLE_AVX2)
  return 4;
#else
  return 1;
#endif
}

CompiledXvaExposureRunConfig make_exposure_run_config(
    const CompiledXvaOptions& plan_options,
    const CompiledXvaRunInputs& inputs,
    std::size_t default_active_inputs) {
  CompiledXvaExposureRunConfig run_config;
  run_config.paths = inputs.paths != 0 ? inputs.paths : plan_options.paths;
  run_config.active_inputs =
      plan_options.active_inputs != 0 ? plan_options.active_inputs
                                      : default_active_inputs;
  run_config.seed = inputs.seed != 0 ? inputs.seed : plan_options.seed;
  run_config.materialize_path_gradient =
      plan_options.materialize_path_gradient;
  run_config.exp_mode = plan_options.exp_mode;
  run_config.cashflow_compression_policy =
      plan_options.cashflow_compression_policy;
  run_config.scheduling_policy =
      inputs.scheduling_policy ==
              ThreadSchedulingPolicy::StaticEqualPathRanges
          ? plan_options.scheduling_policy
          : inputs.scheduling_policy;
  run_config.exposure_workspace_policy =
      inputs.exposure_workspace_policy == ExposureWorkspacePolicy::Dense
          ? plan_options.exposure_workspace_policy
          : inputs.exposure_workspace_policy;
  return run_config;
}

XvaTimingBreakdown make_timing_breakdown(
    const execution::KernelTimingStats& timing) noexcept {
  XvaTimingBreakdown output;
  output.kernel = timing;
  output.normal_generation_ms = timing.rng_fill_seconds * 1000.0;
  output.path_kernel_ms =
      (timing.forward_seconds + timing.discount_factor_seconds +
       timing.exposure_seconds) *
      1000.0;
  output.reverse_ms = timing.reverse_seconds * 1000.0;
  output.reduction_ms = timing.merge_seconds * 1000.0;
  output.chain_rule_ms = timing.accumulate_seconds * 1000.0;
  output.total_ms = output.compile_ms + output.normal_generation_ms +
                    output.path_kernel_ms + output.reverse_ms +
                    output.reduction_ms + output.chain_rule_ms;
  return output;
}

std::size_t exposure_index_for_time(const std::vector<double>& exposure_times,
                                    double event_time) {
  const auto it = std::lower_bound(exposure_times.begin(),
                                   exposure_times.end(), event_time - 1.0e-12);
  if (it == exposure_times.end() || !near(*it, event_time, 1.0e-10)) {
    throw std::invalid_argument(
        "compiled xVA workload has exposure event outside run config");
  }
  return static_cast<std::size_t>(it - exposure_times.begin());
}

std::uint32_t event_index_for_time(const EventGrid& grid, double time) {
  const auto it =
      std::lower_bound(grid.times.begin(), grid.times.end(), time - 1.0e-12);
  if (it == grid.times.end() || !near(*it, time, 1.0e-10)) {
    throw std::invalid_argument(
        "compiled xVA workload grid is missing an exposure date");
  }
  return static_cast<std::uint32_t>(it - grid.times.begin());
}

double exposure_net_value(const CompiledRatesWorkload& workload,
                          const ScheduledExposure& exposure,
                          const CompiledPortfolioPathWorkspace& workspace) {
  double net_value = 0.0;
  for (const ProductDefinition& product : workload.products) {
    if (product.netting_set_id == exposure.netting_set_id &&
        exposure.event_step < product.maturity_step) {
      net_value += product.value_offset * workspace.event_dfs[exposure.event_index];
    }
  }
  for (const CashflowEvent& cashflow : workload.cashflows) {
    if (cashflow.netting_set_id == exposure.netting_set_id &&
        cashflow.event_step > exposure.event_step) {
      net_value += cashflow.amount * workspace.event_dfs[cashflow.event_index];
    }
  }
  return net_value;
}

void add_exposure_adjoints(const CompiledRatesWorkload& workload,
                           const ScheduledExposure& exposure,
                           double weight,
                           CompiledPortfolioPathWorkspace& workspace) {
  for (const ProductDefinition& product : workload.products) {
    if (product.netting_set_id == exposure.netting_set_id &&
        exposure.event_step < product.maturity_step) {
      workspace.event_df_adjoints[exposure.event_index] +=
          weight * product.value_offset;
    }
  }
  for (const CashflowEvent& cashflow : workload.cashflows) {
    if (cashflow.netting_set_id == exposure.netting_set_id &&
        cashflow.event_step > exposure.event_step) {
      workspace.event_df_adjoints[cashflow.event_index] +=
          weight * cashflow.amount;
    }
  }
}

}  // namespace

struct CompiledXvaPlan::Impl {
  enum class Kind { Empty, SwapPortfolio, ExposureBook };

  void validate_workloads() const {
    const CompiledRatesWorkload& first = workloads.front();
    if (first.curve.zero_rates.empty()) {
      throw std::invalid_argument("CompiledXvaPlan requires curve nodes");
    }
    for (const CompiledRatesWorkload& workload : workloads) {
      if (options.require_swap_portfolio_workloads &&
          !supports_compiled_swap_portfolio_scalar(workload)) {
        throw std::invalid_argument(
            "CompiledXvaPlan currently supports compiled swap portfolio workloads");
      }
      if (workload.active_inputs != first.active_inputs ||
          workload.curve.zero_rates.size() != first.curve.zero_rates.size()) {
        throw std::invalid_argument("CompiledXvaPlan workload curve shape mismatch");
      }
      if (options.require_shared_path_dynamics) {
        if (!near(workload.model.mean_reversion, first.model.mean_reversion) ||
            !near(workload.model.sigma, first.model.sigma) ||
            workload.model.steps_per_year != first.model.steps_per_year) {
          throw std::invalid_argument(
              "CompiledXvaPlan workload model dynamics mismatch");
        }
        for (std::size_t i = 0; i < first.curve.zero_rates.size(); ++i) {
          if (!near(workload.curve.zero_rates[i], first.curve.zero_rates[i])) {
            throw std::invalid_argument(
                "CompiledXvaPlan workload curve values mismatch");
          }
        }
      }
    }
  }

  void rebuild_stats() {
    stats = XvaPlanStats{};
    stats.workloads = workloads.size();
    stats.active_inputs = workloads.front().active_inputs;
    stats.curve_nodes = workloads.front().curve.zero_rates.size();
    for (const CompiledRatesWorkload& workload : workloads) {
      stats.products += workload.products.size();
      stats.netting_sets += workload.netting_sets.size();
      stats.max_steps = std::max(stats.max_steps, workload.grid.steps);
      for (const ExposureEvent& exposure : workload.exposure_events) {
        (void)exposure;
        stats.exposure_dates =
            std::max(stats.exposure_dates, workload.exposure_events.size());
      }
      stats.event_count += workload.grid.times.size();
      stats.cashflow_count += workload.cashflows.size();
    }
    stats.exposure_count = stats.exposure_dates;
    stats.netting_set_count = stats.netting_sets;
    stats.product_count = stats.products;
    stats.active_input_count = stats.active_inputs;
    stats.simd_width = 1;
  }

  void validate_exposure_book() const {
    if (compiled_exposure_workload_count(exposure_book) == 0) {
      throw std::invalid_argument(
          "CompiledXvaPlan requires at least one compiled xVA workload");
    }
    if (exposure_book.curve.zero_rates.empty()) {
      throw std::invalid_argument("CompiledXvaPlan requires curve nodes");
    }
    if (exposure_book.exposure_times.empty()) {
      throw std::invalid_argument("CompiledXvaPlan requires exposure dates");
    }
    if (exposure_book.max_steps == 0) {
      throw std::invalid_argument("CompiledXvaPlan requires path steps");
    }
  }

  void rebuild_exposure_stats() {
    stats = XvaPlanStats{};
    stats.workloads = compiled_exposure_workload_count(exposure_book);
    stats.exposure_dates = exposure_book.exposure_times.size();
    stats.exposure_count = exposure_book.exposure_times.size();
    stats.max_steps = exposure_book.max_steps;
    stats.curve_nodes = exposure_book.curve.zero_rates.size();
    stats.active_inputs =
        exposure_options.active_inputs != 0 ? exposure_options.active_inputs
                                            : exposure_book.curve.zero_rates.size();
    stats.active_input_count = stats.active_inputs;
    for_each_compiled_exposure_workload(
        exposure_book, [&](const CompiledRatesWorkload& workload) {
          stats.products += workload.products.size();
          stats.product_count += workload.products.size();
          stats.netting_sets += workload.netting_sets.size();
          stats.netting_set_count += workload.netting_sets.size();
          stats.cashflow_count += workload.cashflows.size();
          stats.event_count += workload.grid.times.size();
          stats.max_steps = std::max(stats.max_steps, workload.grid.steps);
        });
    stats.workspace_bytes = compiled_exposure_workspace_bytes(
        exposure_book, stats.active_inputs, stats.exposure_count);
    stats.simd_width = compiled_exposure_simd_width(exposure_options.use_simd);
  }

  std::size_t netting_value_size() const {
    std::uint32_t max_id = 0;
    for (const CompiledRatesWorkload& workload : workloads) {
      for (const NettingSetDefinition& netting_set : workload.netting_sets) {
        max_id = std::max(max_id, netting_set.netting_set_id);
      }
    }
    return static_cast<std::size_t>(max_id) + 1;
  }

  std::vector<std::vector<ScheduledExposure>> make_schedules(
      const std::vector<double>& exposure_times) const {
    std::vector<std::vector<ScheduledExposure>> schedules(workloads.size());
    std::vector<bool> has_exposure(exposure_times.size(), false);
    for (std::size_t workload_index = 0; workload_index < workloads.size();
         ++workload_index) {
      const CompiledRatesWorkload& workload = workloads[workload_index];
      if (!workload.exposure_events.empty()) {
        schedules[workload_index].reserve(workload.exposure_events.size());
        for (const ExposureEvent& exposure : workload.exposure_events) {
          if (exposure.event_index >= workload.grid.times.size()) {
            throw std::invalid_argument("compiled xVA exposure event index invalid");
          }
          const std::size_t exposure_index = exposure_index_for_time(
              exposure_times, workload.grid.times[exposure.event_index]);
          has_exposure[exposure_index] = true;
          schedules[workload_index].push_back(ScheduledExposure{
              exposure_index, exposure.netting_set_id, exposure.event_step,
              exposure.event_index});
        }
        continue;
      }

      schedules[workload_index].reserve(exposure_times.size() *
                                        workload.netting_sets.size());
      for (std::size_t exposure_index = 0;
           exposure_index < exposure_times.size(); ++exposure_index) {
        const std::uint32_t event_index =
            event_index_for_time(workload.grid, exposure_times[exposure_index]);
        has_exposure[exposure_index] = true;
        for (const NettingSetDefinition& netting_set : workload.netting_sets) {
          schedules[workload_index].push_back(ScheduledExposure{
              exposure_index, netting_set.netting_set_id,
              workload.grid.step_index[event_index], event_index});
        }
      }
    }
    for (bool found : has_exposure) {
      if (!found) {
        throw std::invalid_argument(
            "compiled xVA plan is missing an exposure date");
      }
    }
    return schedules;
  }

  void run_range(const XvaRunOptions& run_options,
                 const XvaDefaultWeights& default_weights,
                 const std::vector<std::vector<ScheduledExposure>>& schedules,
                 std::size_t first_path,
                 std::size_t path_count,
                 RunPartial& partial) const {
    rng::SobolNormalGenerator rng;
    rng.reserve_dimension(stats.max_steps);
    rng.begin_path_range(run_options.seed, first_path, path_count, stats.max_steps);

    std::vector<double> normals(stats.max_steps, 0.0);
    std::vector<CompiledPortfolioPathWorkspace> path_workspaces;
    path_workspaces.reserve(workloads.size());
    for (const CompiledRatesWorkload& workload : workloads) {
      path_workspaces.emplace_back(workload);
    }
    std::vector<double> net_values(run_options.config.exposure_times.size() *
                                       netting_value_count,
                                   0.0);
    std::vector<double> net_value_weights(net_values.size(), 0.0);
    std::vector<double> netting_raw_values(
        run_options.config.exposure_times.size(), 0.0);
    std::vector<double> netting_coefficients(
        run_options.config.exposure_times.size(), 0.0);
    CsaExposurePathScratch csa_scratch;

    const double lgd_c = 1.0 - run_options.config.counterparty.recovery;
    const double lgd_o = 1.0 - run_options.config.own.recovery;
    for (std::size_t local = 0; local < path_count; ++local) {
      rng.next_path_normals(normals.data());

      for (std::size_t workload_index = 0; workload_index < workloads.size();
           ++workload_index) {
        compiled_portfolio_forward_dfs(workloads[workload_index], normals.data(),
                                       path_workspaces[workload_index]);
        if (run_options.calculate_gradients) {
          std::fill(path_workspaces[workload_index].event_df_adjoints.begin(),
                    path_workspaces[workload_index].event_df_adjoints.end(), 0.0);
        }
      }
      std::fill(net_values.begin(), net_values.end(), 0.0);
      if (run_options.calculate_gradients) {
        std::fill(net_value_weights.begin(), net_value_weights.end(), 0.0);
      }

      for (std::size_t workload_index = 0; workload_index < workloads.size();
           ++workload_index) {
        const CompiledRatesWorkload& workload = workloads[workload_index];
        CompiledPortfolioPathWorkspace& workspace = path_workspaces[workload_index];
        for (const ScheduledExposure& exposure : schedules[workload_index]) {
          const double net_value =
              exposure_net_value(workload, exposure, workspace);
          net_values[exposure.exposure_index * netting_value_count +
                     exposure.netting_set_id] += net_value;
        }
      }

      double path_objective = 0.0;
      for (std::size_t netting = 0; netting < netting_value_count; ++netting) {
        for (std::size_t exposure_index = 0;
             exposure_index < run_options.config.exposure_times.size();
             ++exposure_index) {
          const std::size_t index =
              exposure_index * netting_value_count + netting;
          netting_raw_values[exposure_index] = net_values[index];
        }
        apply_csa_exposure_path(
            csa_terms_for_netting_set(run_options.config, netting,
                                      netting_value_count),
            run_options.config.exposure_times, netting_raw_values,
            default_weights, lgd_c, lgd_o, partial.epe_sum, partial.ene_sum,
            path_objective, netting_coefficients, csa_scratch);
        for (std::size_t exposure_index = 0;
             exposure_index < run_options.config.exposure_times.size();
             ++exposure_index) {
          const std::size_t index =
              exposure_index * netting_value_count + netting;
          net_value_weights[index] =
              run_options.calculate_gradients
                  ? netting_coefficients[exposure_index]
                  : 0.0;
        }
      }
      (void)path_objective;

      if (run_options.calculate_gradients) {
        for (std::size_t workload_index = 0; workload_index < workloads.size();
             ++workload_index) {
          const CompiledRatesWorkload& workload = workloads[workload_index];
          CompiledPortfolioPathWorkspace& workspace =
              path_workspaces[workload_index];
          for (const ScheduledExposure& exposure : schedules[workload_index]) {
            const double weight =
                net_value_weights[exposure.exposure_index * netting_value_count +
                                  exposure.netting_set_id];
            if (weight != 0.0) {
              add_exposure_adjoints(workload, exposure, weight, workspace);
            }
          }
        }
      }

      if (run_options.calculate_gradients) {
        for (std::size_t workload_index = 0; workload_index < workloads.size();
             ++workload_index) {
          CompiledPortfolioPathWorkspace& workspace =
              path_workspaces[workload_index];
          compiled_portfolio_reverse_from_event_adjoints(workloads[workload_index],
                                                         workspace);
          for (std::size_t i = 0; i < partial.gradient_sum.size(); ++i) {
            partial.gradient_sum[i] += workspace.gradient[i];
          }
        }
      }
      ++partial.paths;
    }
  }

  Kind kind = Kind::Empty;
  XvaCompileOptions options;
  CompiledXvaOptions exposure_options;
  std::vector<CompiledRatesWorkload> workloads;
  CompiledXvaExposureBook exposure_book;
  XvaPlanStats stats;
  std::size_t netting_value_count = 0;
};

XvaBookDefinition XvaBookDefinition::from_workload(
    CompiledRatesWorkload workload) {
  XvaBookDefinition book;
  book.workloads.push_back(std::move(workload));
  return book;
}

CompiledXvaPlan::CompiledXvaPlan() : impl_(std::make_shared<Impl>()) {}

CompiledXvaPlan::CompiledXvaPlan(std::shared_ptr<const Impl> impl) noexcept
    : impl_(std::move(impl)) {}

CompiledXvaPlan::~CompiledXvaPlan() = default;

CompiledXvaPlan CompiledXvaPlan::compile(XvaBookDefinition book,
                                         XvaCompileOptions options) {
  if (book.workloads.empty()) {
    throw std::invalid_argument("CompiledXvaPlan requires at least one workload");
  }

  auto impl = std::make_shared<Impl>();
  impl->kind = Impl::Kind::SwapPortfolio;
  impl->options = options;
  impl->workloads = std::move(book.workloads);
  impl->validate_workloads();
  impl->rebuild_stats();
  impl->netting_value_count = impl->netting_value_size();
  return CompiledXvaPlan(std::move(impl));
}

CompiledXvaPlan CompiledXvaPlan::compile(CompiledXvaExposureBook book,
                                         CompiledXvaOptions options) {
  auto impl = std::make_shared<Impl>();
  impl->kind = Impl::Kind::ExposureBook;
  impl->exposure_book = std::move(book);
  impl->exposure_options = options;
  if (impl->exposure_options.active_inputs == 0) {
    impl->exposure_options.active_inputs =
        impl->exposure_book.curve.zero_rates.size();
  }
  impl->validate_exposure_book();
  impl->rebuild_exposure_stats();
  return CompiledXvaPlan(std::move(impl));
}

XvaResult CompiledXvaPlan::run(const XvaRunOptions& options) const {
  if (impl_->kind != Impl::Kind::SwapPortfolio) {
    throw std::invalid_argument(
        "CompiledXvaPlan::run(XvaRunOptions) requires a swap portfolio plan");
  }
  if (options.paths == 0) {
    throw std::invalid_argument("CompiledXvaPlan run requires at least one path");
  }
  if (options.config.exposure_times.empty()) {
    throw std::invalid_argument("CompiledXvaPlan run requires exposure dates");
  }
  validate_csa_terms_for_netting_sets(options.config,
                                      impl_->stats.netting_set_count);

  const std::vector<std::vector<ScheduledExposure>> schedules =
      impl_->make_schedules(options.config.exposure_times);
  const XvaDefaultWeights default_weights = make_xva_default_weights(options.config);

  const std::size_t threads =
      execution::resolve_thread_count(options.threads, options.paths);
  std::vector<RunPartial> partials;
  partials.reserve(threads);
  for (std::size_t i = 0; i < threads; ++i) {
    partials.emplace_back(
        options.config.exposure_times.size(),
        options.calculate_gradients ? impl_->stats.active_inputs : 0);
  }

  std::vector<std::thread> workers;
  workers.reserve(threads);
  for (std::size_t worker = 0; worker < threads; ++worker) {
    const execution::PathRange range =
        execution::range_for_worker(options.paths, worker, threads);
    workers.emplace_back([&, worker, range] {
      impl_->run_range(options, default_weights, schedules, range.begin,
                       range.count, partials[worker]);
    });
  }
  for (std::thread& worker : workers) {
    worker.join();
  }

  std::vector<double> epe(options.config.exposure_times.size(), 0.0);
  std::vector<double> ene(options.config.exposure_times.size(), 0.0);
  std::vector<double> gradients(
      options.calculate_gradients ? impl_->stats.active_inputs : 0, 0.0);
  std::size_t paths = 0;
  for (const RunPartial& partial : partials) {
    paths += partial.paths;
    for (std::size_t i = 0; i < epe.size(); ++i) {
      epe[i] += partial.epe_sum[i];
      ene[i] += partial.ene_sum[i];
    }
    for (std::size_t i = 0; i < gradients.size(); ++i) {
      gradients[i] += partial.gradient_sum[i];
    }
  }

  const double inv_paths = 1.0 / static_cast<double>(paths);
  for (std::size_t i = 0; i < epe.size(); ++i) {
    epe[i] *= inv_paths;
    ene[i] *= inv_paths;
  }
  for (double& gradient : gradients) {
    gradient *= inv_paths;
  }
  return value_xva_profile(options.config, epe, ene, gradients);
}

CompiledXvaRunResult CompiledXvaPlan::run(
    const CompiledXvaRunInputs& inputs) const {
  if (impl_->kind != Impl::Kind::ExposureBook) {
    throw std::invalid_argument(
        "CompiledXvaPlan::run(CompiledXvaRunInputs) requires a compiled xVA plan");
  }
  if (inputs.config.exposure_times.empty()) {
    throw std::invalid_argument("CompiledXvaPlan run requires exposure dates");
  }
  validate_csa_terms_for_netting_sets(inputs.config,
                                      impl_->stats.netting_set_count);

  const CompiledXvaExposureRunConfig run_config = make_exposure_run_config(
      impl_->exposure_options, inputs, impl_->stats.active_inputs);
  if (run_config.paths == 0) {
    throw std::invalid_argument("CompiledXvaPlan run requires at least one path");
  }
  const std::size_t requested_threads =
      inputs.thread_count != 0 ? inputs.thread_count : impl_->exposure_options.thread_count;
  const bool use_simd = impl_->exposure_options.use_simd && inputs.use_simd;
  const CompiledXvaExposureRunResult exposure_result =
      use_simd ? run_compiled_xva_exposure_parallel(
                     impl_->exposure_book, run_config, inputs.config,
                     requested_threads)
               : run_compiled_xva_exposure_scalar_parallel(
                     impl_->exposure_book, run_config, inputs.config,
                     requested_threads);

  CompiledXvaRunResult output;
  output.xva = exposure_result.xva;
  output.calibrated_input_gradient = exposure_result.xva.gradients;
  output.timings = make_timing_breakdown(exposure_result.timing);
  output.standard_error = exposure_result.standard_error;
  output.average_tape_nodes = exposure_result.average_tape_nodes;
  return output;
}

const XvaPlanStats& CompiledXvaPlan::stats() const noexcept {
  return impl_->stats;
}

const std::vector<CompiledRatesWorkload>& CompiledXvaPlan::workloads()
    const noexcept {
  return impl_->workloads;
}

}  // namespace rates
