#include "benchmarks/support/xva_mixed_mc_methods.hpp"

#include "rates/engines/kernels/compiled_kernel_scalar.hpp"

namespace xva_bench {

struct WorkerWorkspace {
  explicit WorkerWorkspace(const MixedXvaBook& book)
      : normals(book.max_steps, 0.0),
        net_gradient(book.curve.zero_rates.size(), 0.0),
        zero_gradient(book.curve.zero_rates.size(), 0.0) {
    swap_workspaces.reserve(book.swaps.size());
    for (const rates::CompiledRatesWorkload& workload : book.swaps) {
      swap_workspaces.emplace_back(workload);
    }
    swaption_workspaces.reserve(book.swaptions.size());
    for (const rates::CompiledRatesWorkload& workload : book.swaptions) {
      swaption_workspaces.emplace_back(workload);
    }
    bermudan_workspaces.reserve(book.bermudans.size());
    for (const rates::CompiledRatesWorkload& workload : book.bermudans) {
      bermudan_workspaces.emplace_back(workload);
    }
  }

  std::vector<double> normals;
  std::vector<double> net_gradient;
  std::vector<double> zero_gradient;
  std::vector<rates::CompiledPathWorkspace> swap_workspaces;
  std::vector<rates::CompiledPathWorkspace> swaption_workspaces;
  std::vector<rates::BermudanPathWorkspace> bermudan_workspaces;
};

struct alignas(64) WorkerPartial {
  explicit WorkerPartial(std::size_t gradients) : accumulator(gradients) {}
  mc::McAccumulator accumulator;
  double net_value_sum = 0.0;
  double abs_net_value_sum = 0.0;
  std::size_t positive_paths = 0;
  std::size_t bermudan_paths = 0;
  std::size_t bermudan_exercises = 0;
  std::size_t bermudan_near_boundary = 0;
  mc::KernelTimingStats timing;
};

aad::FastActive active_step_zero_rate(
    const rates::CompiledRatesWorkload& workload,
    const std::vector<aad::FastActive>& zero_rates,
    std::size_t step,
    const aad::TapeMath& math) {
  const std::size_t left = workload.curve_steps.left[step];
  const std::size_t right = workload.curve_steps.right[step];
  const auto node_value = [&](std::size_t index) {
    return index < workload.active_inputs
               ? zero_rates[index]
               : math.constant(workload.curve.zero_rates[index]);
  };

  aad::FastActive zero_rate = node_value(left);
  if (left != right) {
    zero_rate = math.linear_combination_2(
        workload.curve_steps.w_left[step], node_value(left),
        workload.curve_steps.w_right[step], node_value(right));
  }
  return zero_rate;
}

void naive_forward_cashflow_dfs(const rates::CompiledRatesWorkload& workload,
                                const std::vector<aad::FastActive>& zero_rates,
                                const double* normals,
                                NaiveTradeWorkspace& workspace,
                                const aad::TapeMath& math) {
  const double dt = workload.grid.dt;
  const double phi = std::exp(-workload.model.mean_reversion * dt);
  const double shock_scale = workload.model.sigma * std::sqrt(dt);
  double factor = 0.0;
  aad::FastActive log_df = math.constant(0.0);

  for (std::size_t step = 0; step < workload.grid.steps; ++step) {
    factor = phi * factor + shock_scale * normals[step];
    const aad::FastActive zero_rate =
        active_step_zero_rate(workload, zero_rates, step, math);
    log_df = math.linear_combination_2(
        1.0, log_df, -dt, zero_rate, -dt * factor);
    const std::size_t begin = workload.grid.first_event_at_step[step];
    const std::size_t end = begin + workload.grid.event_count_at_step[step];
    for (std::size_t cashflow = begin; cashflow < end; ++cashflow) {
      workspace.cashflow_dfs[cashflow] = math.exp(log_df);
    }
  }
}

void naive_forward_event_dfs(const rates::CompiledRatesWorkload& workload,
                             const std::vector<aad::FastActive>& zero_rates,
                             const double* normals,
                             NaiveTradeWorkspace& workspace,
                             const aad::TapeMath& math) {
  const double dt = workload.grid.dt;
  const double phi = std::exp(-workload.model.mean_reversion * dt);
  const double shock_scale = workload.model.sigma * std::sqrt(dt);
  double factor = 0.0;
  aad::FastActive log_df = math.constant(0.0);

  for (std::size_t step = 0; step < workload.grid.steps; ++step) {
    factor = phi * factor + shock_scale * normals[step];
    const aad::FastActive zero_rate =
        active_step_zero_rate(workload, zero_rates, step, math);
    log_df = math.linear_combination_2(
        1.0, log_df, -dt, zero_rate, -dt * factor);
    const std::size_t begin = workload.grid.first_event_at_step[step];
    const std::size_t end = begin + workload.grid.event_count_at_step[step];
    for (std::size_t event = begin; event < end; ++event) {
      workspace.event_dfs[event] = math.exp(log_df);
    }
  }
}

aad::FastActive naive_swap_path_value(
    const rates::CompiledRatesWorkload& workload,
    const std::vector<aad::FastActive>& zero_rates,
    const double* normals,
    NaiveTradeWorkspace& workspace,
    const aad::TapeMath& math) {
  naive_forward_cashflow_dfs(workload, zero_rates, normals, workspace, math);
  aad::FastActive pv = math.constant(0.0);
  for (double offset : workload.product_value_offsets) {
    pv = math.add(pv, offset);
  }
  for (std::size_t cashflow = 0; cashflow < workload.cashflows.size();
       ++cashflow) {
    pv = math.add_scaled(
        pv, workload.cashflows[cashflow].amount,
        workspace.cashflow_dfs[cashflow]);
  }
  return pv;
}

aad::FastActive naive_european_swaption_path_value(
    const rates::CompiledRatesWorkload& workload,
    const std::vector<aad::FastActive>& zero_rates,
    const double* normals,
    NaiveTradeWorkspace& workspace,
    const aad::TapeMath& math) {
  naive_forward_cashflow_dfs(workload, zero_rates, normals, workspace, math);
  const rates::ExerciseEvent& exercise = workload.exercises.front();
  const std::size_t begin = exercise.first_underlying_cashflow;
  const std::size_t end = begin + exercise.underlying_cashflow_count;
  aad::FastActive intrinsic = math.constant(0.0);
  for (std::size_t cashflow = begin; cashflow < end; ++cashflow) {
    intrinsic = math.add_scaled(
        intrinsic, workload.cashflows[cashflow].amount,
        workspace.cashflow_dfs[cashflow]);
  }
  return intrinsic.value > 0.0 ? intrinsic : math.constant(0.0);
}

aad::FastActive naive_bermudan_path_value(
    const rates::CompiledRatesWorkload& workload,
    const rates::FrozenExercisePolicy& policy,
    const std::vector<aad::FastActive>& zero_rates,
    const double* normals,
    NaiveTradeWorkspace& workspace,
    const aad::TapeMath& math,
    bool& exercised,
    bool& near_boundary) {
  naive_forward_event_dfs(workload, zero_rates, normals, workspace, math);
  exercised = false;
  near_boundary = false;
  for (std::size_t exercise_index = 0;
       exercise_index < workload.exercises.size(); ++exercise_index) {
    const rates::ExerciseEvent& exercise = workload.exercises[exercise_index];
    const std::size_t begin = exercise.first_underlying_cashflow;
    const std::size_t end = begin + exercise.underlying_cashflow_count;
    aad::FastActive intrinsic = math.constant(0.0);
    for (std::size_t cashflow = begin; cashflow < end; ++cashflow) {
      const rates::CashflowEvent& event = workload.cashflows[cashflow];
      intrinsic = math.add_scaled(
          intrinsic, event.amount, workspace.event_dfs[event.event_index]);
    }
    const double continuation =
        rates::continuation_value(policy, exercise_index, intrinsic.value);
    const double boundary = intrinsic.value - continuation;
    near_boundary = near_boundary ||
                    std::fabs(boundary) <= policy.boundary_tolerance;
    if (intrinsic.value > 0.0 && boundary > 0.0) {
      exercised = true;
      return intrinsic;
    }
  }
  return math.constant(0.0);
}

void run_worker_range(const MixedXvaBook& book,
                      const MixedXvaSpec& spec,
                      std::size_t first_path,
                      std::size_t path_count,
                      WorkerPartial& partial) {
  mc::KernelTimingContext timing_context(&partial.timing);
  XvaBenchmarkRng rng;
  rng.reserve_dimension(book.max_steps);
  rng.begin_path_range(spec.seed, first_path, path_count, book.max_steps);
  WorkerWorkspace workspace(book);
  partial.timing.paths += path_count;

  for (std::size_t local = 0; local < path_count; ++local) {
    {
      mc::CurrentKernelTimingScope timing(mc::KernelTimingBucket::RngFill);
      rng.next_path_normals(workspace.normals.data());
    }

    double net_value = 0.0;
    std::fill(workspace.net_gradient.begin(), workspace.net_gradient.end(), 0.0);

    for (std::size_t trade = 0; trade < book.swaps.size(); ++trade) {
      const double pv = rates::compiled_swap_path_value_and_gradient(
          book.swaps[trade], workspace.normals.data(),
          workspace.swap_workspaces[trade]);
      net_value += pv;
      const std::vector<double>& gradient =
          workspace.swap_workspaces[trade].gradient;
      for (std::size_t i = 0; i < gradient.size(); ++i) {
        workspace.net_gradient[i] += gradient[i];
      }
    }

    for (std::size_t trade = 0; trade < book.swaptions.size(); ++trade) {
      const double pv = rates::compiled_european_swaption_path_value_and_gradient(
          book.swaptions[trade], workspace.normals.data(),
          workspace.swaption_workspaces[trade]);
      net_value += pv;
      const std::vector<double>& gradient =
          workspace.swaption_workspaces[trade].gradient;
      for (std::size_t i = 0; i < gradient.size(); ++i) {
        workspace.net_gradient[i] += gradient[i];
      }
    }

    for (std::size_t trade = 0; trade < book.bermudans.size(); ++trade) {
      const double pv = rates::compiled_bermudan_swaption_path_value_and_gradient(
          book.bermudans[trade], book.bermudan_policies[trade],
          workspace.normals.data(), workspace.bermudan_workspaces[trade]);
      net_value += pv;
      const std::vector<double>& gradient =
          workspace.bermudan_workspaces[trade].gradient;
      for (std::size_t i = 0; i < gradient.size(); ++i) {
        workspace.net_gradient[i] += gradient[i];
      }
      ++partial.bermudan_paths;
      partial.bermudan_exercises +=
          workspace.bermudan_workspaces[trade].exercised ? 1 : 0;
      partial.bermudan_near_boundary +=
          workspace.bermudan_workspaces[trade].near_boundary ? 1 : 0;
    }

    const double exposure = std::max(net_value, 0.0);
    {
      mc::CurrentKernelTimingScope timing(mc::KernelTimingBucket::Accumulate);
      partial.net_value_sum += net_value;
      partial.abs_net_value_sum += std::abs(net_value);
      if (exposure > 0.0) {
        ++partial.positive_paths;
        partial.accumulator.add(exposure, workspace.net_gradient);
      } else {
        partial.accumulator.add(exposure, workspace.zero_gradient);
      }
    }
  }
}

MixedXvaResult run_mixed_xva_parallel(const MixedXvaBook& book,
                                      const MixedXvaSpec& spec,
                                      std::size_t requested_threads) {
  const std::size_t threads =
      mc::resolve_thread_count(requested_threads, spec.paths);
  std::vector<WorkerPartial> partials;
  partials.reserve(threads);
  for (std::size_t i = 0; i < threads; ++i) {
    partials.emplace_back(spec.active_inputs);
  }

  std::vector<std::thread> workers;
  workers.reserve(threads);
  for (std::size_t worker = 0; worker < threads; ++worker) {
    const mc::PathRange range =
        mc::range_for_worker(spec.paths, worker, threads);
    workers.emplace_back([&, worker, range] {
      run_worker_range(book, spec, range.begin, range.count, partials[worker]);
    });
  }
  for (std::thread& worker : workers) {
    worker.join();
  }

  MixedXvaResult output;
  mc::McAccumulator reduced(spec.active_inputs);
  double net_value_sum = 0.0;
  double abs_net_value_sum = 0.0;
  std::size_t positive_paths = 0;
  std::size_t bermudan_paths = 0;
  std::size_t bermudan_exercises = 0;
  std::size_t bermudan_near_boundary = 0;
  {
    mc::KernelTimingScope timing(output.timing.merge_seconds);
    for (const WorkerPartial& partial : partials) {
      reduced.merge(partial.accumulator);
      output.timing.merge(partial.timing);
      net_value_sum += partial.net_value_sum;
      abs_net_value_sum += partial.abs_net_value_sum;
      positive_paths += partial.positive_paths;
      bermudan_paths += partial.bermudan_paths;
      bermudan_exercises += partial.bermudan_exercises;
      bermudan_near_boundary += partial.bermudan_near_boundary;
    }
  }
  output.exposure = reduced.result();
  const double inv_paths = spec.paths == 0
                               ? 0.0
                               : 1.0 / static_cast<double>(spec.paths);
  output.positive_exposure_rate =
      static_cast<double>(positive_paths) * inv_paths;
  output.average_net_value = net_value_sum * inv_paths;
  output.average_abs_net_value = abs_net_value_sum * inv_paths;
  if (bermudan_paths != 0) {
    output.bermudan_exercise_rate =
        static_cast<double>(bermudan_exercises) /
        static_cast<double>(bermudan_paths);
    output.bermudan_near_boundary_rate =
        static_cast<double>(bermudan_near_boundary) /
        static_cast<double>(bermudan_paths);
  }
  return output;
}

void run_naive_worker_range(const MixedXvaBook& book,
                            const MixedXvaSpec& spec,
                            std::size_t first_path,
                            std::size_t path_count,
                            WorkerPartial& partial) {
  mc::KernelTimingContext timing_context(&partial.timing);
  XvaBenchmarkRng rng;
  rng.reserve_dimension(book.max_steps);
  rng.begin_path_range(spec.seed, first_path, path_count, book.max_steps);
  NaiveWorkerWorkspace workspace(book);
  partial.timing.paths += path_count;

  for (std::size_t local = 0; local < path_count; ++local) {
    {
      mc::CurrentKernelTimingScope timing(mc::KernelTimingBucket::RngFill);
      rng.next_path_normals(workspace.normals.data());
    }

    aad::FastActive exposure;
    double net_value = 0.0;
    bool positive_exposure = false;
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

      aad::FastActive net = math.constant(0.0);
      for (std::size_t trade = 0; trade < book.swaps.size(); ++trade) {
        net = math.add(net, naive_swap_path_value(
                                book.swaps[trade], workspace.zero_rates,
                                workspace.normals.data(),
                                workspace.swap_workspaces[trade], math));
      }
      for (std::size_t trade = 0; trade < book.swaptions.size(); ++trade) {
        net = math.add(net, naive_european_swaption_path_value(
                                book.swaptions[trade], workspace.zero_rates,
                                workspace.normals.data(),
                                workspace.swaption_workspaces[trade], math));
      }
      for (std::size_t trade = 0; trade < book.bermudans.size(); ++trade) {
        bool exercised = false;
        bool near_boundary = false;
        net = math.add(net, naive_bermudan_path_value(
                                book.bermudans[trade],
                                book.bermudan_policies[trade],
                                workspace.zero_rates,
                                workspace.normals.data(),
                                workspace.bermudan_workspaces[trade], math,
                                exercised, near_boundary));
        ++partial.bermudan_paths;
        partial.bermudan_exercises += exercised ? 1 : 0;
        partial.bermudan_near_boundary += near_boundary ? 1 : 0;
      }

      net_value = net.value;
      positive_exposure = net_value > 0.0;
      exposure = positive_exposure ? net : math.constant(0.0);
      tape_nodes = workspace.context.tape().node_count();
    }

    {
      mc::CurrentKernelTimingScope timing(mc::KernelTimingBucket::Reverse);
      workspace.context.mark_output_and_reverse_fresh(exposure);
      if (positive_exposure) {
        for (std::size_t i = 0; i < spec.active_inputs; ++i) {
          workspace.gradient[i] =
              workspace.context.tape().derivative(static_cast<int>(i + 1));
        }
      } else {
        std::fill(workspace.gradient.begin(), workspace.gradient.end(), 0.0);
      }
    }

    {
      mc::CurrentKernelTimingScope timing(mc::KernelTimingBucket::Accumulate);
      partial.net_value_sum += net_value;
      partial.abs_net_value_sum += std::abs(net_value);
      if (positive_exposure) {
        ++partial.positive_paths;
      }
      partial.accumulator.add(
          positive_exposure ? net_value : 0.0,
          positive_exposure ? workspace.gradient : workspace.zero_gradient,
          tape_nodes);
    }
  }
}

MixedXvaResult run_naive_mixed_xva_parallel(const MixedXvaBook& book,
                                            const MixedXvaSpec& spec,
                                            std::size_t requested_threads) {
  const std::size_t threads =
      mc::resolve_thread_count(requested_threads, spec.paths);
  std::vector<WorkerPartial> partials;
  partials.reserve(threads);
  for (std::size_t i = 0; i < threads; ++i) {
    partials.emplace_back(spec.active_inputs);
  }

  std::vector<std::thread> workers;
  workers.reserve(threads);
  for (std::size_t worker = 0; worker < threads; ++worker) {
    const mc::PathRange range =
        mc::range_for_worker(spec.paths, worker, threads);
    workers.emplace_back([&, worker, range] {
      run_naive_worker_range(
          book, spec, range.begin, range.count, partials[worker]);
    });
  }
  for (std::thread& worker : workers) {
    worker.join();
  }

  MixedXvaResult output;
  mc::McAccumulator reduced(spec.active_inputs);
  double net_value_sum = 0.0;
  double abs_net_value_sum = 0.0;
  std::size_t positive_paths = 0;
  std::size_t bermudan_paths = 0;
  std::size_t bermudan_exercises = 0;
  std::size_t bermudan_near_boundary = 0;
  {
    mc::KernelTimingScope timing(output.timing.merge_seconds);
    for (const WorkerPartial& partial : partials) {
      reduced.merge(partial.accumulator);
      output.timing.merge(partial.timing);
      net_value_sum += partial.net_value_sum;
      abs_net_value_sum += partial.abs_net_value_sum;
      positive_paths += partial.positive_paths;
      bermudan_paths += partial.bermudan_paths;
      bermudan_exercises += partial.bermudan_exercises;
      bermudan_near_boundary += partial.bermudan_near_boundary;
    }
  }
  output.exposure = reduced.result();
  const double inv_paths = spec.paths == 0
                               ? 0.0
                               : 1.0 / static_cast<double>(spec.paths);
  output.positive_exposure_rate =
      static_cast<double>(positive_paths) * inv_paths;
  output.average_net_value = net_value_sum * inv_paths;
  output.average_abs_net_value = abs_net_value_sum * inv_paths;
  if (bermudan_paths != 0) {
    output.bermudan_exercise_rate =
        static_cast<double>(bermudan_exercises) /
        static_cast<double>(bermudan_paths);
    output.bermudan_near_boundary_rate =
        static_cast<double>(bermudan_near_boundary) /
        static_cast<double>(bermudan_paths);
  }
  return output;
}

template <class Callable>
TimedMixedXvaResult time_repeated(int repeats, Callable&& callable) {
  TimedMixedXvaResult output;
  std::vector<double> timings;
  timings.reserve(static_cast<std::size_t>(repeats));

  output.result = callable();
  for (int i = 0; i < repeats; ++i) {
    double seconds = time_call([&] { output.result = callable(); });
    timings.push_back(seconds);
  }
  std::sort(timings.begin(), timings.end());
  output.best_seconds = timings.front();
  output.worst_seconds = timings.back();
  output.median_seconds = timings[timings.size() / 2];
  return output;
}

double gradient_l1(const std::vector<double>& gradient) {
  double total = 0.0;
  for (double value : gradient) {
    total += std::abs(value);
  }
  return total;
}

}  // namespace xva_bench
