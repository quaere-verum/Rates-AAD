#include "rates/engines/compiled/detail/compiled_xva_exposure_detail.hpp"

#include <algorithm>
#include <cmath>
#include <thread>
#include <utility>

#include "execution/execution.hpp"
#include "rates/xva/default_weights.hpp"

namespace rates {

namespace {

std::uint32_t workload_netting_set_id(
    const CompiledRatesWorkload& workload) {
  if (!workload.products.empty()) {
    return workload.products.front().netting_set_id;
  }
  if (!workload.cashflows.empty()) {
    return workload.cashflows.front().netting_set_id;
  }
  if (!workload.exercises.empty()) {
    return workload.exercises.front().netting_set_id;
  }
  return 0;
}

double estimate_workload_cost(const CompiledRatesWorkload& workload,
                              std::size_t exposure_count,
                              bool optional_product,
                              const XvaConfig& xva_config,
                              std::size_t netting_sets) {
  const double product_count =
      static_cast<double>(workload.products.size());
  const double cashflow_count =
      static_cast<double>(workload.cashflows.size());
  const double product_exposure_count =
      product_count * static_cast<double>(exposure_count);
  const double exercise_count =
      static_cast<double>(workload.exercises.size());
  const double optional_count = optional_product ? product_count : 0.0;
  const double cashflow_visits =
      cashflow_count * static_cast<double>(exposure_count);
  const double reverse_scatter_ops = cashflow_visits + product_exposure_count;
  double csa_multiplier = 1.0;
  if (!xva_config.csa_by_netting_set.empty()) {
    const CsaTerms& terms = csa_terms_for_netting_set(
        xva_config, workload_netting_set_id(workload), netting_sets);
    switch (terms.mode) {
      case CollateralizationMode::Uncollateralized:
        csa_multiplier = 1.0;
        break;
      case CollateralizationMode::VariationMargin:
        csa_multiplier = 1.15;
        break;
      case CollateralizationMode::VariationMarginWithIndependentAmount:
        csa_multiplier = 1.25;
        break;
    }
  }
  return csa_multiplier *
         (product_count + 0.25 * cashflow_count + product_exposure_count +
          0.05 * cashflow_visits + 0.05 * reverse_scatter_ops +
          6.0 * exercise_count + 10.0 * optional_count);
}

std::size_t estimate_book_netting_sets(const CompiledXvaExposureBook& book) {
  std::uint32_t max_id = 0;
  const auto scan = [&max_id](const std::vector<CompiledRatesWorkload>& workloads) {
    for (const CompiledRatesWorkload& workload : workloads) {
      max_id = std::max(max_id, workload_netting_set_id(workload));
    }
  };
  scan(book.swaps);
  scan(book.swaptions);
  scan(book.bermudans);
  return static_cast<std::size_t>(max_id) + 1;
}

void refresh_book_steps(CompiledXvaExposureBook& book) {
  book.max_steps = 0;
  const auto update = [&book](const CompiledRatesWorkload& workload) {
    book.max_steps = std::max(book.max_steps, workload.grid.steps);
  };
  for (const CompiledRatesWorkload& workload : book.swaps) {
    update(workload);
  }
  for (const CompiledRatesWorkload& workload : book.swaptions) {
    update(workload);
  }
  for (const CompiledRatesWorkload& workload : book.bermudans) {
    update(workload);
  }
}

CompiledXvaExposureBook make_empty_book_like(
    const CompiledXvaExposureBook& book) {
  CompiledXvaExposureBook output;
  output.curve = book.curve;
  output.model = book.model;
  output.exposure_times = book.exposure_times;
  output.sparse_path = book.sparse_path;
  return output;
}

enum class WorkloadKind { Swap, Swaption, Bermudan };

struct WorkloadRef {
  WorkloadKind kind = WorkloadKind::Swap;
  std::size_t index = 0;
};

struct PartitionUnit {
  std::vector<WorkloadRef> workloads;
  double cost = 0.0;
};

const CompiledRatesWorkload& workload_for_ref(const CompiledXvaExposureBook& book,
                                              WorkloadRef ref) {
  switch (ref.kind) {
    case WorkloadKind::Swap:
      return book.swaps[ref.index];
    case WorkloadKind::Swaption:
      return book.swaptions[ref.index];
    case WorkloadKind::Bermudan:
      return book.bermudans[ref.index];
  }
  return book.swaps[ref.index];
}

bool workload_ref_is_optional(WorkloadRef ref) noexcept {
  return ref.kind != WorkloadKind::Swap;
}

double estimate_partition_unit_cost(const CompiledXvaExposureBook& book,
                                    const PartitionUnit& unit,
                                    const XvaConfig& xva_config,
                                    std::size_t netting_sets) {
  double cost = 0.0;
  for (WorkloadRef ref : unit.workloads) {
    cost += estimate_workload_cost(workload_for_ref(book, ref),
                                   book.exposure_times.size(),
                                   workload_ref_is_optional(ref),
                                   xva_config, netting_sets);
  }
  return cost;
}

std::vector<WorkloadRef> all_workload_refs(const CompiledXvaExposureBook& book) {
  std::vector<WorkloadRef> refs;
  refs.reserve(book.swaps.size() + book.swaptions.size() + book.bermudans.size());
  for (std::size_t i = 0; i < book.swaps.size(); ++i) {
    refs.push_back(WorkloadRef{WorkloadKind::Swap, i});
  }
  for (std::size_t i = 0; i < book.swaptions.size(); ++i) {
    refs.push_back(WorkloadRef{WorkloadKind::Swaption, i});
  }
  for (std::size_t i = 0; i < book.bermudans.size(); ++i) {
    refs.push_back(WorkloadRef{WorkloadKind::Bermudan, i});
  }
  return refs;
}

std::vector<PartitionUnit> partition_by_product(
    const CompiledXvaExposureBook& book,
    const XvaConfig& xva_config,
    std::size_t netting_sets) {
  std::vector<PartitionUnit> units;
  const std::vector<WorkloadRef> refs = all_workload_refs(book);
  units.reserve(refs.size());
  for (WorkloadRef ref : refs) {
    PartitionUnit unit;
    unit.workloads.push_back(ref);
    unit.cost =
        estimate_partition_unit_cost(book, unit, xva_config, netting_sets);
    units.push_back(std::move(unit));
  }
  return units;
}

std::vector<PartitionUnit> partition_by_netting_set(
    const CompiledXvaExposureBook& book,
    const XvaConfig& xva_config,
    std::size_t netting_sets) {
  std::vector<WorkloadRef> refs = all_workload_refs(book);
  std::sort(refs.begin(), refs.end(), [&](WorkloadRef lhs, WorkloadRef rhs) {
    const std::uint32_t lhs_netting =
        workload_netting_set_id(workload_for_ref(book, lhs));
    const std::uint32_t rhs_netting =
        workload_netting_set_id(workload_for_ref(book, rhs));
    if (lhs_netting != rhs_netting) {
      return lhs_netting < rhs_netting;
    }
    if (lhs.kind != rhs.kind) {
      return static_cast<int>(lhs.kind) < static_cast<int>(rhs.kind);
    }
    return lhs.index < rhs.index;
  });

  std::vector<PartitionUnit> units;
  for (WorkloadRef ref : refs) {
    const std::uint32_t netting_set =
        workload_netting_set_id(workload_for_ref(book, ref));
    if (units.empty() ||
        workload_netting_set_id(workload_for_ref(book,
                                                 units.back().workloads.front())) !=
            netting_set) {
      units.push_back(PartitionUnit{});
    }
    units.back().workloads.push_back(ref);
  }
  for (PartitionUnit& unit : units) {
    unit.cost =
        estimate_partition_unit_cost(book, unit, xva_config, netting_sets);
  }
  return units;
}

std::vector<std::vector<std::size_t>> cost_weighted_groups(
    const std::vector<PartitionUnit>& units,
    std::size_t requested_threads) {
  if (units.empty()) {
    return {};
  }
  const std::size_t groups =
      std::max<std::size_t>(1, std::min(requested_threads, units.size()));
  std::vector<std::vector<std::size_t>> assignments(groups);
  std::vector<double> group_costs(groups, 0.0);
  std::vector<std::pair<double, std::size_t>> costs;
  costs.reserve(units.size());
  for (std::size_t i = 0; i < units.size(); ++i) {
    costs.emplace_back(units[i].cost, i);
  }
  std::sort(costs.begin(), costs.end(), [](const auto& lhs, const auto& rhs) {
    if (lhs.first != rhs.first) {
      return lhs.first > rhs.first;
    }
    return lhs.second < rhs.second;
  });
  for (const auto& cost : costs) {
    const auto min_it =
        std::min_element(group_costs.begin(), group_costs.end());
    const std::size_t group =
        static_cast<std::size_t>(min_it - group_costs.begin());
    assignments[group].push_back(cost.second);
    group_costs[group] += cost.first;
  }
  return assignments;
}

CompiledXvaExposureBook make_group_book(
    const CompiledXvaExposureBook& source,
    const std::vector<PartitionUnit>& units,
    const std::vector<std::size_t>& group) {
  CompiledXvaExposureBook output = make_empty_book_like(source);
  for (const std::size_t unit_index : group) {
    for (WorkloadRef ref : units[unit_index].workloads) {
      switch (ref.kind) {
        case WorkloadKind::Swap:
          output.swaps.push_back(source.swaps[ref.index]);
          break;
        case WorkloadKind::Swaption:
          output.swaptions.push_back(source.swaptions[ref.index]);
          break;
        case WorkloadKind::Bermudan:
          output.bermudans.push_back(source.bermudans[ref.index]);
          if (ref.index < source.bermudan_policies.size()) {
            output.bermudan_policies.push_back(
                source.bermudan_policies[ref.index]);
          }
          break;
      }
    }
  }
  refresh_book_steps(output);
  return output;
}

CompiledXvaExposureRunResult combine_exposure_results(
    const std::vector<CompiledXvaExposureRunResult>& results,
    const CompiledXvaExposureRunConfig& run_config,
    const XvaConfig& xva_config) {
  CompiledXvaExposureRunResult combined;
  combined.xva.epe_profile.assign(xva_config.exposure_times.size(), 0.0);
  combined.xva.ene_profile.assign(xva_config.exposure_times.size(), 0.0);
  combined.xva.gradients.assign(run_config.active_inputs, 0.0);
  for (const CompiledXvaExposureRunResult& result : results) {
    combined.xva.cva += result.xva.cva;
    combined.xva.dva += result.xva.dva;
    combined.xva.cva_minus_dva += result.xva.cva_minus_dva;
    combined.standard_error +=
        result.standard_error * result.standard_error;
    combined.average_tape_nodes += result.average_tape_nodes;
    combined.timing.merge(result.timing);
    for (std::size_t i = 0; i < combined.xva.epe_profile.size(); ++i) {
      combined.xva.epe_profile[i] += result.xva.epe_profile[i];
      combined.xva.ene_profile[i] += result.xva.ene_profile[i];
    }
    for (std::size_t i = 0; i < combined.xva.gradients.size(); ++i) {
      combined.xva.gradients[i] += result.xva.gradients[i];
    }
  }
  combined.standard_error = std::sqrt(combined.standard_error);
  return combined;
}

template <class Runner>
CompiledXvaExposureRunResult run_cost_weighted_netting_sets(
    const CompiledXvaExposureBook& book,
    const CompiledXvaExposureRunConfig& run_config,
    const XvaConfig& xva_config,
    std::size_t requested_threads,
    Runner&& runner) {
  const std::size_t netting_sets = estimate_book_netting_sets(book);
  const std::vector<PartitionUnit> units =
      run_config.scheduling_policy == ThreadSchedulingPolicy::CostWeightedProducts
          ? partition_by_product(book, xva_config, netting_sets)
          : partition_by_netting_set(book, xva_config, netting_sets);
  if (units.size() <= 1) {
    CompiledXvaExposureRunConfig static_config = run_config;
    static_config.scheduling_policy =
        ThreadSchedulingPolicy::StaticEqualPathRanges;
    return runner(book, static_config, xva_config, requested_threads);
  }

  const std::vector<std::vector<std::size_t>> groups =
      cost_weighted_groups(units, requested_threads);
  std::vector<std::vector<std::size_t>> non_empty_groups;
  non_empty_groups.reserve(groups.size());
  for (const std::vector<std::size_t>& group : groups) {
    if (!group.empty()) {
      non_empty_groups.push_back(group);
    }
  }
  std::vector<CompiledXvaExposureRunResult> results(non_empty_groups.size());
  std::vector<std::thread> workers;
  workers.reserve(non_empty_groups.size());
  for (std::size_t group_index = 0; group_index < non_empty_groups.size();
       ++group_index) {
    CompiledXvaExposureBook group_book =
        make_group_book(book, units, non_empty_groups[group_index]);
    workers.emplace_back(
        [&, group_index, group_book = std::move(group_book)] {
          CompiledXvaExposureRunConfig static_config = run_config;
          static_config.scheduling_policy =
              ThreadSchedulingPolicy::StaticEqualPathRanges;
          results[group_index] =
              runner(group_book, static_config, xva_config, std::size_t{1});
        });
  }
  for (std::thread& worker : workers) {
    worker.join();
  }
  return combine_exposure_results(results, run_config, xva_config);
}

template <class Worker>
CompiledXvaExposureRunResult run_parallel(
    const CompiledXvaExposureRunConfig& run_config,
    const XvaConfig& xva_config,
    std::size_t requested_threads,
    Worker&& worker_fn) {
  const XvaDefaultWeights default_weights = make_xva_default_weights(xva_config);
  const std::size_t threads =
      execution::resolve_thread_count(requested_threads, run_config.paths);
  std::vector<XvaWorkerPartial> partials;
  partials.reserve(threads);
  for (std::size_t i = 0; i < threads; ++i) {
    partials.emplace_back(run_config.active_inputs,
                          xva_config.exposure_times.size());
  }

  std::vector<std::thread> workers;
  workers.reserve(threads);
  for (std::size_t worker = 0; worker < threads; ++worker) {
    const execution::PathRange range =
        execution::range_for_worker(run_config.paths, worker, threads);
    workers.emplace_back([&, worker, range] {
      worker_fn(default_weights, range, partials[worker]);
    });
  }
  for (std::thread& worker : workers) {
    worker.join();
  }
  return reduce_xva_partials(xva_config, run_config, partials);
}

}  // namespace

CompiledXvaExposureRunResult run_compiled_xva_exposure_parallel(
    const CompiledXvaExposureBook& book,
    const CompiledXvaExposureRunConfig& run_config,
    const XvaConfig& xva_config,
    std::size_t requested_threads) {
  if (run_config.scheduling_policy !=
      ThreadSchedulingPolicy::StaticEqualPathRanges) {
    return run_cost_weighted_netting_sets(
        book, run_config, xva_config, requested_threads,
        [](const CompiledXvaExposureBook& scheduled_book,
           const CompiledXvaExposureRunConfig& scheduled_config,
           const XvaConfig& scheduled_xva_config,
           std::size_t scheduled_threads) {
          return run_compiled_xva_exposure_parallel(
              scheduled_book, scheduled_config, scheduled_xva_config,
              scheduled_threads);
        });
  }
  const XvaCompiledExposureSchedules schedules =
      run_config.cashflow_compression_policy != CashflowCompressionPolicy::Off
          ? make_sparse_xva_exposure_schedules_multi_netting(
                book, xva_config.exposure_times)
          : make_sparse_xva_exposure_schedules(book,
                                                xva_config.exposure_times);
  const XvaExposureWorkspacePlan workspace_plan =
      make_xva_exposure_workspace_plan(
          schedules, xva_config.exposure_times.size(),
          run_config.exposure_workspace_policy,
          !xva_config.csa_by_netting_set.empty());
  return run_parallel(run_config, xva_config, requested_threads,
                      [&](const XvaDefaultWeights& default_weights,
                          const execution::PathRange& range,
                          XvaWorkerPartial& partial) {
#if defined(RATES_AAD_ENABLE_AVX2)
                        run_event_time_xva_batch4_worker_range(
                            book, run_config, xva_config, default_weights,
                            schedules, workspace_plan, range.begin,
                            range.count, partial);
#else
                        run_event_time_xva_worker_range(
                            book, run_config, xva_config, default_weights,
                            schedules, workspace_plan, range.begin,
                            range.count, partial);
#endif
                      });
}

CompiledXvaExposureRunResult run_compiled_xva_exposure_scalar_parallel(
    const CompiledXvaExposureBook& book,
    const CompiledXvaExposureRunConfig& run_config,
    const XvaConfig& xva_config,
    std::size_t requested_threads) {
  if (run_config.scheduling_policy !=
      ThreadSchedulingPolicy::StaticEqualPathRanges) {
    return run_cost_weighted_netting_sets(
        book, run_config, xva_config, requested_threads,
        [](const CompiledXvaExposureBook& scheduled_book,
           const CompiledXvaExposureRunConfig& scheduled_config,
           const XvaConfig& scheduled_xva_config,
           std::size_t scheduled_threads) {
          return run_compiled_xva_exposure_scalar_parallel(
              scheduled_book, scheduled_config, scheduled_xva_config,
              scheduled_threads);
        });
  }
  const XvaCompiledExposureSchedules schedules =
      run_config.cashflow_compression_policy != CashflowCompressionPolicy::Off
          ? make_sparse_xva_exposure_schedules_multi_netting(
                book, xva_config.exposure_times)
          : make_sparse_xva_exposure_schedules(book,
                                                xva_config.exposure_times);
  const XvaExposureWorkspacePlan workspace_plan =
      make_xva_exposure_workspace_plan(
          schedules, xva_config.exposure_times.size(),
          run_config.exposure_workspace_policy,
          !xva_config.csa_by_netting_set.empty());
  return run_parallel(run_config, xva_config, requested_threads,
                      [&](const XvaDefaultWeights& default_weights,
                          const execution::PathRange& range,
                          XvaWorkerPartial& partial) {
                        run_event_time_xva_worker_range(
                            book, run_config, xva_config, default_weights,
                            schedules, workspace_plan, range.begin,
                            range.count, partial);
                      });
}

CompiledXvaExposureRunResult run_compiled_xva_exposure_batch4_parallel(
    const CompiledXvaExposureBook& book,
    const CompiledXvaExposureRunConfig& run_config,
    const XvaConfig& xva_config,
    std::size_t requested_threads) {
  if (run_config.scheduling_policy !=
      ThreadSchedulingPolicy::StaticEqualPathRanges) {
    return run_cost_weighted_netting_sets(
        book, run_config, xva_config, requested_threads,
        [](const CompiledXvaExposureBook& scheduled_book,
           const CompiledXvaExposureRunConfig& scheduled_config,
           const XvaConfig& scheduled_xva_config,
           std::size_t scheduled_threads) {
          return run_compiled_xva_exposure_batch4_parallel(
              scheduled_book, scheduled_config, scheduled_xva_config,
              scheduled_threads);
        });
  }
#if defined(RATES_AAD_ENABLE_AVX2)
  const XvaCompiledExposureSchedules schedules =
      make_sparse_xva_exposure_schedules(book, xva_config.exposure_times);
  const XvaExposureWorkspacePlan workspace_plan =
      make_xva_exposure_workspace_plan(
          schedules, xva_config.exposure_times.size(),
          run_config.exposure_workspace_policy,
          !xva_config.csa_by_netting_set.empty());
  return run_parallel(run_config, xva_config, requested_threads,
                      [&](const XvaDefaultWeights& default_weights,
                          const execution::PathRange& range,
                          XvaWorkerPartial& partial) {
                        run_event_time_xva_batch4_worker_range(
                            book, run_config, xva_config, default_weights,
                            schedules, workspace_plan, range.begin,
                            range.count, partial);
                      });
#else
  return run_compiled_xva_exposure_scalar_parallel(book, run_config, xva_config,
                                                   requested_threads);
#endif
}

CompiledXvaExposureRunResult run_compiled_xva_exposure_batch4_multi_netting_parallel(
    const CompiledXvaExposureBook& book,
    const CompiledXvaExposureRunConfig& run_config,
    const XvaConfig& xva_config,
    std::size_t requested_threads) {
  if (run_config.scheduling_policy !=
      ThreadSchedulingPolicy::StaticEqualPathRanges) {
    return run_cost_weighted_netting_sets(
        book, run_config, xva_config, requested_threads,
        [](const CompiledXvaExposureBook& scheduled_book,
           const CompiledXvaExposureRunConfig& scheduled_config,
           const XvaConfig& scheduled_xva_config,
           std::size_t scheduled_threads) {
          return run_compiled_xva_exposure_batch4_multi_netting_parallel(
              scheduled_book, scheduled_config, scheduled_xva_config,
              scheduled_threads);
        });
  }
#if defined(RATES_AAD_ENABLE_AVX2)
  const XvaCompiledExposureSchedules schedules =
      make_sparse_xva_exposure_schedules_multi_netting(
          book, xva_config.exposure_times);
  const XvaExposureWorkspacePlan workspace_plan =
      make_xva_exposure_workspace_plan(
          schedules, xva_config.exposure_times.size(),
          run_config.exposure_workspace_policy,
          !xva_config.csa_by_netting_set.empty());
  return run_parallel(run_config, xva_config, requested_threads,
                      [&](const XvaDefaultWeights& default_weights,
                          const execution::PathRange& range,
                          XvaWorkerPartial& partial) {
                        run_event_time_xva_batch4_worker_range(
                            book, run_config, xva_config, default_weights,
                            schedules, workspace_plan, range.begin,
                            range.count, partial);
                      });
#else
  return run_compiled_xva_exposure_scalar_parallel(book, run_config, xva_config,
                                                   requested_threads);
#endif
}

CompiledXvaExposureRunResult run_compiled_xva_exposure_batch8_parallel(
    const CompiledXvaExposureBook& book,
    const CompiledXvaExposureRunConfig& run_config,
    const XvaConfig& xva_config,
    std::size_t requested_threads) {
  if (run_config.scheduling_policy !=
      ThreadSchedulingPolicy::StaticEqualPathRanges) {
    return run_cost_weighted_netting_sets(
        book, run_config, xva_config, requested_threads,
        [](const CompiledXvaExposureBook& scheduled_book,
           const CompiledXvaExposureRunConfig& scheduled_config,
           const XvaConfig& scheduled_xva_config,
           std::size_t scheduled_threads) {
          return run_compiled_xva_exposure_batch8_parallel(
              scheduled_book, scheduled_config, scheduled_xva_config,
              scheduled_threads);
        });
  }
#if defined(RATES_AAD_ENABLE_AVX2) && defined(RATES_AAD_ENABLE_AVX512)
  const XvaCompiledExposureSchedules schedules =
      make_sparse_xva_exposure_schedules(book, xva_config.exposure_times);
  return run_parallel(run_config, xva_config, requested_threads,
                      [&](const XvaDefaultWeights& default_weights,
                          const execution::PathRange& range,
                          XvaWorkerPartial& partial) {
                        run_event_time_xva_batch8_worker_range(
                            book, run_config, xva_config, default_weights,
                            schedules, range.begin, range.count, partial);
                      });
#else
  return run_compiled_xva_exposure_batch4_parallel(book, run_config, xva_config,
                                                   requested_threads);
#endif
}

}  // namespace rates
