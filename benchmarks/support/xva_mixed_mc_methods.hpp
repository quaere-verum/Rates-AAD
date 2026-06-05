#pragma once

#include <vector>

#include "aad/context.hpp"
#include "benchmarks/support/xva_book_factory.hpp"
#include "benchmarks/support/xva_exposure_types.hpp"

namespace xva_bench {

struct NaiveTradeWorkspace {
  explicit NaiveTradeWorkspace(const rates::CompiledRatesWorkload& workload)
      : cashflow_dfs(workload.cashflows.size()),
        event_dfs(workload.grid.times.size()) {}

  std::vector<aad::FastActive> cashflow_dfs;
  std::vector<aad::FastActive> event_dfs;
};

struct NaiveWorkerWorkspace {
  explicit NaiveWorkerWorkspace(const MixedXvaBook& book)
      : context(262144),
        zero_rates(book.curve.zero_rates.size()),
        normals(book.max_steps, 0.0),
        gradient(book.curve.zero_rates.size(), 0.0),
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

  aad::Context context;
  std::vector<aad::FastActive> zero_rates;
  std::vector<double> normals;
  std::vector<double> gradient;
  std::vector<double> zero_gradient;
  std::vector<NaiveTradeWorkspace> swap_workspaces;
  std::vector<NaiveTradeWorkspace> swaption_workspaces;
  std::vector<NaiveTradeWorkspace> bermudan_workspaces;
};

void naive_forward_event_dfs(const rates::CompiledRatesWorkload& workload,
                             const std::vector<aad::FastActive>& zero_rates,
                             const double* normals,
                             NaiveTradeWorkspace& workspace,
                             const aad::TapeMath& math);

MixedXvaResult run_mixed_xva_parallel(const MixedXvaBook& book,
                                      const MixedXvaSpec& spec,
                                      std::size_t requested_threads);

MixedXvaResult run_naive_mixed_xva_parallel(const MixedXvaBook& book,
                                            const MixedXvaSpec& spec,
                                            std::size_t requested_threads);

double gradient_l1(const std::vector<double>& gradient);

}  // namespace xva_bench
