#pragma once

#include "aad/context.hpp"
#include "benchmarks/support/xva_exposure_workspaces.hpp"

namespace xva_bench {

struct NaiveTradeWorkspace;

std::size_t bermudan_selected_future_exercise(
    const rates::CompiledRatesWorkload& workload,
    const rates::FrozenExercisePolicy& policy,
    std::uint32_t exposure_event,
    const XvaTradeWorkspace& workspace);

double bermudan_future_mtm(const rates::CompiledRatesWorkload& workload,
                           const rates::FrozenExercisePolicy& policy,
                           std::uint32_t exposure_event,
                           const XvaTradeWorkspace& workspace);

void add_bermudan_future_adjoints(const rates::CompiledRatesWorkload& workload,
                                  const rates::FrozenExercisePolicy& policy,
                                  std::uint32_t exposure_event,
                                  double coeff,
                                  const XvaTradeWorkspace& read_workspace,
                                  XvaTradeWorkspace& workspace);

void fill_bermudan_intrinsics(const XvaTradeExposureSchedule& schedule,
                              const XvaTradeWorkspace& workspace,
                              std::vector<double>& intrinsics);

std::size_t selected_bermudan_exercise_from_intrinsics(
    const XvaTradeExposureSchedule& schedule,
    const rates::FrozenExercisePolicy& policy,
    std::uint32_t first_future_exercise,
    const std::vector<double>& intrinsics);

void add_bermudan_profile_to_net(
    const rates::FrozenExercisePolicy& policy,
    const XvaTradeExposureSchedule& schedule,
    const std::vector<double>& intrinsics,
    std::vector<double>& net_values);

void add_bermudan_profile_adjoints(
    const rates::FrozenExercisePolicy& policy,
    const XvaTradeExposureSchedule& schedule,
    const std::vector<double>& exposure_coefficients,
    const std::vector<double>& intrinsics,
    std::vector<double>& exercise_coefficients,
    XvaTradeWorkspace& workspace);

void active_fill_bermudan_intrinsics(
    const XvaTradeExposureSchedule& schedule,
    const std::vector<aad::FastActive>& dfs,
    std::vector<aad::FastActive>& intrinsics,
    const aad::TapeMath& math);

void active_add_bermudan_profile_to_net(
    const rates::FrozenExercisePolicy& policy,
    const XvaTradeExposureSchedule& schedule,
    const std::vector<aad::FastActive>& intrinsics,
    std::vector<aad::FastActive>& net_values,
    const aad::TapeMath& math);

aad::FastActive naive_bermudan_future_mtm_active(
    const rates::CompiledRatesWorkload& workload,
    const rates::FrozenExercisePolicy& policy,
    std::uint32_t exposure_event,
    NaiveTradeWorkspace& workspace,
    const aad::TapeMath& math);

}  // namespace xva_bench
