#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "rates/engines/compiled/bermudan.hpp"
#include "rates/engines/compiled/compiled_exp_mode.hpp"
#include "rates/engines/compiled/compiled_swaption.hpp"
#include "rates/engines/compiled/compiled_workload.hpp"
#include "rates/engines/compiled/sparse_path.hpp"

namespace xva_bench {

struct MixedXvaSpec {
  std::size_t paths = 10000;
  std::size_t curve_nodes = 20;
  std::size_t active_inputs = 20;
  std::size_t steps_per_year = 12;
  std::size_t bermudan_exercise_dates = 8;
  std::size_t swap_trades = 192;
  std::size_t european_swaption_trades = 64;
  std::size_t bermudan_trades = 32;
  double max_maturity = 30.0;
  int repeats = 1;
  std::uint64_t seed = 20260514;
  bool materialize_path_gradient = false;
  rates::CompiledExpMode exp_mode = rates::CompiledExpMode::Fast;
};

struct MixedXvaBook {
  rates::CurveDefinition curve;
  rates::ShortRateModel model;
  std::vector<double> exposure_times;
  std::vector<rates::CompiledRatesWorkload> swaps;
  std::vector<rates::CompiledRatesWorkload> swaptions;
  std::vector<rates::CompiledRatesWorkload> bermudans;
  std::vector<rates::FrozenExercisePolicy> bermudan_policies;
  rates::SparsePathData sparse_path;
  std::size_t max_steps = 0;
};

double xva_book_dt(const MixedXvaBook& book);
bool xva_workload_has_shared_path_dynamics(
    const rates::CompiledRatesWorkload& workload,
    const MixedXvaBook& book,
    double dt);
bool xva_book_has_shared_path_dynamics(const MixedXvaBook& book);
std::vector<double> xva_book_requested_times(const MixedXvaBook& book);
rates::FixedFloatSwap make_swap(double notional,
                                double fixed_rate,
                                double maturity,
                                bool receive_float);
rates::FrozenExercisePolicy make_policy(std::size_t exercise_count,
                                        double base_threshold,
                                        double slope);
std::vector<double> bermudan_exercises(double maturity,
                                       std::size_t exercise_count);
std::vector<double> annual_exposure_times(double max_maturity);
MixedXvaBook make_mixed_xva_book(
    const MixedXvaSpec& spec,
    const std::vector<double>& exposure_times);
MixedXvaBook make_mixed_xva_book(const MixedXvaSpec& spec);

}  // namespace xva_bench
