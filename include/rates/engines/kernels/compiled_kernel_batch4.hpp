#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include "execution/kernel_timing.hpp"
#include "rates/engines/compiled/compiled_exp_mode.hpp"
#include "rates/engines/compiled/compiled_workload.hpp"
#include "rates/engines/kernels/compiled_kernel_scalar.hpp"
#include "util/simd.hpp"

namespace rates {

#if defined(RATES_AAD_ENABLE_AVX2)

class CompiledPathBatch4Workspace {
 public:
  explicit CompiledPathBatch4Workspace(const CompiledRatesWorkload& workload)
      : normals(workload.grid.steps * 4, 0.0),
        cashflow_dfs(workload.cashflows.size()),
        pv(4, 0.0),
        gradient(workload.active_inputs * 4, 0.0) {}

  std::size_t capacity_bytes() const noexcept {
    return normals.capacity() * sizeof(double) +
           cashflow_dfs.capacity() * sizeof(util::simd::Vec4d) +
           pv.capacity() * sizeof(double) +
           gradient.capacity() * sizeof(double);
  }

  std::vector<double> normals;
  std::vector<util::simd::Vec4d> cashflow_dfs;
  std::vector<double> pv;
  std::vector<double> gradient;
};

inline util::simd::Vec4d compiled_exp_approx(util::simd::Vec4d x) noexcept {
  using util::simd::Vec4d;

  constexpr double inv_ln2 = 1.4426950408889634073599246810019;
  constexpr double ln2_hi = 0.693147180559945286226764;
  constexpr double ln2_lo = 2.319046813846299558417771e-17;

  const __m256d n_raw = _mm256_round_pd(
      (x * Vec4d(inv_ln2)).v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  const Vec4d n(n_raw);
  const Vec4d r = (x - Vec4d(ln2_hi) * n) - Vec4d(ln2_lo) * n;

  Vec4d poly(1.6059043836821613e-10);
  poly = util::simd::fmadd(poly, r, Vec4d(2.08767569878681e-9));
  poly = util::simd::fmadd(poly, r, Vec4d(2.505210838544172e-8));
  poly = util::simd::fmadd(poly, r, Vec4d(2.7557319223985893e-7));
  poly = util::simd::fmadd(poly, r, Vec4d(2.755731922398589e-6));
  poly = util::simd::fmadd(poly, r, Vec4d(2.48015873015873e-5));
  poly = util::simd::fmadd(poly, r, Vec4d(1.984126984126984e-4));
  poly = util::simd::fmadd(poly, r, Vec4d(1.388888888888889e-3));
  poly = util::simd::fmadd(poly, r, Vec4d(8.333333333333333e-3));
  poly = util::simd::fmadd(poly, r, Vec4d(4.166666666666667e-2));
  poly = util::simd::fmadd(poly, r, Vec4d(1.666666666666667e-1));
  poly = util::simd::fmadd(poly, r, Vec4d(5.0e-1));
  poly = util::simd::fmadd(poly, r, Vec4d(1.0));
  poly = util::simd::fmadd(poly, r, Vec4d(1.0));

  const __m128i n_i32 = _mm256_cvtpd_epi32(n_raw);
  const __m256i n_i64 = _mm256_cvtepi32_epi64(n_i32);
  const __m256i biased = _mm256_add_epi64(n_i64, _mm256_set1_epi64x(1023));
  const __m256i scale_bits = _mm256_slli_epi64(biased, 52);
  return poly * Vec4d(_mm256_castsi256_pd(scale_bits));
}

inline util::simd::Vec4d compiled_exp_exact(util::simd::Vec4d x) noexcept {
  alignas(32) double lanes[4];
  x.storeu(lanes);
  lanes[0] = std::exp(lanes[0]);
  lanes[1] = std::exp(lanes[1]);
  lanes[2] = std::exp(lanes[2]);
  lanes[3] = std::exp(lanes[3]);
  return util::simd::Vec4d::loadu(lanes);
}

#if defined(RATES_AAD_ENABLE_AVX512)
inline util::simd::Vec8d compiled_exp_exact(util::simd::Vec8d x) noexcept {
  alignas(64) double lanes[8];
  x.storeu(lanes);
  lanes[0] = std::exp(lanes[0]);
  lanes[1] = std::exp(lanes[1]);
  lanes[2] = std::exp(lanes[2]);
  lanes[3] = std::exp(lanes[3]);
  lanes[4] = std::exp(lanes[4]);
  lanes[5] = std::exp(lanes[5]);
  lanes[6] = std::exp(lanes[6]);
  lanes[7] = std::exp(lanes[7]);
  return util::simd::Vec8d::loadu(lanes);
}
#endif

template <CompiledExpMode Mode>
inline util::simd::Vec4d compiled_exp(util::simd::Vec4d x) noexcept {
  if constexpr (Mode == CompiledExpMode::Exact) {
    return compiled_exp_exact(x);
  } else {
    return compiled_exp_approx(x);
  }
}

inline void compiled_swap_batch4_path_values(
    const CompiledRatesWorkload& workload,
    CompiledPathBatch4Workspace& workspace) {
  using util::simd::Vec4d;

  execution::CurrentKernelTimingScope timing(execution::KernelTimingBucket::Forward);
  const std::size_t steps = workload.grid.steps;
  const Vec4d dt(workload.grid.dt);
  const Vec4d phi(std::exp(-workload.model.mean_reversion * workload.grid.dt));
  const Vec4d shock_scale(workload.model.sigma * std::sqrt(workload.grid.dt));
  Vec4d factor(0.0);
  Vec4d log_df(0.0);
  const double* const step_zero_rates = workload.curve_steps.zero_rate.data();
  const std::uint32_t* const event_run_start =
      workload.grid.first_event_at_step.data();
  const std::uint32_t* const event_run_count =
      workload.grid.event_count_at_step.data();

  for (std::size_t step = 0; step < steps; ++step) {
    const Vec4d normal = Vec4d::loadu(workspace.normals.data() + step * 4);
    factor = phi * factor + shock_scale * normal;
    log_df = log_df - dt * (Vec4d(step_zero_rates[step]) + factor);
    const std::size_t begin = event_run_start[step];
    const std::size_t end = begin + event_run_count[step];
    for (std::size_t cashflow = begin; cashflow < end; ++cashflow) {
      workspace.cashflow_dfs[cashflow] = compiled_exp_approx(log_df);
    }
  }

  Vec4d pv(0.0);
  for (double offset : workload.product_value_offsets) {
    pv = pv + Vec4d(offset);
  }
  for (std::size_t cashflow = 0; cashflow < workload.cashflows.size();
       ++cashflow) {
    pv = pv + Vec4d(workload.cashflows[cashflow].amount) *
                  workspace.cashflow_dfs[cashflow];
  }
  pv.storeu(workspace.pv.data());
}

inline void compiled_swap_batch4_path_values_and_gradients(
    const CompiledRatesWorkload& workload,
    CompiledPathBatch4Workspace& workspace) {
  using util::simd::Vec4d;

  compiled_swap_batch4_path_values(workload, workspace);

  {
    execution::CurrentKernelTimingScope timing(execution::KernelTimingBucket::Reverse);
    std::fill(workspace.gradient.begin(), workspace.gradient.end(), 0.0);

    Vec4d log_adjoint_carry(0.0);
    const Vec4d dt(workload.grid.dt);
    const std::uint32_t* const event_run_start =
        workload.grid.first_event_at_step.data();
    const std::uint32_t* const event_run_count =
        workload.grid.event_count_at_step.data();
    const std::uint8_t* const scatter_count =
        workload.curve_steps.scatter_count.data();
    const std::uint32_t* const first_idx =
        workload.curve_steps.scatter_first_idx.data();
    const std::uint32_t* const second_idx =
        workload.curve_steps.scatter_second_idx.data();
    const double* const first_weight =
        workload.curve_steps.scatter_first_weight.data();
    const double* const second_weight =
        workload.curve_steps.scatter_second_weight.data();
    double* const gradient = workspace.gradient.data();

    for (std::size_t step = workload.grid.steps; step > 0; --step) {
      const std::size_t step_index = step - 1;
      const std::size_t begin = event_run_start[step_index];
      const std::size_t end = begin + event_run_count[step_index];
      for (std::size_t cashflow = end; cashflow > begin; --cashflow) {
        const std::size_t index = cashflow - 1;
        log_adjoint_carry =
            log_adjoint_carry + Vec4d(workload.cashflows[index].amount) *
                                    workspace.cashflow_dfs[index];
      }

      const Vec4d zero_adjoint = (Vec4d(0.0) - dt) * log_adjoint_carry;
      if (scatter_count[step_index] >= 1) {
        const Vec4d current =
            Vec4d::loadu(gradient + first_idx[step_index] * 4);
        (current + Vec4d(first_weight[step_index]) * zero_adjoint)
            .storeu(gradient + first_idx[step_index] * 4);
        if (scatter_count[step_index] == 2) {
          const Vec4d current_second =
              Vec4d::loadu(gradient + second_idx[step_index] * 4);
          (current_second + Vec4d(second_weight[step_index]) * zero_adjoint)
              .storeu(gradient + second_idx[step_index] * 4);
        }
      }
    }
  }
}

inline void compiled_european_swaption_batch4_path_values(
    const CompiledRatesWorkload& workload,
    CompiledPathBatch4Workspace& workspace) {
  using util::simd::Vec4d;

  execution::CurrentKernelTimingScope timing(execution::KernelTimingBucket::Forward);
  const std::size_t steps = workload.grid.steps;
  const Vec4d dt(workload.grid.dt);
  const Vec4d phi(std::exp(-workload.model.mean_reversion * workload.grid.dt));
  const Vec4d shock_scale(workload.model.sigma * std::sqrt(workload.grid.dt));
  Vec4d factor(0.0);
  Vec4d log_df(0.0);
  const double* const step_zero_rates = workload.curve_steps.zero_rate.data();
  const std::uint32_t* const event_run_start =
      workload.grid.first_event_at_step.data();
  const std::uint32_t* const event_run_count =
      workload.grid.event_count_at_step.data();

  for (std::size_t step = 0; step < steps; ++step) {
    const Vec4d normal = Vec4d::loadu(workspace.normals.data() + step * 4);
    factor = phi * factor + shock_scale * normal;
    log_df = log_df - dt * (Vec4d(step_zero_rates[step]) + factor);
    const std::size_t begin = event_run_start[step];
    const std::size_t end = begin + event_run_count[step];
    for (std::size_t cashflow = begin; cashflow < end; ++cashflow) {
      workspace.cashflow_dfs[cashflow] = compiled_exp_approx(log_df);
    }
  }

  const ExerciseEvent& exercise = workload.exercises.front();
  const std::size_t begin = exercise.first_underlying_cashflow;
  const std::size_t end = begin + exercise.underlying_cashflow_count;
  Vec4d intrinsic(0.0);
  for (std::size_t cashflow = begin; cashflow < end; ++cashflow) {
    intrinsic = intrinsic + Vec4d(workload.cashflows[cashflow].amount) *
                                workspace.cashflow_dfs[cashflow];
  }
  const Vec4d indicator = util::simd::blend(
      Vec4d(0.0), Vec4d(1.0), util::simd::cmp_gt(intrinsic, Vec4d(0.0)));
  (intrinsic * indicator).storeu(workspace.pv.data());
}

inline void compiled_european_swaption_batch4_path_values_and_gradients(
    const CompiledRatesWorkload& workload,
    CompiledPathBatch4Workspace& workspace) {
  using util::simd::Vec4d;

  compiled_european_swaption_batch4_path_values(workload, workspace);

  {
    execution::CurrentKernelTimingScope timing(execution::KernelTimingBucket::Reverse);
    std::fill(workspace.gradient.begin(), workspace.gradient.end(), 0.0);

    const Vec4d indicator = Vec4d::loadu(workspace.pv.data());
    const Vec4d active_indicator = util::simd::blend(
        Vec4d(0.0), Vec4d(1.0), util::simd::cmp_gt(indicator, Vec4d(0.0)));
    Vec4d log_adjoint_carry(0.0);
    const Vec4d dt(workload.grid.dt);
    const std::uint32_t* const event_run_start =
        workload.grid.first_event_at_step.data();
    const std::uint32_t* const event_run_count =
        workload.grid.event_count_at_step.data();
    const std::uint8_t* const scatter_count =
        workload.curve_steps.scatter_count.data();
    const std::uint32_t* const first_idx =
        workload.curve_steps.scatter_first_idx.data();
    const std::uint32_t* const second_idx =
        workload.curve_steps.scatter_second_idx.data();
    const double* const first_weight =
        workload.curve_steps.scatter_first_weight.data();
    const double* const second_weight =
        workload.curve_steps.scatter_second_weight.data();
    double* const gradient = workspace.gradient.data();

    for (std::size_t step = workload.grid.steps; step > 0; --step) {
      const std::size_t step_index = step - 1;
      const std::size_t begin = event_run_start[step_index];
      const std::size_t end = begin + event_run_count[step_index];
      for (std::size_t cashflow = end; cashflow > begin; --cashflow) {
        const std::size_t index = cashflow - 1;
        log_adjoint_carry =
            log_adjoint_carry +
            active_indicator * Vec4d(workload.cashflows[index].amount) *
                workspace.cashflow_dfs[index];
      }

      const Vec4d zero_adjoint = (Vec4d(0.0) - dt) * log_adjoint_carry;
      if (scatter_count[step_index] >= 1) {
        const Vec4d current =
            Vec4d::loadu(gradient + first_idx[step_index] * 4);
        (current + Vec4d(first_weight[step_index]) * zero_adjoint)
            .storeu(gradient + first_idx[step_index] * 4);
        if (scatter_count[step_index] == 2) {
          const Vec4d current_second =
              Vec4d::loadu(gradient + second_idx[step_index] * 4);
          (current_second + Vec4d(second_weight[step_index]) * zero_adjoint)
              .storeu(gradient + second_idx[step_index] * 4);
        }
      }
    }
  }
}

#else

class CompiledPathBatch4Workspace {
 public:
  explicit CompiledPathBatch4Workspace(const CompiledRatesWorkload& workload)
      : normals(workload.grid.steps * 4, 0.0),
        pv(4, 0.0),
        gradient(workload.active_inputs * 4, 0.0) {}

  std::size_t capacity_bytes() const noexcept {
    return normals.capacity() * sizeof(double) +
           pv.capacity() * sizeof(double) +
           gradient.capacity() * sizeof(double);
  }

  std::vector<double> normals;
  std::vector<double> pv;
  std::vector<double> gradient;
};

#endif

}  // namespace rates
