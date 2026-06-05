#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "execution/kernel_timing.hpp"
#include "rates/engines/compiled/fixed_topology_shape.hpp"
#include "rates/engines/workspaces/fixed_topology_workspace.hpp"
#include "rates/engines/workspaces/prepared_workload.hpp"
#include "util/simd.hpp"

namespace rates {
#if defined(RATES_AAD_ENABLE_AVX2)

inline double pow2_int_double(int exponent) noexcept {
  const std::uint64_t bits =
      static_cast<std::uint64_t>(exponent + 1023) << 52;
  double value = 0.0;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

inline util::simd::Vec4d exp_approx(util::simd::Vec4d x) noexcept {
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

  alignas(32) double n_lanes[4];
  n.storeu(n_lanes);
  alignas(32) double scale[4]{
      pow2_int_double(static_cast<int>(n_lanes[0])),
      pow2_int_double(static_cast<int>(n_lanes[1])),
      pow2_int_double(static_cast<int>(n_lanes[2])),
      pow2_int_double(static_cast<int>(n_lanes[3]))};
  return poly * Vec4d::loadu(scale);
}

inline void fixed_topology_batch4_path_values(
    const PreparedSwapMcWorkload& workload,
    const PreparedSwapKernelShape& kernel_shape,
    FixedSwapAadBatch4Workspace& workspace) {
  using util::simd::Vec4d;

  execution::CurrentKernelTimingScope timing(execution::KernelTimingBucket::Forward);
  const std::size_t steps = workload.steps();
  const std::size_t payments = workload.payments();
  const Vec4d dt(workload.dt());
  const Vec4d phi(workload.phi());
  const Vec4d shock_scale(workload.shock_scale());
  const Vec4d notional(workload.swap().notional);
  const bool receive_float = workload.swap().receive_float;
  Vec4d factor(0.0);
  Vec4d log_df(0.0);
  const double* const step_zero_rates = workload.step_zero_rates().data();
  const std::size_t* const payment_run_start = workload.payment_run_start().data();
  const std::size_t* const payment_run_count = workload.payment_run_count().data();
  const double* const coupon_amounts = workload.coupon_amounts().data();
  for (std::size_t step = 0; step < steps; ++step) {
    const Vec4d normal = Vec4d::loadu(workspace.normals.data() + step * 4);
    factor = phi * factor + shock_scale * normal;
    log_df = log_df - dt * (Vec4d(step_zero_rates[step]) + factor);
    const std::size_t payment_begin = payment_run_start[step];
    const std::size_t payment_end =
        payment_begin + payment_run_count[step];
    for (std::size_t payment = payment_begin; payment < payment_end; ++payment) {
      workspace.payment_dfs[payment] = exp_approx(log_df);
    }
  }

  Vec4d fixed_leg(0.0);
  for (std::size_t i = 0; i < payments; ++i) {
    fixed_leg = fixed_leg + Vec4d(coupon_amounts[i]) * workspace.payment_dfs[i];
  }

  const Vec4d last_df = workspace.payment_dfs.back();
  const Vec4d floating = notional * (Vec4d(1.0) - last_df);
  const Vec4d pv = receive_float ? floating - fixed_leg : fixed_leg - floating;
  pv.storeu(workspace.pv.data());
  (void)kernel_shape;
}

inline void fixed_topology_batch4_path_values_and_gradients(
    const PreparedSwapMcWorkload& workload,
    const PreparedSwapKernelShape& kernel_shape,
    FixedSwapAadBatch4Workspace& workspace) {
  using util::simd::Vec4d;

  const std::size_t steps = workload.steps();
  const std::size_t payments = workload.payments();
  const Vec4d dt(workload.dt());
  const Vec4d phi(workload.phi());
  const Vec4d shock_scale(workload.shock_scale());
  const Vec4d notional(workload.swap().notional);
  const bool receive_float = workload.swap().receive_float;
  const std::size_t* const payment_run_start = workload.payment_run_start().data();
  const std::size_t* const payment_run_count = workload.payment_run_count().data();
  const double* const coupon_amounts = workload.coupon_amounts().data();
  const double* const payment_df_adjoints = workload.payment_df_adjoints().data();

  {
    execution::CurrentKernelTimingScope timing(execution::KernelTimingBucket::Forward);
    Vec4d factor(0.0);
    Vec4d log_df(0.0);
    const double* const step_zero_rates = workload.step_zero_rates().data();
    for (std::size_t step = 0; step < steps; ++step) {
      const Vec4d normal = Vec4d::loadu(workspace.normals.data() + step * 4);
      factor = phi * factor + shock_scale * normal;
      log_df = log_df - dt * (Vec4d(step_zero_rates[step]) + factor);
      const std::size_t payment_begin = payment_run_start[step];
      const std::size_t payment_end =
          payment_begin + payment_run_count[step];
      for (std::size_t payment = payment_begin; payment < payment_end; ++payment) {
        workspace.payment_dfs[payment] = exp_approx(log_df);
      }
    }

    Vec4d fixed_leg(0.0);
    for (std::size_t i = 0; i < payments; ++i) {
      fixed_leg = fixed_leg + Vec4d(coupon_amounts[i]) * workspace.payment_dfs[i];
    }

    const Vec4d last_df = workspace.payment_dfs.back();
    const Vec4d floating = notional * (Vec4d(1.0) - last_df);
    const Vec4d pv = receive_float ? floating - fixed_leg : fixed_leg - floating;
    pv.storeu(workspace.pv.data());
  }

  {
    execution::CurrentKernelTimingScope timing(execution::KernelTimingBucket::Reverse);
    std::fill(workspace.gradient.begin(), workspace.gradient.end(), 0.0);

    Vec4d log_adjoint_carry(0.0);
    const std::size_t* const scatter_count = workload.scatter_count().data();
    const std::size_t* const scatter_first_idx =
        workload.scatter_first_idx().data();
    const std::size_t* const scatter_second_idx =
        workload.scatter_second_idx().data();
    const double* const scatter_first_weight =
        workload.scatter_first_weight().data();
    const double* const scatter_second_weight =
        workload.scatter_second_weight().data();
    double* const gradient = workspace.gradient.data();
    for (std::size_t step = steps; step > 0; --step) {
      const std::size_t step_index = step - 1;
      const std::size_t payment_begin = payment_run_start[step_index];
      const std::size_t payment_end =
          payment_begin + payment_run_count[step_index];
      for (std::size_t payment = payment_end; payment > payment_begin; --payment) {
        const std::size_t payment_index = payment - 1;
        log_adjoint_carry =
            log_adjoint_carry + Vec4d(payment_df_adjoints[payment_index]) *
                                    workspace.payment_dfs[payment_index];
      }

      const Vec4d zero_adjoint = (Vec4d(0.0) - dt) * log_adjoint_carry;
      if (scatter_count[step_index] >= 1) {
        const Vec4d current =
            Vec4d::loadu(gradient + scatter_first_idx[step_index] * 4);
        (current + Vec4d(scatter_first_weight[step_index]) * zero_adjoint)
            .storeu(gradient + scatter_first_idx[step_index] * 4);
        if (scatter_count[step_index] == 2) {
          const Vec4d current_second =
              Vec4d::loadu(gradient + scatter_second_idx[step_index] * 4);
          (current_second + Vec4d(scatter_second_weight[step_index]) *
                                zero_adjoint)
              .storeu(gradient + scatter_second_idx[step_index] * 4);
        }
      }
    }
  }

  (void)kernel_shape;
}

#endif

}  // namespace rates
