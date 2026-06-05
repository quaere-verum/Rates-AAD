#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>

#if defined(RATES_AAD_ENABLE_SLEEF) && defined(RATES_AAD_ENABLE_AVX2)
#include <sleef.h>
#endif

#include "util/simd.hpp"

namespace rng {

inline double normal_icdf(double p) noexcept {
  const double a1 = -3.969683028665376e+01;
  const double a2 = 2.209460984245205e+02;
  const double a3 = -2.759285104469687e+02;
  const double a4 = 1.383577518672690e+02;
  const double a5 = -3.066479806614716e+01;
  const double a6 = 2.506628277459239e+00;

  const double b1 = -5.447609879822406e+01;
  const double b2 = 1.615858368580409e+02;
  const double b3 = -1.556989798598866e+02;
  const double b4 = 6.680131188771972e+01;
  const double b5 = -1.328068155288572e+01;

  const double c1 = -7.784894002430293e-03;
  const double c2 = -3.223964580411365e-01;
  const double c3 = -2.400758277161838e+00;
  const double c4 = -2.549732539343734e+00;
  const double c5 = 4.374664141464968e+00;
  const double c6 = 2.938163982698783e+00;

  const double d1 = 7.784695709041462e-03;
  const double d2 = 3.224671290700398e-01;
  const double d3 = 2.445134137142996e+00;
  const double d4 = 3.754408661907416e+00;

  constexpr double plow = 0.02425;
  constexpr double phigh = 1.0 - plow;

  if (p < plow) {
    const double q = std::sqrt(-2.0 * std::log(p));
    return (((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) /
           ((((d1 * q + d2) * q + d3) * q + d4) * q + 1.0);
  }
  if (p > phigh) {
    const double q = std::sqrt(-2.0 * std::log(1.0 - p));
    return -(((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) /
            ((((d1 * q + d2) * q + d3) * q + d4) * q + 1.0);
  }

  const double q = p - 0.5;
  const double r = q * q;
  return (((((a1 * r + a2) * r + a3) * r + a4) * r + a5) * r + a6) * q /
         (((((b1 * r + b2) * r + b3) * r + b4) * r + b5) * r + 1.0);
}

#if defined(RATES_AAD_ENABLE_AVX2)
inline util::simd::Vec4d normal_icdf4_central(util::simd::Vec4d p) noexcept {
  using util::simd::Vec4d;
  const Vec4d q = p - Vec4d(0.5);
  const Vec4d r = q * q;
  const Vec4d a1(-3.969683028665376e+01);
  const Vec4d a2(2.209460984245205e+02);
  const Vec4d a3(-2.759285104469687e+02);
  const Vec4d a4(1.383577518672690e+02);
  const Vec4d a5(-3.066479806614716e+01);
  const Vec4d a6(2.506628277459239e+00);
  const Vec4d b1(-5.447609879822406e+01);
  const Vec4d b2(1.615858368580409e+02);
  const Vec4d b3(-1.556989798598866e+02);
  const Vec4d b4(6.680131188771972e+01);
  const Vec4d b5(-1.328068155288572e+01);
  Vec4d num = util::simd::fmadd(a1, r, a2);
  num = util::simd::fmadd(num, r, a3);
  num = util::simd::fmadd(num, r, a4);
  num = util::simd::fmadd(num, r, a5);
  num = util::simd::fmadd(num, r, a6);
  num = num * q;
  Vec4d den = util::simd::fmadd(b1, r, b2);
  den = util::simd::fmadd(den, r, b3);
  den = util::simd::fmadd(den, r, b4);
  den = util::simd::fmadd(den, r, b5);
  den = util::simd::fmadd(den, r, Vec4d(1.0));
  return num / den;
}

inline util::simd::Vec4d normal_icdf4_vec(util::simd::Vec4d p) noexcept {
  using util::simd::Vec4d;
  constexpr double plow = 0.02425;
  constexpr double phigh = 1.0 - plow;
  const __m256d low = util::simd::cmp_lt(p, Vec4d(plow));
  const __m256d high = util::simd::cmp_gt(p, Vec4d(phigh));
  if ((util::simd::movemask(low) | util::simd::movemask(high)) == 0) {
    return normal_icdf4_central(p);
  }
  alignas(32) double scalar_p[4];
  alignas(32) double scalar_z[4];
  p.storeu(scalar_p);
  for (std::size_t i = 0; i < 4; ++i) {
    scalar_z[i] = normal_icdf(scalar_p[i]);
  }
  return Vec4d::loadu(scalar_z);
}

inline void normal_icdf4(const double* p, double* out) noexcept {
  normal_icdf4_vec(util::simd::Vec4d::loadu(p)).storeu(out);
}
#endif

}  // namespace rng

namespace mc {

using rng::normal_icdf;
#if defined(RATES_AAD_ENABLE_AVX2)
using rng::normal_icdf4;
using rng::normal_icdf4_central;
using rng::normal_icdf4_vec;
#endif

}  // namespace mc
