#pragma once

#include <cstdint>

#if defined(RATES_AAD_ENABLE_AVX2) || defined(RATES_AAD_ENABLE_AVX512)
#include <immintrin.h>
#endif

namespace util::simd {

#if defined(RATES_AAD_ENABLE_AVX2)

struct Vec4d {
  __m256d v;

  Vec4d() noexcept = default;
  explicit Vec4d(__m256d value) noexcept : v(value) {}
  explicit Vec4d(double value) noexcept : v(_mm256_set1_pd(value)) {}

  static Vec4d loadu(const double* ptr) noexcept { return Vec4d(_mm256_loadu_pd(ptr)); }
  void storeu(double* ptr) const noexcept { _mm256_storeu_pd(ptr, v); }
};

inline Vec4d operator+(Vec4d lhs, Vec4d rhs) noexcept {
  return Vec4d(_mm256_add_pd(lhs.v, rhs.v));
}

inline Vec4d operator-(Vec4d lhs, Vec4d rhs) noexcept {
  return Vec4d(_mm256_sub_pd(lhs.v, rhs.v));
}

inline Vec4d operator*(Vec4d lhs, Vec4d rhs) noexcept {
  return Vec4d(_mm256_mul_pd(lhs.v, rhs.v));
}

inline Vec4d operator/(Vec4d lhs, Vec4d rhs) noexcept {
  return Vec4d(_mm256_div_pd(lhs.v, rhs.v));
}

inline Vec4d fmadd(Vec4d a, Vec4d b, Vec4d c) noexcept {
  return Vec4d(_mm256_fmadd_pd(a.v, b.v, c.v));
}

inline Vec4d blend(Vec4d false_value, Vec4d true_value, __m256d mask) noexcept {
  return Vec4d(_mm256_blendv_pd(false_value.v, true_value.v, mask));
}

inline __m256d cmp_lt(Vec4d lhs, Vec4d rhs) noexcept {
  return _mm256_cmp_pd(lhs.v, rhs.v, _CMP_LT_OQ);
}

inline __m256d cmp_gt(Vec4d lhs, Vec4d rhs) noexcept {
  return _mm256_cmp_pd(lhs.v, rhs.v, _CMP_GT_OQ);
}

inline int movemask(__m256d mask) noexcept { return _mm256_movemask_pd(mask); }

inline Vec4d from_u32_midpoint(std::uint32_t a,
                               std::uint32_t b,
                               std::uint32_t c,
                               std::uint32_t d) noexcept {
  constexpr double scale = 1.0 / 4294967296.0;
  return Vec4d(_mm256_set_pd((static_cast<double>(d) + 0.5) * scale,
                             (static_cast<double>(c) + 0.5) * scale,
                             (static_cast<double>(b) + 0.5) * scale,
                             (static_cast<double>(a) + 0.5) * scale));
}

#endif

#if defined(RATES_AAD_ENABLE_AVX512)

struct Vec8d {
  __m512d v;

  Vec8d() noexcept = default;
  explicit Vec8d(__m512d value) noexcept : v(value) {}
  explicit Vec8d(double value) noexcept : v(_mm512_set1_pd(value)) {}

  static Vec8d loadu(const double* ptr) noexcept { return Vec8d(_mm512_loadu_pd(ptr)); }
  void storeu(double* ptr) const noexcept { _mm512_storeu_pd(ptr, v); }
};

inline Vec8d operator+(Vec8d lhs, Vec8d rhs) noexcept {
  return Vec8d(_mm512_add_pd(lhs.v, rhs.v));
}

inline Vec8d operator-(Vec8d lhs, Vec8d rhs) noexcept {
  return Vec8d(_mm512_sub_pd(lhs.v, rhs.v));
}

inline Vec8d operator*(Vec8d lhs, Vec8d rhs) noexcept {
  return Vec8d(_mm512_mul_pd(lhs.v, rhs.v));
}

inline Vec8d operator/(Vec8d lhs, Vec8d rhs) noexcept {
  return Vec8d(_mm512_div_pd(lhs.v, rhs.v));
}

inline Vec8d fmadd(Vec8d a, Vec8d b, Vec8d c) noexcept {
  return Vec8d(_mm512_fmadd_pd(a.v, b.v, c.v));
}

inline Vec8d blend(Vec8d false_value, Vec8d true_value, __mmask8 mask) noexcept {
  return Vec8d(_mm512_mask_blend_pd(mask, false_value.v, true_value.v));
}

inline __mmask8 cmp_lt(Vec8d lhs, Vec8d rhs) noexcept {
  return _mm512_cmp_pd_mask(lhs.v, rhs.v, _CMP_LT_OQ);
}

inline __mmask8 cmp_gt(Vec8d lhs, Vec8d rhs) noexcept {
  return _mm512_cmp_pd_mask(lhs.v, rhs.v, _CMP_GT_OQ);
}

inline int movemask(__mmask8 mask) noexcept { return static_cast<int>(mask); }

#endif

}  // namespace util::simd
