#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#if defined(RATES_AAD_ENABLE_SLEEF) && defined(RATES_AAD_ENABLE_AVX2)
#include <sleef.h>
#endif

#include "rng/detail/sobol_direction_numbers.hpp"
#include "rng/normal_icdf.hpp"
#include "util/simd.hpp"

namespace rng {

namespace detail {

inline std::uint64_t mix_counter(std::uint64_t value) noexcept {
  value += 0x9E3779B97F4A7C15ull;
  value = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9ull;
  value = (value ^ (value >> 27)) * 0x94D049BB133111EBull;
  return value ^ (value >> 31);
}

inline std::uint32_t sobol_index_for_path(std::size_t path_index) {
  return static_cast<std::uint32_t>(path_index + 1);
}

inline std::uint32_t max_sobol_index() noexcept {
  return std::numeric_limits<std::uint32_t>::max();
}

inline std::size_t max_sobol_path_index() noexcept {
  return static_cast<std::size_t>(max_sobol_index()) - 1;
}

inline double uniform_from_uint32(std::uint32_t value) noexcept {
  constexpr double scale = 1.0 / 4294967296.0;
  return (static_cast<double>(value) + 0.5) * scale;
}

inline void validate_sobol_dimension(std::size_t dimension) {
  if (dimension > rng::detail::sobol_max_dimension) {
    throw std::invalid_argument("SobolNormalRng dimension exceeds direction table");
  }
}

inline void validate_sobol_path_index(std::size_t path_index) {
  if (path_index > max_sobol_path_index()) {
    throw std::length_error("SobolNormalRng path index exceeds 32-bit Sobol range");
  }
}

inline void validate_sobol_path_range(std::size_t first_path,
                                      std::size_t path_count) {
  if (path_count == 0) {
    return;
  }
  validate_sobol_path_index(first_path);
  if (path_count - 1 > max_sobol_path_index() - first_path) {
    throw std::length_error("SobolNormalRng path range exceeds 32-bit Sobol range");
  }
}

inline std::size_t sobol_advance_bit(std::uint32_t index) noexcept {
  std::size_t bit = 0;
  while ((index & 1u) != 0u) {
    index >>= 1;
    ++bit;
  }
  return bit;
}

inline double box_muller_radius(double u1) noexcept {
  return std::sqrt(-2.0 * std::log(u1));
}

inline void box_muller_pair(double u1,
                            double u2,
                            double& z0,
                            double& z1) noexcept {
  constexpr double two_pi = 6.283185307179586476925286766559;
  const double radius = box_muller_radius(u1);
  const double angle = two_pi * u2;
  z0 = radius * std::cos(angle);
  z1 = radius * std::sin(angle);
}

#if defined(RATES_AAD_ENABLE_AVX2)
inline util::simd::Vec4d u32_midpoint_vec(std::uint32_t a,
                                          std::uint32_t b,
                                          std::uint32_t c,
                                          std::uint32_t d) noexcept {
  return util::simd::from_u32_midpoint(a, b, c, d);
}

inline void store_acklam_batch4(std::uint32_t a,
                                std::uint32_t b,
                                std::uint32_t c,
                                std::uint32_t d,
                                double* out) noexcept {
  normal_icdf4_vec(u32_midpoint_vec(a, b, c, d)).storeu(out);
}

inline void store_box_muller_batch4(std::uint32_t u1_a,
                                    std::uint32_t u1_b,
                                    std::uint32_t u1_c,
                                    std::uint32_t u1_d,
                                    std::uint32_t u2_a,
                                    std::uint32_t u2_b,
                                    std::uint32_t u2_c,
                                    std::uint32_t u2_d,
                                    double* out_cos,
                                    double* out_sin) noexcept {
#if defined(RATES_AAD_ENABLE_SLEEF)
  using util::simd::Vec4d;
  constexpr double two_pi = 6.283185307179586476925286766559;
  const Vec4d u1 = u32_midpoint_vec(u1_a, u1_b, u1_c, u1_d);
  const Vec4d u2 = u32_midpoint_vec(u2_a, u2_b, u2_c, u2_d);
  const __m256d radius =
      _mm256_sqrt_pd(_mm256_mul_pd(_mm256_set1_pd(-2.0),
                                   Sleef_logd4_u10avx2(u1.v)));
  const __m256d angle = _mm256_mul_pd(_mm256_set1_pd(two_pi), u2.v);
  _mm256_storeu_pd(out_cos, _mm256_mul_pd(radius, Sleef_cosd4_u35avx2(angle)));
  _mm256_storeu_pd(out_sin, _mm256_mul_pd(radius, Sleef_sind4_u35avx2(angle)));
#else
  const std::uint32_t u1_bits[4]{u1_a, u1_b, u1_c, u1_d};
  const std::uint32_t u2_bits[4]{u2_a, u2_b, u2_c, u2_d};
  for (std::size_t lane = 0; lane < 4; ++lane) {
    box_muller_pair(uniform_from_uint32(u1_bits[lane]),
                    uniform_from_uint32(u2_bits[lane]),
                    out_cos[lane], out_sin[lane]);
  }
#endif
}
#endif

class SobolState {
 public:
  void reserve_raw_dimension(std::size_t raw_dimension) {
    validate_sobol_dimension(raw_dimension);
    state_.resize(raw_dimension);
    scramble_.resize(raw_dimension);
  }

  void begin(std::uint64_t seed,
             std::size_t first_path,
             std::size_t path_count,
             std::size_t raw_dimension) {
    validate_sobol_dimension(raw_dimension);
    validate_sobol_path_range(first_path, path_count);
    reserve_raw_dimension(raw_dimension);
    seed_ = seed;
    raw_dimension_ = raw_dimension;
    remaining_ = path_count;
    setup_scramble();
    if (path_count == 0) {
      index_ = 0;
      return;
    }
    index_ = sobol_index_for_path(first_path);
    set_state(index_);
  }

  void consume_one() noexcept {
    --remaining_;
    if (remaining_ != 0) {
      advance_state();
    }
  }

  void consume_four() noexcept {
    consume_four(sobol_advance_bit(index_), sobol_advance_bit(index_ + 1),
                 sobol_advance_bit(index_ + 2), sobol_advance_bit(index_ + 3));
  }

  void consume_four(std::size_t bit0,
                    std::size_t bit1,
                    std::size_t bit2,
                    std::size_t bit3) noexcept {
    const unsigned* const* directions = rng::detail::jk_direction_numbers();
    for (std::size_t dim = 0; dim < raw_dimension_; ++dim) {
      state_[dim] ^= static_cast<std::uint32_t>(
          directions[bit0][dim] ^ directions[bit1][dim] ^
          directions[bit2][dim] ^ directions[bit3][dim]);
    }
    index_ += 4;
    remaining_ -= 4;
  }

  void advance_state() noexcept {
    const unsigned* const* directions = rng::detail::jk_direction_numbers();
    const std::size_t bit = sobol_advance_bit(index_);
    for (std::size_t dim = 0; dim < raw_dimension_; ++dim) {
      state_[dim] ^= static_cast<std::uint32_t>(directions[bit][dim]);
    }
    ++index_;
  }

  void set_state(std::uint32_t index) noexcept {
    const unsigned* const* directions = rng::detail::jk_direction_numbers();
    const std::uint32_t gray = index ^ (index >> 1);
    for (std::size_t dim = 0; dim < raw_dimension_; ++dim) {
      std::uint32_t value = 0;
      std::uint32_t bits_left = gray;
      std::size_t bit = 0;
      while (bits_left != 0) {
        if ((bits_left & 1u) != 0u) {
          value ^= static_cast<std::uint32_t>(directions[bit][dim]);
        }
        bits_left >>= 1;
        ++bit;
      }
      state_[dim] = value;
    }
  }

  void setup_scramble() noexcept {
    for (std::size_t i = 0; i < raw_dimension_; ++i) {
      scramble_[i] = seed_ == 0
                         ? 0u
                         : static_cast<std::uint32_t>(
                               mix_counter(seed_ ^ (0x9E3779B97F4A7C15ull *
                                                    static_cast<std::uint64_t>(i + 1))) >>
                               32);
    }
  }

  std::uint32_t scrambled(std::size_t dim) const noexcept {
    return state_[dim] ^ scramble_[dim];
  }

  void lane4_scrambled(std::size_t dim,
                       std::size_t bit0,
                       std::size_t bit1,
                       std::size_t bit2,
                       std::uint32_t& lane0,
                       std::uint32_t& lane1,
                       std::uint32_t& lane2,
                       std::uint32_t& lane3) const noexcept {
    const unsigned* const* directions = rng::detail::jk_direction_numbers();
    const std::uint32_t s0 = state_[dim];
    const std::uint32_t s1 =
        s0 ^ static_cast<std::uint32_t>(directions[bit0][dim]);
    const std::uint32_t s2 =
        s1 ^ static_cast<std::uint32_t>(directions[bit1][dim]);
    const std::uint32_t s3 =
        s2 ^ static_cast<std::uint32_t>(directions[bit2][dim]);
    lane0 = s0 ^ scramble_[dim];
    lane1 = s1 ^ scramble_[dim];
    lane2 = s2 ^ scramble_[dim];
    lane3 = s3 ^ scramble_[dim];
  }

  std::uint32_t lane_scrambled(std::size_t dim, std::size_t lane) const noexcept {
    const unsigned* const* directions = rng::detail::jk_direction_numbers();
    std::uint32_t value = state_[dim];
    for (std::size_t i = 0; i < lane; ++i) {
      value ^= static_cast<std::uint32_t>(
          directions[sobol_advance_bit(index_ + static_cast<std::uint32_t>(i))][dim]);
    }
    return value ^ scramble_[dim];
  }

  const std::vector<std::uint32_t>& state() const noexcept { return state_; }
  const std::vector<std::uint32_t>& scramble() const noexcept { return scramble_; }
  std::size_t raw_dimension() const noexcept { return raw_dimension_; }
  std::size_t remaining() const noexcept { return remaining_; }
  std::uint32_t index() const noexcept { return index_; }
  std::size_t capacity_bytes() const noexcept {
    return (state_.capacity() + scramble_.capacity()) * sizeof(std::uint32_t);
  }

 private:
  std::vector<std::uint32_t> state_;
  std::vector<std::uint32_t> scramble_;
  std::uint64_t seed_ = 0;
  std::size_t raw_dimension_ = 0;
  std::size_t remaining_ = 0;
  std::uint32_t index_ = 0;
};

}  // namespace detail

class SobolBaselineNormalRng {
 public:
  static constexpr std::size_t max_dimension = rng::detail::sobol_max_dimension;
  static constexpr std::size_t bits = rng::detail::sobol_bits;
  static const char* backend_name() noexcept { return "baseline_acklam"; }

  void reserve_dimension(std::size_t dimension) {
    detail::validate_sobol_dimension(dimension);
    state_.reserve_raw_dimension(dimension);
    path_batch_state_.resize(4 * dimension);
    dimension_ = dimension;
  }

  void begin_path_range(std::uint64_t seed,
                        std::size_t first_path,
                        std::size_t path_count,
                        std::size_t dimension) {
    reserve_dimension(dimension);
    state_.begin(seed, first_path, path_count, dimension);
  }

  void fill_path_normals(std::uint64_t seed,
                         std::size_t path_index,
                         double* out,
                         std::size_t count) {
    begin_path_range(seed, path_index, 1, count);
    transform_state(out);
  }

  void next_path_normals(double* out) {
    if (state_.remaining() == 0) {
      throw std::out_of_range("SobolNormalRng path range exhausted");
    }
    transform_state(out);
    state_.consume_one();
  }

  double current_path_normal(std::size_t dim) const {
    if (state_.remaining() == 0) {
      throw std::out_of_range("SobolNormalRng path range exhausted");
    }
    if (dim >= dimension_) {
      throw std::out_of_range("SobolNormalRng dimension out of range");
    }
#if defined(RATES_AAD_ENABLE_AVX2)
    const std::size_t base = (dim / 4) * 4;
    if (base + 4 <= dimension_) {
      alignas(32) double z[4];
      const std::vector<std::uint32_t>& state = state_.state();
      const std::vector<std::uint32_t>& scramble = state_.scramble();
      detail::store_acklam_batch4(state[base + 0] ^ scramble[base + 0],
                                  state[base + 1] ^ scramble[base + 1],
                                  state[base + 2] ^ scramble[base + 2],
                                  state[base + 3] ^ scramble[base + 3],
                                  z);
      return z[dim - base];
    }
#endif
    return normal_icdf(
        detail::uniform_from_uint32(state_.scrambled(dim)));
  }

  void advance_path() {
    if (state_.remaining() == 0) {
      throw std::out_of_range("SobolNormalRng path range exhausted");
    }
    state_.consume_one();
  }

  void next_4_path_normals_dim_major(double* out_dimension_major) {
    next_4_path_normals_step_major(out_dimension_major);
  }

  void next_4_path_normals_step_major(double* out_step_major) {
    if (state_.remaining() < 4) {
      throw std::out_of_range("SobolNormalRng path range has fewer than 4 paths remaining");
    }

    for (std::size_t lane = 0; lane < 4; ++lane) {
      const std::vector<std::uint32_t>& state = state_.state();
      for (std::size_t dim = 0; dim < dimension_; ++dim) {
        path_batch_state_[dim * 4 + lane] = state[dim];
      }
      state_.consume_one();
    }

    const std::vector<std::uint32_t>& scramble = state_.scramble();
    for (std::size_t dim = 0; dim < dimension_; ++dim) {
#if defined(RATES_AAD_ENABLE_AVX2)
      detail::store_acklam_batch4(
          path_batch_state_[dim * 4 + 0] ^ scramble[dim],
          path_batch_state_[dim * 4 + 1] ^ scramble[dim],
          path_batch_state_[dim * 4 + 2] ^ scramble[dim],
          path_batch_state_[dim * 4 + 3] ^ scramble[dim],
          out_step_major + dim * 4);
#else
      out_step_major[dim * 4 + 0] =
          normal_icdf(detail::uniform_from_uint32(path_batch_state_[dim * 4 + 0] ^ scramble[dim]));
      out_step_major[dim * 4 + 1] =
          normal_icdf(detail::uniform_from_uint32(path_batch_state_[dim * 4 + 1] ^ scramble[dim]));
      out_step_major[dim * 4 + 2] =
          normal_icdf(detail::uniform_from_uint32(path_batch_state_[dim * 4 + 2] ^ scramble[dim]));
      out_step_major[dim * 4 + 3] =
          normal_icdf(detail::uniform_from_uint32(path_batch_state_[dim * 4 + 3] ^ scramble[dim]));
#endif
    }
  }

  std::size_t capacity_bytes() const noexcept {
    return state_.capacity_bytes() +
           path_batch_state_.capacity() * sizeof(std::uint32_t);
  }

 private:
  void transform_state(double* out) const noexcept {
    const std::vector<std::uint32_t>& state = state_.state();
    const std::vector<std::uint32_t>& scramble = state_.scramble();
#if defined(RATES_AAD_ENABLE_AVX2)
    std::size_t dim = 0;
    for (; dim + 4 <= dimension_; dim += 4) {
      detail::store_acklam_batch4(state[dim + 0] ^ scramble[dim + 0],
                                  state[dim + 1] ^ scramble[dim + 1],
                                  state[dim + 2] ^ scramble[dim + 2],
                                  state[dim + 3] ^ scramble[dim + 3],
                                  out + dim);
    }
    for (; dim < dimension_; ++dim) {
      out[dim] = normal_icdf(detail::uniform_from_uint32(state[dim] ^ scramble[dim]));
    }
#else
    for (std::size_t dim = 0; dim < dimension_; ++dim) {
      out[dim] = normal_icdf(detail::uniform_from_uint32(state[dim] ^ scramble[dim]));
    }
#endif
  }

  detail::SobolState state_;
  std::vector<std::uint32_t> path_batch_state_;
  std::size_t dimension_ = 0;
};

class SobolNormalGenerator {
 public:
  static constexpr std::size_t max_dimension = rng::detail::sobol_max_dimension;
  static constexpr std::size_t bits = rng::detail::sobol_bits;
  static const char* backend_name() noexcept { return "direct_vec_acklam_avx2"; }

  void reserve_dimension(std::size_t dimension) {
    detail::validate_sobol_dimension(dimension);
    state_.reserve_raw_dimension(dimension);
    dimension_ = dimension;
  }

  void begin_path_range(std::uint64_t seed,
                        std::size_t first_path,
                        std::size_t path_count,
                        std::size_t dimension) {
    reserve_dimension(dimension);
    state_.begin(seed, first_path, path_count, dimension);
  }

  void fill_path_normals(std::uint64_t seed,
                         std::size_t path_index,
                         double* out,
                         std::size_t count) {
    begin_path_range(seed, path_index, 1, count);
    transform_state(out);
  }

  void next_path_normals(double* out) {
    if (state_.remaining() == 0) {
      throw std::out_of_range("SobolNormalRng path range exhausted");
    }
    transform_state(out);
    state_.consume_one();
  }

  double current_path_normal(std::size_t dim) const {
    if (state_.remaining() == 0) {
      throw std::out_of_range("SobolNormalRng path range exhausted");
    }
    if (dim >= dimension_) {
      throw std::out_of_range("SobolNormalRng dimension out of range");
    }
#if defined(RATES_AAD_ENABLE_AVX2)
    const std::size_t base = (dim / 4) * 4;
    if (base + 4 <= dimension_) {
      alignas(32) double z[4];
      const std::vector<std::uint32_t>& state = state_.state();
      const std::vector<std::uint32_t>& scramble = state_.scramble();
      detail::store_acklam_batch4(state[base + 0] ^ scramble[base + 0],
                                  state[base + 1] ^ scramble[base + 1],
                                  state[base + 2] ^ scramble[base + 2],
                                  state[base + 3] ^ scramble[base + 3],
                                  z);
      return z[dim - base];
    }
#endif
    return normal_icdf(
        detail::uniform_from_uint32(state_.scrambled(dim)));
  }

  void advance_path() {
    if (state_.remaining() == 0) {
      throw std::out_of_range("SobolNormalRng path range exhausted");
    }
    state_.consume_one();
  }

  void next_4_path_normals_dim_major(double* out_dimension_major) {
    next_4_path_normals_step_major(out_dimension_major);
  }

#if defined(RATES_AAD_ENABLE_AVX2)
  util::simd::Vec4d current_4_path_normal(std::size_t dim) const {
    if (state_.remaining() < 4) {
      throw std::out_of_range("SobolNormalRng path range has fewer than 4 paths remaining");
    }
    if (dim >= dimension_) {
      throw std::out_of_range("SobolNormalRng dimension out of range");
    }
    const std::size_t bit0 = detail::sobol_advance_bit(state_.index());
    const std::size_t bit1 = detail::sobol_advance_bit(state_.index() + 1);
    const std::size_t bit2 = detail::sobol_advance_bit(state_.index() + 2);
    std::uint32_t lane0 = 0;
    std::uint32_t lane1 = 0;
    std::uint32_t lane2 = 0;
    std::uint32_t lane3 = 0;
    state_.lane4_scrambled(dim, bit0, bit1, bit2, lane0, lane1, lane2, lane3);
    return normal_icdf4_vec(detail::u32_midpoint_vec(lane0, lane1, lane2,
                                                     lane3));
  }

  void advance_4_paths() {
    if (state_.remaining() < 4) {
      throw std::out_of_range("SobolNormalRng path range has fewer than 4 paths remaining");
    }
    const std::size_t bit0 = detail::sobol_advance_bit(state_.index());
    const std::size_t bit1 = detail::sobol_advance_bit(state_.index() + 1);
    const std::size_t bit2 = detail::sobol_advance_bit(state_.index() + 2);
    const std::size_t bit3 = detail::sobol_advance_bit(state_.index() + 3);
    state_.consume_four(bit0, bit1, bit2, bit3);
  }
#endif

#if defined(RATES_AAD_ENABLE_AVX512)
  util::simd::Vec8d current_8_path_normal(std::size_t dim) const {
    if (state_.remaining() < 8) {
      throw std::out_of_range("SobolNormalRng path range has fewer than 8 paths remaining");
    }
    if (dim >= dimension_) {
      throw std::out_of_range("SobolNormalRng dimension out of range");
    }
    alignas(64) double lanes[8];
    for (std::size_t lane = 0; lane < 8; ++lane) {
      lanes[lane] = normal_icdf(detail::uniform_from_uint32(
          state_.lane_scrambled(dim, lane)));
    }
    return util::simd::Vec8d::loadu(lanes);
  }

  void advance_8_paths() {
    if (state_.remaining() < 8) {
      throw std::out_of_range("SobolNormalRng path range has fewer than 8 paths remaining");
    }
    state_.consume_four();
    state_.consume_four();
  }
#endif

  void next_4_path_normals_step_major(double* out_step_major) {
    if (state_.remaining() < 4) {
      throw std::out_of_range("SobolNormalRng path range has fewer than 4 paths remaining");
    }

    const std::size_t bit0 = detail::sobol_advance_bit(state_.index());
    const std::size_t bit1 = detail::sobol_advance_bit(state_.index() + 1);
    const std::size_t bit2 = detail::sobol_advance_bit(state_.index() + 2);
    const std::size_t bit3 = detail::sobol_advance_bit(state_.index() + 3);
    for (std::size_t dim = 0; dim < dimension_; ++dim) {
      std::uint32_t lane0 = 0;
      std::uint32_t lane1 = 0;
      std::uint32_t lane2 = 0;
      std::uint32_t lane3 = 0;
      state_.lane4_scrambled(dim, bit0, bit1, bit2, lane0, lane1, lane2, lane3);
#if defined(RATES_AAD_ENABLE_AVX2)
      detail::store_acklam_batch4(lane0, lane1, lane2, lane3,
                                  out_step_major + dim * 4);
#else
      out_step_major[dim * 4 + 0] = normal_icdf(detail::uniform_from_uint32(lane0));
      out_step_major[dim * 4 + 1] = normal_icdf(detail::uniform_from_uint32(lane1));
      out_step_major[dim * 4 + 2] = normal_icdf(detail::uniform_from_uint32(lane2));
      out_step_major[dim * 4 + 3] = normal_icdf(detail::uniform_from_uint32(lane3));
#endif
    }
    state_.consume_four(bit0, bit1, bit2, bit3);
  }

  std::size_t capacity_bytes() const noexcept { return state_.capacity_bytes(); }

 private:
  void transform_state(double* out) const noexcept {
    const std::vector<std::uint32_t>& state = state_.state();
    const std::vector<std::uint32_t>& scramble = state_.scramble();
#if defined(RATES_AAD_ENABLE_AVX2)
    std::size_t dim = 0;
    for (; dim + 4 <= dimension_; dim += 4) {
      detail::store_acklam_batch4(state[dim + 0] ^ scramble[dim + 0],
                                  state[dim + 1] ^ scramble[dim + 1],
                                  state[dim + 2] ^ scramble[dim + 2],
                                  state[dim + 3] ^ scramble[dim + 3],
                                  out + dim);
    }
    for (; dim < dimension_; ++dim) {
      out[dim] = normal_icdf(detail::uniform_from_uint32(state[dim] ^ scramble[dim]));
    }
#else
    for (std::size_t dim = 0; dim < dimension_; ++dim) {
      out[dim] = normal_icdf(detail::uniform_from_uint32(state[dim] ^ scramble[dim]));
    }
#endif
  }

  detail::SobolState state_;
  std::size_t dimension_ = 0;
};

class SobolBoxMullerNormalRng {
 public:
  static constexpr std::size_t max_dimension = rng::detail::sobol_max_dimension;
  static constexpr std::size_t bits = rng::detail::sobol_bits;
  static const char* backend_name() noexcept {
#if defined(RATES_AAD_ENABLE_SLEEF) && defined(RATES_AAD_ENABLE_AVX2)
    return "box_muller_sleef_avx2";
#else
    return "box_muller_scalar";
#endif
  }

  void reserve_dimension(std::size_t dimension) {
    detail::validate_sobol_dimension(raw_dimension_for(dimension));
    state_.reserve_raw_dimension(raw_dimension_for(dimension));
    dimension_ = dimension;
  }

  void begin_path_range(std::uint64_t seed,
                        std::size_t first_path,
                        std::size_t path_count,
                        std::size_t dimension) {
    reserve_dimension(dimension);
    state_.begin(seed, first_path, path_count, raw_dimension_for(dimension));
  }

  void fill_path_normals(std::uint64_t seed,
                         std::size_t path_index,
                         double* out,
                         std::size_t count) {
    begin_path_range(seed, path_index, 1, count);
    transform_state(out);
  }

  void next_path_normals(double* out) {
    if (state_.remaining() == 0) {
      throw std::out_of_range("SobolNormalRng path range exhausted");
    }
    transform_state(out);
    state_.consume_one();
  }

  void next_4_path_normals_dim_major(double* out_dimension_major) {
    next_4_path_normals_step_major(out_dimension_major);
  }

  void next_4_path_normals_step_major(double* out_step_major) {
    if (state_.remaining() < 4) {
      throw std::out_of_range("SobolNormalRng path range has fewer than 4 paths remaining");
    }

    const std::size_t bit0 = detail::sobol_advance_bit(state_.index());
    const std::size_t bit1 = detail::sobol_advance_bit(state_.index() + 1);
    const std::size_t bit2 = detail::sobol_advance_bit(state_.index() + 2);
    const std::size_t bit3 = detail::sobol_advance_bit(state_.index() + 3);
    std::size_t dim = 0;
    for (; dim + 1 < dimension_; dim += 2) {
      std::uint32_t u1_0 = 0;
      std::uint32_t u1_1 = 0;
      std::uint32_t u1_2 = 0;
      std::uint32_t u1_3 = 0;
      std::uint32_t u2_0 = 0;
      std::uint32_t u2_1 = 0;
      std::uint32_t u2_2 = 0;
      std::uint32_t u2_3 = 0;
      state_.lane4_scrambled(dim, bit0, bit1, bit2, u1_0, u1_1, u1_2, u1_3);
      state_.lane4_scrambled(dim + 1, bit0, bit1, bit2, u2_0, u2_1, u2_2, u2_3);
#if defined(RATES_AAD_ENABLE_AVX2)
      detail::store_box_muller_batch4(
          u1_0, u1_1, u1_2, u1_3, u2_0, u2_1, u2_2, u2_3,
          out_step_major + dim * 4, out_step_major + (dim + 1) * 4);
#else
      const std::uint32_t u1_bits[4]{u1_0, u1_1, u1_2, u1_3};
      const std::uint32_t u2_bits[4]{u2_0, u2_1, u2_2, u2_3};
      for (std::size_t lane = 0; lane < 4; ++lane) {
        detail::box_muller_pair(detail::uniform_from_uint32(u1_bits[lane]),
                                detail::uniform_from_uint32(u2_bits[lane]),
                                out_step_major[dim * 4 + lane],
                                out_step_major[(dim + 1) * 4 + lane]);
      }
#endif
    }
    if (dim < dimension_) {
      alignas(32) double discard[4];
      std::uint32_t u1_0 = 0;
      std::uint32_t u1_1 = 0;
      std::uint32_t u1_2 = 0;
      std::uint32_t u1_3 = 0;
      std::uint32_t u2_0 = 0;
      std::uint32_t u2_1 = 0;
      std::uint32_t u2_2 = 0;
      std::uint32_t u2_3 = 0;
      state_.lane4_scrambled(dim, bit0, bit1, bit2, u1_0, u1_1, u1_2, u1_3);
      state_.lane4_scrambled(dim + 1, bit0, bit1, bit2, u2_0, u2_1, u2_2, u2_3);
#if defined(RATES_AAD_ENABLE_AVX2)
      detail::store_box_muller_batch4(
          u1_0, u1_1, u1_2, u1_3, u2_0, u2_1, u2_2, u2_3,
          out_step_major + dim * 4, discard);
#else
      const std::uint32_t u1_bits[4]{u1_0, u1_1, u1_2, u1_3};
      const std::uint32_t u2_bits[4]{u2_0, u2_1, u2_2, u2_3};
      for (std::size_t lane = 0; lane < 4; ++lane) {
        double z1 = 0.0;
        detail::box_muller_pair(detail::uniform_from_uint32(u1_bits[lane]),
                                detail::uniform_from_uint32(u2_bits[lane]),
                                out_step_major[dim * 4 + lane], z1);
      }
#endif
    }
    state_.consume_four(bit0, bit1, bit2, bit3);
  }

  std::size_t capacity_bytes() const noexcept { return state_.capacity_bytes(); }

 private:
  static std::size_t raw_dimension_for(std::size_t dimension) noexcept {
    return dimension + (dimension & 1u);
  }

  void transform_state(double* out) const noexcept {
    const std::vector<std::uint32_t>& state = state_.state();
    const std::vector<std::uint32_t>& scramble = state_.scramble();
    std::size_t dim = 0;
    for (; dim + 1 < dimension_; dim += 2) {
      detail::box_muller_pair(
          detail::uniform_from_uint32(state[dim] ^ scramble[dim]),
          detail::uniform_from_uint32(state[dim + 1] ^ scramble[dim + 1]),
          out[dim], out[dim + 1]);
    }
    if (dim < dimension_) {
      double unused = 0.0;
      detail::box_muller_pair(
          detail::uniform_from_uint32(state[dim] ^ scramble[dim]),
          detail::uniform_from_uint32(state[dim + 1] ^ scramble[dim + 1]),
          out[dim], unused);
    }
  }

  detail::SobolState state_;
  std::size_t dimension_ = 0;
};

using SobolNormalRng = SobolNormalGenerator;

}  // namespace rng

namespace mc {

using SobolState = rng::detail::SobolState;
using SobolBaselineNormalRng = rng::SobolBaselineNormalRng;
using SobolNormalRng = rng::SobolNormalGenerator;
using SobolBoxMullerNormalRng = rng::SobolBoxMullerNormalRng;

}  // namespace mc


