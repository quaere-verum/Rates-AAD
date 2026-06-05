#pragma once

#include <cstdint>

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <intrin.h>
#endif

namespace util {

struct CpuFeatures {
  bool avx2 = false;
  bool avx512f = false;
  bool avx512dq = false;
  bool avx512bw = false;
  bool avx512vl = false;
  bool os_avx_state = false;
  bool os_zmm_state = false;

  bool supports_avx2() const noexcept { return avx2 && os_avx_state; }
  bool supports_avx512_minimum() const noexcept {
    return avx512f && os_zmm_state;
  }
  bool supports_avx512_full() const noexcept {
    return avx512f && avx512dq && avx512bw && avx512vl && os_zmm_state;
  }
};

inline CpuFeatures detect_cpu_features() noexcept {
  CpuFeatures features;

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
  int regs[4]{};
  __cpuidex(regs, 0, 0);
  const int max_leaf = regs[0];

  __cpuidex(regs, 1, 0);
  const bool osxsave = (regs[2] & (1 << 27)) != 0;
  const std::uint64_t xcr0 = osxsave ? _xgetbv(0) : 0;
  features.os_avx_state = (xcr0 & 0x6) == 0x6;
  features.os_zmm_state = (xcr0 & 0xE6) == 0xE6;

  if (max_leaf >= 7) {
    __cpuidex(regs, 7, 0);
    features.avx2 = (regs[1] & (1 << 5)) != 0;
    features.avx512f = (regs[1] & (1 << 16)) != 0;
    features.avx512dq = (regs[1] & (1 << 17)) != 0;
    features.avx512bw = (regs[1] & (1 << 30)) != 0;
    features.avx512vl = (regs[1] & (1u << 31)) != 0;
  }
#elif defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
  features.avx2 = __builtin_cpu_supports("avx2");
  features.avx512f = __builtin_cpu_supports("avx512f");
  features.avx512dq = __builtin_cpu_supports("avx512dq");
  features.avx512bw = __builtin_cpu_supports("avx512bw");
  features.avx512vl = __builtin_cpu_supports("avx512vl");
  features.os_avx_state = features.avx2 || features.avx512f;
  features.os_zmm_state = features.avx512f;
#endif

  return features;
}

}  // namespace util
