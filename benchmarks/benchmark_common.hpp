#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

#include "execution/kernel_timing.hpp"
#include "util/timer.hpp"

inline void print_build_metadata(const char* benchmark_name) {
  std::cout << "benchmark=" << benchmark_name << '\n';
#if defined(_MSC_VER)
  std::cout << "compiler=MSVC " << _MSC_VER << '\n';
#elif defined(__clang__)
  std::cout << "compiler=Clang " << __clang_version__ << '\n';
#elif defined(__GNUC__)
  std::cout << "compiler=GCC " << __VERSION__ << '\n';
#else
  std::cout << "compiler=unknown\n";
#endif
#if defined(NDEBUG)
  std::cout << "build_type=Release_or_RelWithDebInfo\n";
#else
  std::cout << "build_type=Debug\n";
#endif
#if defined(RATES_AAD_ENABLE_BENCH_TIMING_SPLITS)
  std::cout << "timing_splits=enabled\n";
#else
  std::cout << "timing_splits=disabled\n";
#endif
}

template <class Callable>
double time_call(Callable&& callable) {
  std::atomic_signal_fence(std::memory_order_seq_cst);
  util::Timer timer;
  callable();
  std::atomic_signal_fence(std::memory_order_seq_cst);
  const double seconds = timer.elapsed_seconds();
  std::atomic_signal_fence(std::memory_order_seq_cst);
  return seconds;
}

inline double max_abs_diff(const std::vector<double>& lhs, const std::vector<double>& rhs) {
  const std::size_t n = std::min(lhs.size(), rhs.size());
  double diff = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    diff = std::max(diff, std::abs(lhs[i] - rhs[i]));
  }
  return diff;
}

inline void print_kernel_timing_split_rows(const char* case_name,
                                           const char* method,
                                           const mc::KernelTimingStats& stats) {
#if defined(RATES_AAD_ENABLE_BENCH_TIMING_SPLITS)
  const double paths = static_cast<double>(stats.paths);
  const auto row = [&](const char* component, double seconds) {
    const double ns_per_path = paths == 0.0 ? 0.0 : 1.0e9 * seconds / paths;
    std::cout << case_name << ',' << method << ',' << component << ','
              << stats.paths << ',' << seconds << ',' << ns_per_path << '\n';
  };
  row("rng_fill", stats.rng_fill_seconds);
  row("forward_path_build", stats.forward_seconds);
  row("discount_factor", stats.discount_factor_seconds);
  row("exposure", stats.exposure_seconds);
  row("reverse_pass", stats.reverse_seconds);
  row("accumulate", stats.accumulate_seconds);
  row("accumulator_merge", stats.merge_seconds);
#else
  (void)case_name;
  (void)method;
  (void)stats;
#endif
}
