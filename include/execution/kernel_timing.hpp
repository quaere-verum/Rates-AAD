#pragma once

#include <cstddef>

#if defined(RATES_AAD_ENABLE_BENCH_TIMING_SPLITS)
#include "util/timer.hpp"
#endif

namespace execution {

struct KernelTimingStats {
  double rng_fill_seconds = 0.0;
  double forward_seconds = 0.0;
  double discount_factor_seconds = 0.0;
  double exposure_seconds = 0.0;
  double reverse_seconds = 0.0;
  double accumulate_seconds = 0.0;
  double merge_seconds = 0.0;
  std::size_t paths = 0;

  void reset() noexcept {
    rng_fill_seconds = 0.0;
    forward_seconds = 0.0;
    discount_factor_seconds = 0.0;
    exposure_seconds = 0.0;
    reverse_seconds = 0.0;
    accumulate_seconds = 0.0;
    merge_seconds = 0.0;
    paths = 0;
  }

  void merge(const KernelTimingStats& other) noexcept {
    rng_fill_seconds += other.rng_fill_seconds;
    forward_seconds += other.forward_seconds;
    discount_factor_seconds += other.discount_factor_seconds;
    exposure_seconds += other.exposure_seconds;
    reverse_seconds += other.reverse_seconds;
    accumulate_seconds += other.accumulate_seconds;
    merge_seconds += other.merge_seconds;
    paths += other.paths;
  }
};

enum class KernelTimingBucket {
  RngFill,
  Forward,
  DiscountFactor,
  Exposure,
  Reverse,
  Accumulate,
};

#if defined(RATES_AAD_ENABLE_BENCH_TIMING_SPLITS)

inline thread_local KernelTimingStats* current_kernel_timing = nullptr;

inline void add_current_timing(KernelTimingBucket bucket,
                               double seconds) noexcept {
  KernelTimingStats* const stats = current_kernel_timing;
  if (stats == nullptr) {
    return;
  }
  switch (bucket) {
    case KernelTimingBucket::RngFill:
      stats->rng_fill_seconds += seconds;
      break;
    case KernelTimingBucket::Forward:
      stats->forward_seconds += seconds;
      break;
    case KernelTimingBucket::DiscountFactor:
      stats->discount_factor_seconds += seconds;
      break;
    case KernelTimingBucket::Exposure:
      stats->exposure_seconds += seconds;
      break;
    case KernelTimingBucket::Reverse:
      stats->reverse_seconds += seconds;
      break;
    case KernelTimingBucket::Accumulate:
      stats->accumulate_seconds += seconds;
      break;
  }
}

inline void add_current_paths(std::size_t paths) noexcept {
  KernelTimingStats* const stats = current_kernel_timing;
  if (stats != nullptr) {
    stats->paths += paths;
  }
}

class KernelTimingContext {
 public:
  explicit KernelTimingContext(KernelTimingStats* stats) noexcept
      : previous_(current_kernel_timing) {
    current_kernel_timing = stats;
  }

  KernelTimingContext(const KernelTimingContext&) = delete;
  KernelTimingContext& operator=(const KernelTimingContext&) = delete;

  ~KernelTimingContext() { current_kernel_timing = previous_; }

 private:
  KernelTimingStats* previous_ = nullptr;
};

class CurrentKernelTimingScope {
 public:
  explicit CurrentKernelTimingScope(KernelTimingBucket bucket) noexcept
      : bucket_(bucket), active_(current_kernel_timing != nullptr) {}

  CurrentKernelTimingScope(const CurrentKernelTimingScope&) = delete;
  CurrentKernelTimingScope& operator=(const CurrentKernelTimingScope&) = delete;

  ~CurrentKernelTimingScope() {
    if (active_) {
      add_current_timing(bucket_, timer_.elapsed_seconds());
    }
  }

 private:
  KernelTimingBucket bucket_;
  bool active_ = false;
  util::Timer timer_;
};

class KernelTimingScope {
 public:
  explicit KernelTimingScope(double& target_seconds) noexcept
      : target_seconds_(&target_seconds) {}

  KernelTimingScope(const KernelTimingScope&) = delete;
  KernelTimingScope& operator=(const KernelTimingScope&) = delete;

  ~KernelTimingScope() { *target_seconds_ += timer_.elapsed_seconds(); }

 private:
  double* target_seconds_ = nullptr;
  util::Timer timer_;
};

#else

inline void add_current_paths(std::size_t) noexcept {}

class KernelTimingContext {
 public:
  explicit KernelTimingContext(KernelTimingStats*) noexcept {}
};

class CurrentKernelTimingScope {
 public:
  explicit CurrentKernelTimingScope(KernelTimingBucket) noexcept {}
};

class KernelTimingScope {
 public:
  explicit KernelTimingScope(double&) noexcept {}
};

#endif

}  // namespace execution

namespace mc {

using KernelTimingStats = execution::KernelTimingStats;
using KernelTimingBucket = execution::KernelTimingBucket;
using KernelTimingContext = execution::KernelTimingContext;
using CurrentKernelTimingScope = execution::CurrentKernelTimingScope;
using KernelTimingScope = execution::KernelTimingScope;
using execution::add_current_paths;

}  // namespace mc
