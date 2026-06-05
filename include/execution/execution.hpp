#pragma once

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

#include "execution/aggregator.hpp"

namespace execution {

struct PathRange {
  std::size_t begin = 0;
  std::size_t count = 0;
};

struct alignas(64) PaddedAccumulator {
  explicit PaddedAccumulator(std::size_t gradients = 0) : accumulator(gradients) {}
  MonteCarloAccumulator accumulator;
};

inline std::size_t logical_thread_count() noexcept {
  const std::size_t threads = std::thread::hardware_concurrency();
  return threads == 0 ? 1 : threads;
}

inline std::size_t estimated_physical_thread_count() noexcept {
  return std::max<std::size_t>(1, logical_thread_count() / 2);
}

inline std::size_t default_thread_count() noexcept {
  return logical_thread_count();
}

inline std::size_t resolve_thread_count(std::size_t requested_threads,
                                        std::size_t paths) {
  if (paths == 0) {
    return 1;
  }
  std::size_t threads = requested_threads;
  if (threads == 0) {
    threads = default_thread_count();
  }
  return std::max<std::size_t>(1, std::min(threads, paths));
}

inline std::size_t resolve_worker_count(std::size_t requested_threads) {
  std::size_t threads = requested_threads;
  if (threads == 0) {
    threads = default_thread_count();
  }
  return std::max<std::size_t>(1, threads);
}

inline std::size_t range_begin(std::size_t paths,
                               std::size_t thread_index,
                               std::size_t threads) {
  const std::size_t base = paths / threads;
  const std::size_t extra = paths % threads;
  return thread_index * base + std::min(thread_index, extra);
}

inline std::size_t range_size(std::size_t paths,
                              std::size_t thread_index,
                              std::size_t threads) {
  const std::size_t base = paths / threads;
  const std::size_t extra = paths % threads;
  return base + (thread_index < extra ? 1 : 0);
}

inline PathRange range_for_worker(std::size_t paths,
                                  std::size_t worker_index,
                                  std::size_t workers) {
  return PathRange{range_begin(paths, worker_index, workers),
                   range_size(paths, worker_index, workers)};
}

class PersistentWorkerGroup {
 public:
  explicit PersistentWorkerGroup(std::size_t requested_threads)
      : thread_count_(resolve_worker_count(requested_threads)) {}

  PersistentWorkerGroup(const PersistentWorkerGroup&) = delete;
  PersistentWorkerGroup& operator=(const PersistentWorkerGroup&) = delete;

  ~PersistentWorkerGroup() { stop(); }

  std::size_t thread_count() const noexcept { return thread_count_; }

  std::vector<std::thread::id> worker_ids() const {
    std::vector<std::thread::id> ids;
    ids.reserve(workers_.size());
    for (const std::thread& worker : workers_) {
      ids.push_back(worker.get_id());
    }
    return ids;
  }

  template <class WorkerFn>
  void start(WorkerFn worker_fn) {
    workers_.reserve(thread_count_);
    for (std::size_t i = 0; i < thread_count_; ++i) {
      workers_.emplace_back([this, i, worker_fn] { worker_loop(i, worker_fn); });
    }
  }

  void run() {
    {
      std::lock_guard<std::mutex> lock(exception_mutex_);
      exception_ = nullptr;
    }
    {
      std::lock_guard<std::mutex> lock(mutex_);
      completed_.store(0, std::memory_order_relaxed);
      ++generation_;
    }
    cv_task_.notify_all();

    {
      std::unique_lock<std::mutex> lock(done_mutex_);
      cv_done_.wait(lock, [this] {
        return completed_.load(std::memory_order_acquire) == thread_count_;
      });
    }
    {
      std::lock_guard<std::mutex> lock(exception_mutex_);
      if (exception_) {
        std::rethrow_exception(exception_);
      }
    }
  }

 private:
  void stop() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stop_ = true;
      ++generation_;
    }
    cv_task_.notify_all();
    for (std::thread& worker : workers_) {
      if (worker.joinable()) {
        worker.join();
      }
    }
  }

  template <class WorkerFn>
  void worker_loop(std::size_t worker_index, WorkerFn worker_fn) {
    std::size_t seen_generation = 0;
    for (;;) {
      {
        std::unique_lock<std::mutex> lock(mutex_);
        cv_task_.wait(lock, [this, &seen_generation] {
          return generation_ != seen_generation;
        });
        seen_generation = generation_;
        if (stop_) {
          return;
        }
      }

      try {
        worker_fn(worker_index);
      } catch (...) {
        std::lock_guard<std::mutex> lock(exception_mutex_);
        if (!exception_) {
          exception_ = std::current_exception();
        }
      }

      const std::size_t done =
          completed_.fetch_add(1, std::memory_order_acq_rel) + 1;
      if (done == thread_count_) {
        cv_done_.notify_one();
      }
    }
  }

  std::size_t thread_count_ = 1;
  std::vector<std::thread> workers_;
  std::mutex mutex_;
  std::condition_variable cv_task_;
  std::mutex done_mutex_;
  std::condition_variable cv_done_;
  std::mutex exception_mutex_;
  std::size_t generation_ = 0;
  std::atomic<std::size_t> completed_{0};
  std::exception_ptr exception_;
  bool stop_ = false;
};

}  // namespace execution

namespace mc {

using PathRange = execution::PathRange;
using PaddedAccumulator = execution::PaddedAccumulator;
using PersistentWorkerGroup = execution::PersistentWorkerGroup;
using execution::default_thread_count;
using execution::estimated_physical_thread_count;
using execution::logical_thread_count;
using execution::range_begin;
using execution::range_for_worker;
using execution::range_size;
using execution::resolve_thread_count;
using execution::resolve_worker_count;

}  // namespace mc
