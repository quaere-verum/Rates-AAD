#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace rates {

struct EventGrid {
  std::vector<double> times;
  std::vector<std::uint32_t> step_index;
  std::vector<std::uint32_t> first_event_at_step;
  std::vector<std::uint32_t> event_count_at_step;

  std::size_t steps = 0;
  double dt = 0.0;
};

namespace detail {

inline std::uint32_t checked_u32(std::size_t value, const char* what) {
  if (value >
      static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max())) {
    throw std::invalid_argument(what);
  }
  return static_cast<std::uint32_t>(value);
}

inline void validate_time_grid(double dt, std::size_t steps) {
  if (!(dt > 0.0) || steps == 0 || !std::isfinite(dt)) {
    throw std::invalid_argument(
        "event grid requires positive dt and non-zero steps");
  }
  checked_u32(steps, "event grid step count exceeds uint32 range");
}

}  // namespace detail

inline std::uint32_t step_for_time(double t, double dt, std::size_t steps) {
  detail::validate_time_grid(dt, steps);
  if (!(t >= 0.0) || !std::isfinite(t)) {
    throw std::invalid_argument("event time must be finite and non-negative");
  }

  std::size_t step = static_cast<std::size_t>(std::ceil(t / dt - 1.0e-12));
  if (step == 0) {
    step = 1;
  }
  return detail::checked_u32(std::min(step - 1, steps - 1),
                             "event step exceeds uint32 range");
}

inline EventGrid make_event_grid(std::vector<double> event_times,
                                 double dt,
                                 std::size_t steps) {
  detail::validate_time_grid(dt, steps);

  for (double t : event_times) {
    if (!(t >= 0.0) || !std::isfinite(t)) {
      throw std::invalid_argument("event times must be finite and non-negative");
    }
  }
  std::stable_sort(event_times.begin(), event_times.end());

  EventGrid grid;
  grid.times = std::move(event_times);
  grid.steps = steps;
  grid.dt = dt;
  grid.step_index.resize(grid.times.size());
  grid.first_event_at_step.assign(steps, 0);
  grid.event_count_at_step.assign(steps, 0);

  for (std::size_t event = 0; event < grid.times.size(); ++event) {
    const std::uint32_t step = step_for_time(grid.times[event], dt, steps);
    grid.step_index[event] = step;
    ++grid.event_count_at_step[step];
  }

  std::uint32_t first = 0;
  for (std::size_t step = 0; step < steps; ++step) {
    grid.first_event_at_step[step] = first;
    first += grid.event_count_at_step[step];
  }
  return grid;
}

}  // namespace rates
