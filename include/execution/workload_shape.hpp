#pragma once

#include <cstddef>

namespace execution {

struct WorkloadShape {
  std::size_t path_steps = 0;
  std::size_t outputs = 0;
  std::size_t active_inputs = 0;
  std::size_t passive_inputs = 0;
  std::size_t tape_nodes = 0;
};

}  // namespace execution

namespace mc {

using WorkloadShape = execution::WorkloadShape;

}  // namespace mc
