#pragma once

#include <cstddef>
#include <cstdint>

namespace execution {

struct MonteCarloRunConfig {
  std::size_t paths = 10000;
  std::uint64_t seed = 42;
  std::size_t active_inputs = 0;
  std::size_t tape_reserve_nodes = 512;
};

using McRunConfig = MonteCarloRunConfig;

}  // namespace execution

namespace mc {

using McRunConfig = execution::MonteCarloRunConfig;

}  // namespace mc
