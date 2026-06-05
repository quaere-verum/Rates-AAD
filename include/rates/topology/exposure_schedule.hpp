#pragma once

#include <cstdint>

namespace rates {

struct ExposureEvent {
  std::uint32_t netting_set_id = 0;
  std::uint32_t event_step = 0;
  std::uint32_t event_index = 0;
};

}  // namespace rates
