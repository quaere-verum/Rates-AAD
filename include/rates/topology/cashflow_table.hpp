#pragma once

#include <cstdint>

namespace rates {

struct CashflowEvent {
  std::uint32_t product_id = 0;
  std::uint32_t netting_set_id = 0;
  std::uint32_t event_step = 0;
  double amount = 0.0;
  std::uint32_t event_index = 0;
};

struct ExerciseEvent {
  std::uint32_t product_id = 0;
  std::uint32_t netting_set_id = 0;
  std::uint32_t event_step = 0;
  std::uint32_t first_underlying_cashflow = 0;
  std::uint32_t underlying_cashflow_count = 0;
  std::uint32_t policy_offset = 0;
  std::uint32_t policy_size = 0;
};

}  // namespace rates
