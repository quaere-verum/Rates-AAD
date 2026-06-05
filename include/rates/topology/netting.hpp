#pragma once

#include <cstdint>

namespace rates {

enum class ProductType : std::uint8_t {
  FixedFloatSwap = 0,
  EuropeanSwaption = 1,
};

struct ProductDefinition {
  std::uint32_t product_id = 0;
  std::uint32_t netting_set_id = 0;
  ProductType type = ProductType::FixedFloatSwap;
  std::uint32_t first_cashflow = 0;
  std::uint32_t cashflow_count = 0;
  std::uint32_t maturity_step = 0;
  double value_offset = 0.0;
};

struct NettingSetDefinition {
  std::uint32_t netting_set_id = 0;
  std::uint32_t first_product = 0;
  std::uint32_t product_count = 0;
};

}  // namespace rates
