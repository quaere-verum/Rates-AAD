#pragma once

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace rates {

struct SwaptionVolQuote {
  double expiry = 0.0;
  double tenor = 0.0;
  double normal_vol = 0.0;
};

struct SwaptionVolCube {
  std::vector<SwaptionVolQuote> quotes;
};

inline void validate_swaption_vol_cube(const SwaptionVolCube& cube) {
  if (cube.quotes.empty()) {
    throw std::invalid_argument("swaption vol cube requires at least one quote");
  }
  for (const SwaptionVolQuote& quote : cube.quotes) {
    if (!(quote.expiry > 0.0) || !(quote.tenor > 0.0) ||
        !(quote.normal_vol >= 0.0) || !std::isfinite(quote.normal_vol)) {
      throw std::invalid_argument("invalid swaption vol quote");
    }
  }
}

}  // namespace rates
