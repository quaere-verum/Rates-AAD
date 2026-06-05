#pragma once

#include "rates/instruments/swap.hpp"

namespace rates {

struct EuropeanSwaption {
  FixedFloatSwap underlying;
  double exercise = 1.0;
};

}  // namespace rates
