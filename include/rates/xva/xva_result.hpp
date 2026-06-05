#pragma once

#include <vector>

namespace rates {

struct XvaCreditSpreadGradients {
  double cva_counterparty_spread = 0.0;
  double cva_own_spread = 0.0;
  double dva_counterparty_spread = 0.0;
  double dva_own_spread = 0.0;
  double cva_minus_dva_counterparty_spread = 0.0;
  double cva_minus_dva_own_spread = 0.0;
};

struct XvaCreditSpreadPillarGradients {
  std::vector<double> pillar_times;
  std::vector<double> cva_counterparty_spreads;
  std::vector<double> dva_own_spreads;
  std::vector<double> cva_minus_dva_counterparty_spreads;
  std::vector<double> cva_minus_dva_own_spreads;
};

struct XvaResult {
  double cva = 0.0;
  double dva = 0.0;
  double cva_minus_dva = 0.0;
  std::vector<double> epe_profile;
  std::vector<double> ene_profile;
  std::vector<double> gradients;
  XvaCreditSpreadGradients credit_spread_gradients;
  XvaCreditSpreadPillarGradients credit_spread_pillar_gradients;
};

}  // namespace rates
