#pragma once

#include <cstddef>
#include <vector>

#include "execution/workload_shape.hpp"
#include "rates/curves/curve.hpp"
#include "rates/curves/risk_scatter.hpp"
#include "rates/models/short_rate_model.hpp"
#include "rates/topology/cashflow_table.hpp"
#include "rates/topology/event_grid.hpp"
#include "rates/topology/exposure_schedule.hpp"
#include "rates/topology/netting.hpp"

namespace rates {

struct CompiledRatesWorkload {
  CurveDefinition curve;
  ShortRateModel model;
  std::size_t active_inputs = 0;

  EventGrid grid;
  CurveStepData curve_steps;

  std::vector<CashflowEvent> cashflows;
  std::vector<ExerciseEvent> exercises;
  std::vector<ProductDefinition> products;
  std::vector<NettingSetDefinition> netting_sets;
  std::vector<ExposureEvent> exposure_events;
  std::vector<double> product_value_offsets;

  execution::WorkloadShape shape;
};

}  // namespace rates
