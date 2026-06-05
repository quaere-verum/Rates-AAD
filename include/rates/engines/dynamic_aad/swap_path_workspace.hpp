#pragma once

#include <cstddef>
#include <vector>

#include "aad/context.hpp"
#include "execution/workload_shape.hpp"
#include "rates/engines/workspaces/prepared_workload.hpp"

namespace execution {

struct PassiveThreadWorkspace {
  explicit PassiveThreadWorkspace(const WorkloadShape& shape)
      : normals(shape.path_steps),
        discount_factors(shape.outputs) {}

  explicit PassiveThreadWorkspace(const rates::PreparedSwapMcWorkload& workload)
      : PassiveThreadWorkspace(workload.shape()) {}

  std::vector<double> normals;
  std::vector<double> discount_factors;
};

struct AadThreadWorkspace {
  explicit AadThreadWorkspace(const WorkloadShape& shape)
      : context(shape.tape_nodes),
        normals(shape.path_steps),
        zero_rates(shape.active_inputs + shape.passive_inputs),
        discount_factors(shape.outputs),
        gradient(shape.active_inputs, 0.0) {}

  explicit AadThreadWorkspace(const rates::PreparedSwapMcWorkload& workload)
      : AadThreadWorkspace(workload.shape()) {}

  void reserve_tape_nodes(std::size_t node_capacity) {
    if (node_capacity > context.tape().capacity()) {
      context.tape().reserve(node_capacity);
      replay_topology_recorded = false;
    }
  }

  void prepare_topology_replay(const rates::PreparedSwapMcWorkload& workload) {
    if (!topology_matches(workload)) {
      context.tape().disable_topology_replay();
      store_topology(workload);
      replay_topology_recorded = false;
    }
  }

  void mark_topology_recorded(const rates::PreparedSwapMcWorkload& workload) {
    if (!replay_topology_recorded && context.tape().node_count() != 0) {
      store_topology(workload);
      replay_topology_recorded = true;
      context.tape().enable_topology_replay();
    }
  }

  void prepare_for_workload(const rates::PreparedSwapMcWorkload& workload,
                            std::size_t node_capacity) {
    reserve_tape_nodes(node_capacity);
    prepare_topology_replay(workload);
    for (std::size_t i = workload.active_inputs(); i < workload.curve_nodes(); ++i) {
      zero_rates[i] = aad::FastActive(workload.curve().zero_rates[i]);
    }
  }

  static int active_leaf_node(std::size_t index) noexcept {
    return static_cast<int>(index + 1);
  }

 private:
  bool topology_matches(const rates::PreparedSwapMcWorkload& workload) const {
    if (topology_steps != workload.steps() ||
        topology_active_inputs != workload.active_inputs() ||
        topology_curve_nodes != workload.curve_nodes() ||
        topology_payment_steps.size() != workload.payment_step_indices().size() ||
        topology_scatter_first.size() != workload.active_step_scatter().size()) {
      return false;
    }
    for (std::size_t i = 0; i < topology_payment_steps.size(); ++i) {
      if (topology_payment_steps[i] != workload.payment_step_indices()[i]) {
        return false;
      }
    }
    for (std::size_t i = 0; i < topology_scatter_first.size(); ++i) {
      const rates::ActiveCurveScatter& scatter = workload.active_step_scatter()[i];
      if (topology_scatter_first[i] != scatter.first ||
          topology_scatter_second[i] != scatter.second ||
          topology_scatter_count[i] != scatter.count) {
        return false;
      }
    }
    return true;
  }

  void store_topology(const rates::PreparedSwapMcWorkload& workload) {
    topology_steps = workload.steps();
    topology_active_inputs = workload.active_inputs();
    topology_curve_nodes = workload.curve_nodes();
    topology_payment_steps = workload.payment_step_indices();
    topology_scatter_first.resize(workload.active_step_scatter().size());
    topology_scatter_second.resize(workload.active_step_scatter().size());
    topology_scatter_count.resize(workload.active_step_scatter().size());
    for (std::size_t i = 0; i < workload.active_step_scatter().size(); ++i) {
      const rates::ActiveCurveScatter& scatter = workload.active_step_scatter()[i];
      topology_scatter_first[i] = scatter.first;
      topology_scatter_second[i] = scatter.second;
      topology_scatter_count[i] = scatter.count;
    }
  }

 public:
  aad::Context context;
  std::vector<double> normals;
  std::vector<aad::FastActive> zero_rates;
  std::vector<aad::FastActive> discount_factors;
  std::vector<double> gradient;
  std::size_t topology_steps = 0;
  std::size_t topology_active_inputs = 0;
  std::size_t topology_curve_nodes = 0;
  std::vector<std::size_t> topology_payment_steps;
  std::vector<std::size_t> topology_scatter_first;
  std::vector<std::size_t> topology_scatter_second;
  std::vector<std::size_t> topology_scatter_count;
  bool replay_topology_recorded = false;
};

}  // namespace execution

namespace mc {

using PassiveThreadWorkspace = execution::PassiveThreadWorkspace;
using AadThreadWorkspace = execution::AadThreadWorkspace;

}  // namespace mc
