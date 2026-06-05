#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>
#include <stdexcept>

namespace execution {

struct MonteCarloResult {
  double price = 0.0;
  std::vector<double> gradients;
  double standard_error = 0.0;
  std::size_t paths = 0;
  double average_tape_nodes = 0.0;
};

class MonteCarloAccumulator {
 public:
  explicit MonteCarloAccumulator(std::size_t gradient_size = 0)
      : gradient_sum_(gradient_size, 0.0),
        has_gradients_(gradient_size != 0) {}

  void reset(std::size_t gradient_size) {
    paths_ = 0;
    value_sum_ = 0.0;
    value_square_sum_ = 0.0;
    tape_node_sum_ = 0;
    if (gradient_sum_.size() != gradient_size) {
      gradient_sum_.assign(gradient_size, 0.0);
    } else {
      std::fill(gradient_sum_.begin(), gradient_sum_.end(), 0.0);
    }
    has_gradients_ = gradient_size != 0;
  }

  void add_value(double value, std::size_t tape_nodes = 0) {
    ++paths_;
    value_sum_ += value;
    value_square_sum_ += value * value;
    tape_node_sum_ += tape_nodes;
  }

  void add_values4(const double* values, std::size_t tape_nodes_per_path = 0) {
    paths_ += 4;
    value_sum_ += values[0] + values[1] + values[2] + values[3];
    value_square_sum_ += values[0] * values[0] + values[1] * values[1] +
                         values[2] * values[2] + values[3] * values[3];
    tape_node_sum_ += tape_nodes_per_path * 4;
  }

  void add(double value, const std::vector<double>& gradient, std::size_t tape_nodes = 0) {
    add_value(value, tape_nodes);
    if (gradient.empty()) {
      return;
    }
    if (!has_gradients_) {
      gradient_sum_.assign(gradient.size(), 0.0);
      has_gradients_ = true;
    }
    for (std::size_t i = 0; i < gradient.size(); ++i) {
      gradient_sum_[i] += gradient[i];
    }
  }

  void add(double value,
           const double* gradient,
           std::size_t gradient_size,
           std::size_t tape_nodes = 0) {
    add_value(value, tape_nodes);
    if (gradient_size == 0) {
      return;
    }
    if (!has_gradients_) {
      gradient_sum_.assign(gradient_size, 0.0);
      has_gradients_ = true;
    }
    for (std::size_t i = 0; i < gradient_size; ++i) {
      gradient_sum_[i] += gradient[i];
    }
  }

  void add_strided(double value,
                   const double* gradient,
                   std::size_t gradient_size,
                   std::size_t stride,
                   std::size_t offset,
                   std::size_t tape_nodes = 0) {
    add_value(value, tape_nodes);
    if (gradient_size == 0) {
      return;
    }
    if (!has_gradients_) {
      gradient_sum_.assign(gradient_size, 0.0);
      has_gradients_ = true;
    }
    for (std::size_t i = 0; i < gradient_size; ++i) {
      gradient_sum_[i] += gradient[i * stride + offset];
    }
  }

  void add_batch4_strided(const double* values,
                          const double* gradient,
                          std::size_t gradient_size,
                          std::size_t stride,
                          std::size_t tape_nodes_per_path = 0) {
    add_values4(values, tape_nodes_per_path);
    if (gradient_size == 0) {
      return;
    }
    if (!has_gradients_) {
      gradient_sum_.assign(gradient_size, 0.0);
      has_gradients_ = true;
    }
    for (std::size_t i = 0; i < gradient_size; ++i) {
      const double* const lanes = gradient + i * stride;
      gradient_sum_[i] += lanes[0] + lanes[1] + lanes[2] + lanes[3];
    }
  }

  void add_gradient_batch4_strided(const double* gradient,
                                   std::size_t gradient_size,
                                   std::size_t stride) {
    if (gradient_size == 0) {
      return;
    }
    if (!has_gradients_) {
      gradient_sum_.assign(gradient_size, 0.0);
      has_gradients_ = true;
    }
    for (std::size_t i = 0; i < gradient_size; ++i) {
      const double* const lanes = gradient + i * stride;
      gradient_sum_[i] += lanes[0] + lanes[1] + lanes[2] + lanes[3];
    }
  }

  void merge(const MonteCarloAccumulator& other) {
    if (other.paths_ == 0) {
      return;
    }
    if (gradient_sum_.empty()) {
      gradient_sum_.assign(other.gradient_sum_.size(), 0.0);
      has_gradients_ = !other.gradient_sum_.empty();
    }
    paths_ += other.paths_;
    value_sum_ += other.value_sum_;
    value_square_sum_ += other.value_square_sum_;
    tape_node_sum_ += other.tape_node_sum_;
    for (std::size_t i = 0; i < other.gradient_sum_.size(); ++i) {
      gradient_sum_[i] += other.gradient_sum_[i];
    }
  }

  MonteCarloResult result() const {
    MonteCarloResult output;
    output.paths = paths_;
    if (paths_ == 0) {
      output.gradients = gradient_sum_;
      return output;
    }

    const double inv_n = 1.0 / static_cast<double>(paths_);
    output.price = value_sum_ * inv_n;
    output.gradients.resize(gradient_sum_.size());
    for (std::size_t i = 0; i < gradient_sum_.size(); ++i) {
      output.gradients[i] = gradient_sum_[i] * inv_n;
    }
    if (paths_ > 1) {
      const double variance =
          std::max(0.0, (value_square_sum_ - value_sum_ * value_sum_ * inv_n) /
                            static_cast<double>(paths_ - 1));
      output.standard_error = std::sqrt(variance * inv_n);
    }
    output.average_tape_nodes = static_cast<double>(tape_node_sum_) * inv_n;
    return output;
  }

  void add_gradient_sum(const std::vector<double>& gradient) {
    if (gradient.empty()) {
      return;
    }
    if (!has_gradients_) {
      gradient_sum_.assign(gradient.size(), 0.0);
      has_gradients_ = true;
    }
    if (gradient_sum_.size() != gradient.size()) {
      throw std::invalid_argument("gradient size mismatch in add_gradient_sum");
    }
    for (std::size_t i = 0; i < gradient.size(); ++i) {
      gradient_sum_[i] += gradient[i];
    }
  }

  void add_gradient_sum(const double* gradient, std::size_t gradient_size) {
    if (gradient_size == 0) {
      return;
    }
    if (!has_gradients_) {
      gradient_sum_.assign(gradient_size, 0.0);
      has_gradients_ = true;
    }
    if (gradient_sum_.size() != gradient_size) {
      throw std::invalid_argument("gradient size mismatch in add_gradient_sum");
    }
    for (std::size_t i = 0; i < gradient_size; ++i) {
      gradient_sum_[i] += gradient[i];
    }
  }

 private:
  std::size_t paths_ = 0;
  double value_sum_ = 0.0;
  double value_square_sum_ = 0.0;
  std::size_t tape_node_sum_ = 0;
  std::vector<double> gradient_sum_;
  bool has_gradients_ = false;
};

using McResult = MonteCarloResult;
using McAccumulator = MonteCarloAccumulator;

}  // namespace execution

namespace mc {

using McResult = execution::MonteCarloResult;
using McAccumulator = execution::MonteCarloAccumulator;

}  // namespace mc
