#pragma once

#include <cstddef>
#include <stdexcept>
#include <vector>

namespace aad {

class Tape {
 public:
  static constexpr int invalid_node() noexcept { return -1; }
  static constexpr int sentinel_node() noexcept { return 0; }

  void reserve(std::size_t node_capacity) {
    kind_.assign(node_capacity + 1, OpKind::Leaf);
    first_parent_.assign(node_capacity + 1, sentinel_node());
    first_weight_.assign(node_capacity + 1, 0.0);
    binary_right_.assign(node_capacity + 1, sentinel_node());
    binary_right_weight_.assign(node_capacity + 1, 0.0);
    adjoint_.assign(node_capacity + 1, 0.0);
    reset_counts();
    fixed_capacity_ = true;
    replay_topology_ = false;
  }

  void reset() noexcept {
    if (fixed_capacity_) {
      reset_counts();
    } else {
      kind_.clear();
      first_parent_.clear();
      first_weight_.clear();
      binary_right_.clear();
      binary_right_weight_.clear();
      adjoint_.clear();
      reset_counts();
    }
  }

  int record_leaf() {
    return append_leaf();
  }

  int record_node(int left, int right, double left_weight, double right_weight) {
    if (left == invalid_node() && right == invalid_node()) {
      return invalid_node();
    }
    if (left == invalid_node()) {
      return append_unary(right, right_weight);
    }
    if (right == invalid_node()) {
      return append_unary(left, left_weight);
    }
    return append_binary(left, right, left_weight, right_weight);
  }

  int record_unary(int parent, double weight) {
    if (parent == invalid_node()) {
      return invalid_node();
    }
    return append_unary(parent, weight);
  }

  void clear_adjoints() noexcept {
    for (std::size_t i = 0; i <= size_; ++i) {
      adjoint_[i] = 0.0;
    }
  }

  void reverse(int output_node) {
    if (output_node == invalid_node()) {
      return;
    }
    clear_adjoints();
    reverse_fresh(output_node);
  }

  void reverse_fresh(int output_node) {
    if (output_node == invalid_node()) {
      return;
    }
    adjoint_[sentinel_node()] = 0.0;
    adjoint_[static_cast<std::size_t>(output_node)] = 1.0;
    std::size_t binary_slot = binary_size_;
    for (std::size_t i = size_; i > 0; --i) {
      const double adjoint = adjoint_[i];
      switch (kind_[i]) {
        case OpKind::Leaf:
          break;
        case OpKind::Unary:
          adjoint_[static_cast<std::size_t>(first_parent_[i])] +=
              adjoint * first_weight_[i];
          break;
        case OpKind::Binary: {
          adjoint_[static_cast<std::size_t>(first_parent_[i])] +=
              adjoint * first_weight_[i];
          adjoint_[static_cast<std::size_t>(binary_right_[binary_slot])] +=
              adjoint * binary_right_weight_[binary_slot];
          --binary_slot;
          break;
        }
      }
    }
    adjoint_[sentinel_node()] = 0.0;
  }

  double derivative(int node) const noexcept {
    return node == invalid_node() ? 0.0 : adjoint_[static_cast<std::size_t>(node)];
  }

  std::size_t node_count() const noexcept { return size_; }
  std::size_t leaf_node_count() const noexcept { return leaf_size_; }
  std::size_t unary_node_count() const noexcept { return unary_size_; }
  std::size_t binary_node_count() const noexcept { return binary_size_; }
  std::size_t capacity() const noexcept {
    return kind_.capacity() == 0 ? 0 : kind_.capacity() - 1;
  }
  std::size_t capacity_bytes() const noexcept {
    return kind_.capacity() * sizeof(OpKind) +
           (first_parent_.capacity() + binary_right_.capacity()) *
               sizeof(int) +
           (first_weight_.capacity() + binary_right_weight_.capacity() +
            adjoint_.capacity()) *
               sizeof(double);
  }

  void enable_topology_replay() noexcept {
    if (fixed_capacity_) {
      replay_topology_ = true;
      reset_counts();
    }
  }

  void disable_topology_replay() noexcept {
    replay_topology_ = false;
    reset_counts();
  }

  bool topology_replay_enabled() const noexcept { return replay_topology_; }

 private:
  enum class OpKind : unsigned char { Leaf, Unary, Binary };

  void reset_counts() noexcept {
    size_ = 0;
    leaf_size_ = 0;
    unary_size_ = 0;
    binary_size_ = 0;
  }

  void ensure_dynamic_sentinel() {
    if (!kind_.empty()) {
      return;
    }
    kind_.push_back(OpKind::Leaf);
    first_parent_.push_back(sentinel_node());
    first_weight_.push_back(0.0);
    binary_right_.push_back(sentinel_node());
    binary_right_weight_.push_back(0.0);
    adjoint_.push_back(0.0);
  }

  std::size_t append_node_storage() {
    if (fixed_capacity_) {
      if (size_ + 1 >= kind_.size()) {
        throw std::length_error("AAD tape fixed capacity exceeded");
      }
      ++size_;
      return size_;
    }
    ensure_dynamic_sentinel();
    kind_.push_back(OpKind::Leaf);
    first_parent_.push_back(sentinel_node());
    first_weight_.push_back(0.0);
    adjoint_.push_back(0.0);
    size_ = kind_.size() - 1;
    return size_;
  }

  int append_leaf() {
    const std::size_t node = append_node_storage();
    if (fixed_capacity_ && replay_topology_) {
#ifndef NDEBUG
      if (kind_[node] != OpKind::Leaf) {
        throw std::logic_error("AAD tape topology replay mismatch");
      }
#endif
    } else {
      kind_[node] = OpKind::Leaf;
      first_parent_[node] = sentinel_node();
      first_weight_[node] = 0.0;
    }
    adjoint_[node] = 0.0;
    ++leaf_size_;
    return static_cast<int>(node);
  }

  int append_unary(int parent, double weight) {
    const std::size_t node = append_node_storage();
    if (fixed_capacity_ && replay_topology_) {
#ifndef NDEBUG
      if (kind_[node] != OpKind::Unary || first_parent_[node] != parent) {
        throw std::logic_error("AAD tape topology replay mismatch");
      }
#endif
    } else {
      kind_[node] = OpKind::Unary;
      first_parent_[node] = parent;
    }
    first_weight_[node] = weight;
    adjoint_[node] = 0.0;
    ++unary_size_;
    return static_cast<int>(node);
  }

  int append_binary(int left, int right, double left_weight, double right_weight) {
    const std::size_t node = append_node_storage();
    const std::size_t slot = ++binary_size_;
    if (fixed_capacity_ && replay_topology_) {
#ifndef NDEBUG
      if (kind_[node] != OpKind::Binary || first_parent_[node] != left ||
          binary_right_[slot] != right) {
        throw std::logic_error("AAD tape topology replay mismatch");
      }
#endif
    } else {
      kind_[node] = OpKind::Binary;
      first_parent_[node] = left;
      if (fixed_capacity_) {
        binary_right_[slot] = right;
      } else {
        binary_right_.push_back(right);
        binary_right_weight_.push_back(0.0);
      }
    }
    first_weight_[node] = left_weight;
    binary_right_weight_[slot] = right_weight;
    adjoint_[node] = 0.0;
    return static_cast<int>(node);
  }

  std::vector<OpKind> kind_;
  std::vector<int> first_parent_;
  std::vector<double> first_weight_;
  std::vector<int> binary_right_;
  std::vector<double> binary_right_weight_;
  std::vector<double> adjoint_;
  std::size_t size_ = 0;
  std::size_t leaf_size_ = 0;
  std::size_t unary_size_ = 0;
  std::size_t binary_size_ = 0;
  bool fixed_capacity_ = false;
  bool replay_topology_ = false;
};

}  // namespace aad
