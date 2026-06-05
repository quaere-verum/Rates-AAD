#pragma once

#include <cstddef>

#include "aad/active.hpp"

namespace aad {

class Context {
 public:
  explicit Context(std::size_t reserve_nodes = 0) {
    if (reserve_nodes != 0) {
      tape_.reserve(reserve_nodes);
    }
  }

  Active variable(double value) { return Active::variable(tape_, value); }
  FastActive fast_variable(double value) { return TapeMath(tape_).variable(value); }

  void reset() noexcept { tape_.reset(); }

  void mark_output_and_reverse(const Active& output) { tape_.reverse(output.node()); }
  void mark_output_and_reverse(const FastActive& output) { tape_.reverse(output.node); }

  void mark_output_and_reverse_fresh(const Active& output) {
    tape_.reverse_fresh(output.node());
  }
  void mark_output_and_reverse_fresh(const FastActive& output) {
    tape_.reverse_fresh(output.node);
  }

  double derivative(const Active& input) const noexcept {
    return tape_.derivative(input.node());
  }
  double derivative(const FastActive& input) const noexcept {
    return tape_.derivative(input.node);
  }

  Tape& tape() noexcept { return tape_; }
  const Tape& tape() const noexcept { return tape_; }

 private:
  Tape tape_;
};

}  // namespace aad
