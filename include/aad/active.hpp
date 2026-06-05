#pragma once

#include <cassert>
#include <cmath>
#include <stdexcept>

#include "aad/tape.hpp"

namespace aad {

class Active {
 public:
  Active() noexcept = default;
  Active(double value) noexcept : value_(value) {}

  static Active variable(Tape& tape, double value) {
    return Active(&tape, value, tape.record_leaf());
  }

  double value() const noexcept { return value_; }
  int node() const noexcept { return node_; }
  bool is_active() const noexcept { return tape_ != nullptr && node_ != Tape::invalid_node(); }

  double derivative() const noexcept {
    return is_active() ? tape_->derivative(node_) : 0.0;
  }

 private:
  friend Tape* common_tape(const Active& lhs, const Active& rhs);
  friend Active make_recorded(Tape* tape, double value, int left, int right,
                              double left_weight, double right_weight);
  friend Active make_unary_recorded(Tape* tape, double value, int parent, double weight);
  friend Active operator+(const Active& lhs, const Active& rhs);
  friend Active operator-(const Active& lhs, const Active& rhs);
  friend Active operator*(const Active& lhs, const Active& rhs);
  friend Active operator/(const Active& lhs, const Active& rhs);
  friend Active operator-(const Active& value);
  friend Active operator+(double lhs, const Active& rhs);
  friend Active operator+(const Active& lhs, double rhs);
  friend Active operator-(double lhs, const Active& rhs);
  friend Active operator-(const Active& lhs, double rhs);
  friend Active operator*(double lhs, const Active& rhs);
  friend Active operator*(const Active& lhs, double rhs);
  friend Active operator/(double lhs, const Active& rhs);
  friend Active operator/(const Active& lhs, double rhs);
  friend Active fma(double a, const Active& x, double b);
  friend Active linear_combination_2(double w0, const Active& x0,
                                     double w1, const Active& x1);
  friend Active exp(const Active& value);
  friend Active log(const Active& value);
  friend class Context;

  Active(Tape* tape, double value, int node) noexcept
      : tape_(tape), value_(value), node_(node) {}

  Tape* tape_ = nullptr;
  double value_ = 0.0;
  int node_ = Tape::invalid_node();
};

struct FastActive {
  double value = 0.0;
  int node = Tape::invalid_node();

  FastActive() noexcept = default;
  FastActive(double value_in) noexcept : value(value_in) {}
  FastActive(double value_in, int node_in) noexcept : value(value_in), node(node_in) {}

  bool is_active() const noexcept { return node != Tape::invalid_node(); }
};

class TapeMath {
 public:
  explicit TapeMath(Tape& tape) noexcept : tape_(&tape) {}

  FastActive variable(double value) const {
    return FastActive(value, tape_->record_leaf());
  }

  FastActive constant(double value) const noexcept {
    return FastActive(value, Tape::invalid_node());
  }

  FastActive add(const FastActive& lhs, const FastActive& rhs) const {
    return record(lhs.value + rhs.value, lhs.node, rhs.node, 1.0, 1.0);
  }

  FastActive add(const FastActive& lhs, double rhs) const {
    return record_unary(lhs.value + rhs, lhs.node, 1.0);
  }

  FastActive add(double lhs, const FastActive& rhs) const {
    return record_unary(lhs + rhs.value, rhs.node, 1.0);
  }

  FastActive sub(const FastActive& lhs, const FastActive& rhs) const {
    return record(lhs.value - rhs.value, lhs.node, rhs.node, 1.0, -1.0);
  }

  FastActive sub(const FastActive& lhs, double rhs) const {
    return record_unary(lhs.value - rhs, lhs.node, 1.0);
  }

  FastActive sub(double lhs, const FastActive& rhs) const {
    return record_unary(lhs - rhs.value, rhs.node, -1.0);
  }

  FastActive mul(const FastActive& lhs, const FastActive& rhs) const {
    return record(lhs.value * rhs.value, lhs.node, rhs.node, rhs.value, lhs.value);
  }

  FastActive mul(const FastActive& lhs, double rhs) const {
    return record_unary(lhs.value * rhs, lhs.node, rhs);
  }

  FastActive mul(double lhs, const FastActive& rhs) const {
    return record_unary(lhs * rhs.value, rhs.node, lhs);
  }

  FastActive div(const FastActive& lhs, const FastActive& rhs) const {
    const double inv_rhs = 1.0 / rhs.value;
    return record(lhs.value * inv_rhs, lhs.node, rhs.node,
                  inv_rhs, -lhs.value * inv_rhs * inv_rhs);
  }

  FastActive div(const FastActive& lhs, double rhs) const {
    const double inv = 1.0 / rhs;
    return record_unary(lhs.value * inv, lhs.node, inv);
  }

  FastActive div(double lhs, const FastActive& rhs) const {
    const double inv = 1.0 / rhs.value;
    return record_unary(lhs * inv, rhs.node, -lhs * inv * inv);
  }

  FastActive neg(const FastActive& value) const {
    return record_unary(-value.value, value.node, -1.0);
  }

  FastActive exp(const FastActive& value) const {
    const double primal = std::exp(value.value);
    return record_unary(primal, value.node, primal);
  }

  FastActive log(const FastActive& value) const {
    return record_unary(std::log(value.value), value.node, 1.0 / value.value);
  }

  FastActive fma(double a, const FastActive& x, double b) const {
    return record_unary(a * x.value + b, x.node, a);
  }

  FastActive linear_combination_2(double w0, const FastActive& x0,
                                  double w1, const FastActive& x1) const {
    return record(w0 * x0.value + w1 * x1.value, x0.node, x1.node, w0, w1);
  }

  FastActive linear_combination_2(double w0, const FastActive& x0,
                                  double w1, const FastActive& x1,
                                  double constant) const {
    return record(w0 * x0.value + w1 * x1.value + constant,
                  x0.node, x1.node, w0, w1);
  }

  FastActive add_scaled(const FastActive& base, double scale,
                        const FastActive& x) const {
    return linear_combination_2(1.0, base, scale, x);
  }

 private:
  FastActive record(double value, int left, int right,
                    double left_weight, double right_weight) const {
    return FastActive(value, tape_->record_node(left, right, left_weight, right_weight));
  }

  FastActive record_unary(double value, int parent, double weight) const {
    return FastActive(value, tape_->record_unary(parent, weight));
  }

  Tape* tape_;
};

inline double exp(double value) { return std::exp(value); }
inline double log(double value) { return std::log(value); }

inline Tape* common_tape(const Active& lhs, const Active& rhs) {
#ifndef NDEBUG
  if (lhs.tape_ != nullptr && rhs.tape_ != nullptr && lhs.tape_ != rhs.tape_) {
    throw std::logic_error("AAD operation attempted across two different tapes");
  }
#endif
  return lhs.tape_ != nullptr ? lhs.tape_ : rhs.tape_;
}

inline Active make_recorded(Tape* tape, double value, int left, int right,
                            double left_weight, double right_weight) {
  if (tape == nullptr) {
    return Active(value);
  }
  return Active(tape, value, tape->record_node(left, right, left_weight, right_weight));
}

inline Active make_unary_recorded(Tape* tape, double value, int parent, double weight) {
  if (tape == nullptr || parent == Tape::invalid_node()) {
    return Active(value);
  }
  return Active(tape, value, tape->record_unary(parent, weight));
}

inline Active operator+(const Active& lhs, const Active& rhs) {
  Tape* tape = common_tape(lhs, rhs);
  return make_recorded(tape, lhs.value_ + rhs.value_, lhs.node_, rhs.node_, 1.0, 1.0);
}

inline Active operator-(const Active& lhs, const Active& rhs) {
  Tape* tape = common_tape(lhs, rhs);
  return make_recorded(tape, lhs.value_ - rhs.value_, lhs.node_, rhs.node_, 1.0, -1.0);
}

inline Active operator*(const Active& lhs, const Active& rhs) {
  Tape* tape = common_tape(lhs, rhs);
  return make_recorded(tape, lhs.value_ * rhs.value_, lhs.node_, rhs.node_,
                       rhs.value_, lhs.value_);
}

inline Active operator/(const Active& lhs, const Active& rhs) {
  Tape* tape = common_tape(lhs, rhs);
  const double inv_rhs = 1.0 / rhs.value_;
  return make_recorded(tape, lhs.value_ * inv_rhs, lhs.node_, rhs.node_,
                       inv_rhs, -lhs.value_ * inv_rhs * inv_rhs);
}

inline Active operator-(const Active& value) {
  return make_recorded(value.tape_, -value.value_, value.node_, Tape::invalid_node(), -1.0, 0.0);
}

inline Active exp(const Active& value) {
  const double primal = std::exp(value.value_);
  return make_recorded(value.tape_, primal, value.node_, Tape::invalid_node(), primal, 0.0);
}

inline Active log(const Active& value) {
  return make_recorded(value.tape_, std::log(value.value_), value.node_, Tape::invalid_node(),
                       1.0 / value.value_, 0.0);
}

inline Active operator+(double lhs, const Active& rhs) {
  return make_unary_recorded(rhs.tape_, lhs + rhs.value_, rhs.node_, 1.0);
}

inline Active operator+(const Active& lhs, double rhs) {
  return make_unary_recorded(lhs.tape_, lhs.value_ + rhs, lhs.node_, 1.0);
}

inline Active operator-(double lhs, const Active& rhs) {
  return make_unary_recorded(rhs.tape_, lhs - rhs.value_, rhs.node_, -1.0);
}

inline Active operator-(const Active& lhs, double rhs) {
  return make_unary_recorded(lhs.tape_, lhs.value_ - rhs, lhs.node_, 1.0);
}

inline Active operator*(double lhs, const Active& rhs) {
  return make_unary_recorded(rhs.tape_, lhs * rhs.value_, rhs.node_, lhs);
}

inline Active operator*(const Active& lhs, double rhs) {
  return make_unary_recorded(lhs.tape_, lhs.value_ * rhs, lhs.node_, rhs);
}

inline Active operator/(double lhs, const Active& rhs) {
  const double inv = 1.0 / rhs.value_;
  return make_unary_recorded(rhs.tape_, lhs * inv, rhs.node_, -lhs * inv * inv);
}

inline Active operator/(const Active& lhs, double rhs) {
  const double inv = 1.0 / rhs;
  return make_unary_recorded(lhs.tape_, lhs.value_ * inv, lhs.node_, inv);
}

inline Active fma(double a, const Active& x, double b) {
  return make_unary_recorded(x.tape_, a * x.value_ + b, x.node_, a);
}

inline Active linear_combination_2(double w0, const Active& x0,
                                   double w1, const Active& x1) {
  Tape* tape = common_tape(x0, x1);
  return make_recorded(tape, w0 * x0.value_ + w1 * x1.value_,
                       x0.node_, x1.node_, w0, w1);
}

}  // namespace aad
