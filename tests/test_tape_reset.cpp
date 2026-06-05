#include "aad/context.hpp"
#include "tests/test_util.hpp"
#include <stdexcept>

void test_tape_reset_reuse() {
  announce_test("tape reset and reuse");

  aad::Context context(32);
  for (int i = 1; i <= 5; ++i) {
    context.reset();
    aad::Active x = context.variable(static_cast<double>(i));
    aad::Active f = x * x + 2.0 * x;
    context.mark_output_and_reverse(f);

    REQUIRE_NEAR(f.value(), static_cast<double>(i * i + 2 * i), 1.0e-14);
    REQUIRE_NEAR(context.derivative(x), 2.0 * static_cast<double>(i) + 2.0, 1.0e-14);
    REQUIRE_TRUE(context.tape().capacity() >= context.tape().node_count());
  }
}

void test_tape_fixed_capacity_overflow() {
  announce_test("tape fixed-capacity overflow");

  bool threw = false;
  try {
    aad::Context context(1);
    aad::Active x = context.variable(2.0);
    (void)(x * x);
  } catch (const std::length_error&) {
    threw = true;
  }
  REQUIRE_TRUE(threw);
}
