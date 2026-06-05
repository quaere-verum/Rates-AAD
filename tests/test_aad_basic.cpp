#include <cmath>

#include "aad/context.hpp"
#include "tests/test_util.hpp"

void test_aad_basic() {
  announce_test("reverse-mode toy derivatives");

  aad::Context context;
  aad::Active x = context.variable(2.0);
  aad::Active y = context.variable(3.0);
  aad::Active f = x * x * y + aad::exp(x) - aad::log(y);

  context.mark_output_and_reverse(f);

  REQUIRE_NEAR(f.value(), 4.0 * 3.0 + std::exp(2.0) - std::log(3.0), 1.0e-13);
  REQUIRE_NEAR(context.derivative(x), 2.0 * 2.0 * 3.0 + std::exp(2.0), 1.0e-13);
  REQUIRE_NEAR(context.derivative(y), 2.0 * 2.0 - 1.0 / 3.0, 1.0e-13);
}

void test_aad_scalar_overloads_and_affine() {
  announce_test("AAD scalar overloads and fused affine");

  aad::Context context;
  aad::Active x = context.variable(1.7);
  aad::Active y = context.variable(-0.4);
  aad::Active f = 2.0 * x + y * 3.0 - 4.0 / x +
                  aad::fma(-1.5, y, 0.25) +
                  aad::linear_combination_2(0.2, x, -0.7, y);

  context.mark_output_and_reverse(f);

  const double expected =
      2.0 * 1.7 + (-0.4) * 3.0 - 4.0 / 1.7 +
      (-1.5 * -0.4 + 0.25) + 0.2 * 1.7 - 0.7 * -0.4;
  REQUIRE_NEAR(f.value(), expected, 1.0e-14);
  REQUIRE_NEAR(context.derivative(x), 2.0 + 4.0 / (1.7 * 1.7) + 0.2, 1.0e-14);
  REQUIRE_NEAR(context.derivative(y), 3.0 - 1.5 - 0.7, 1.0e-14);
}

void test_fast_active_tape_math() {
  announce_test("FastActive TapeMath derivatives");

  REQUIRE_TRUE(sizeof(aad::FastActive) < sizeof(aad::Active));

  aad::Context context(32);
  aad::TapeMath math(context.tape());
  aad::FastActive x = math.variable(1.7);
  aad::FastActive y = math.variable(-0.4);
  aad::FastActive f = math.add(
      math.sub(math.add(math.mul(2.0, x), math.mul(y, 3.0)), math.div(4.0, x)),
      math.add(math.fma(-1.5, y, 0.25),
               math.linear_combination_2(0.2, x, -0.7, y)));

  REQUIRE_TRUE(context.tape().leaf_node_count() == 2);
  REQUIRE_TRUE(context.tape().unary_node_count() == 4);
  REQUIRE_TRUE(context.tape().binary_node_count() == 5);
  REQUIRE_TRUE(context.tape().node_count() == 11);

  context.mark_output_and_reverse(f);

  const double expected =
      2.0 * 1.7 + (-0.4) * 3.0 - 4.0 / 1.7 +
      (-1.5 * -0.4 + 0.25) + 0.2 * 1.7 - 0.7 * -0.4;
  REQUIRE_NEAR(f.value, expected, 1.0e-14);
  REQUIRE_NEAR(context.derivative(x), 2.0 + 4.0 / (1.7 * 1.7) + 0.2, 1.0e-14);
  REQUIRE_NEAR(context.derivative(y), 3.0 - 1.5 - 0.7, 1.0e-14);
}
