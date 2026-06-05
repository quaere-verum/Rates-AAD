#pragma once

#include <cmath>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

inline void require_true(bool condition, const char* expression, const char* file, int line) {
  if (!condition) {
    std::ostringstream out;
    out << file << ":" << line << " requirement failed: " << expression;
    throw std::runtime_error(out.str());
  }
}

inline void require_near(double actual, double expected, double tolerance,
                         const char* expression, const char* file, int line) {
  if (std::fabs(actual - expected) > tolerance) {
    std::ostringstream out;
    out << file << ":" << line << " near check failed for " << expression
        << ": actual=" << actual << " expected=" << expected
        << " tolerance=" << tolerance;
    throw std::runtime_error(out.str());
  }
}

#define REQUIRE_TRUE(expr) require_true((expr), #expr, __FILE__, __LINE__)
#define REQUIRE_NEAR(actual, expected, tolerance) \
  require_near((actual), (expected), (tolerance), #actual, __FILE__, __LINE__)

inline void announce_test(const char* name) {
  std::cout << "[test] " << name << '\n';
}

