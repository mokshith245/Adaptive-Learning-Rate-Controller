#include "controller/pid_controller.h"
#include <cassert>
#include <cmath>
#include <iostream>

using namespace alrc;

static void test_output_bounds() {
    PIDController pid(1.0, 0.1, 0.01, 0.0, 1.0, 10.0, 0.2);

    // Large positive error should be clamped to max
    Scalar out = pid.compute(1000.0, 0.02);
    assert(out >= 0.0 && out <= 1.0);

    // Large negative error should be clamped to min
    pid.reset();
    out = pid.compute(-1000.0, 0.02);
    assert(out >= 0.0 && out <= 1.0);

    std::cout << "  PASSED: output_bounds\n";
}

static void test_anti_windup() {
    PIDController pid(0.0, 1.0, 0.0, -100.0, 100.0, 0.5, 0.2);

    // Accumulate large integral
    for (int i = 0; i < 1000; ++i) {
        pid.compute(10.0, 1.0);
    }

    // Integral term should be clamped
    Scalar i_term = pid.iTerm();
    assert(std::abs(i_term) <= 0.5 + 1e-10);

    std::cout << "  PASSED: anti_windup\n";
}

static void test_zero_error() {
    PIDController pid(1.0, 0.1, 0.05, -1.0, 1.0, 10.0, 0.2);

    // Initialize with some error first
    pid.compute(0.5, 0.02);

    // Then zero error repeatedly
    Scalar out = 0.0;
    for (int i = 0; i < 100; ++i) {
        out = pid.compute(0.0, 0.02);
    }

    // P-term should be zero, integral should decay toward zero effect
    assert(std::abs(pid.pTerm()) < 1e-10);

    std::cout << "  PASSED: zero_error\n";
}

static void test_proportional_only() {
    PIDController pid(2.0, 0.0, 0.0, -10.0, 10.0, 10.0, 0.2);

    Scalar out = pid.compute(3.0, 0.02);
    assert(std::abs(out - 6.0) < 1e-10);  // kp * error = 2.0 * 3.0

    std::cout << "  PASSED: proportional_only\n";
}

static void test_gain_scheduling() {
    PIDController pid(1.0, 0.5, 0.1, -10.0, 10.0, 10.0, 0.2);

    pid.compute(1.0, 0.02);
    Scalar p1 = pid.pTerm();

    pid.setGains(2.0, 0.5, 0.1);
    pid.compute(1.0, 0.02);
    Scalar p2 = pid.pTerm();

    assert(std::abs(p2 - 2.0 * p1) < 1e-10);

    std::cout << "  PASSED: gain_scheduling\n";
}

int main() {
    std::cout << "Running PID Controller Tests:\n";
    test_output_bounds();
    test_anti_windup();
    test_zero_error();
    test_proportional_only();
    test_gain_scheduling();
    std::cout << "All PID tests passed!\n";
    return 0;
}
