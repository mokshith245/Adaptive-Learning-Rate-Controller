#include "controller/pid_controller.h"
#include <algorithm>

namespace alrc {

PIDController::PIDController(Scalar kp, Scalar ki, Scalar kd,
                             Scalar output_min, Scalar output_max,
                             Scalar integral_clamp, Scalar derivative_alpha)
    : kp_(kp), ki_(ki), kd_(kd),
      output_min_(output_min), output_max_(output_max),
      integral_clamp_(integral_clamp),
      derivative_alpha_(derivative_alpha) {}

Scalar PIDController::compute(Scalar error, Scalar dt) {
    if (dt <= 0.0) dt = 1e-6;

    // Proportional
    p_term_ = kp_ * error;

    // Integral with anti-windup clamping
    integral_ += error * dt;
    integral_ = clamp(integral_, -integral_clamp_, integral_clamp_);
    i_term_ = ki_ * integral_;

    // Derivative with low-pass filter
    Scalar raw_derivative = 0.0;
    if (first_update_) {
        first_update_ = false;
    } else {
        raw_derivative = (error - prev_error_) / dt;
    }
    filtered_derivative_ = derivative_alpha_ * raw_derivative
                         + (1.0 - derivative_alpha_) * filtered_derivative_;
    d_term_ = kd_ * filtered_derivative_;

    prev_error_ = error;

    // Sum and clamp output
    Scalar output = p_term_ + i_term_ + d_term_;
    output = clamp(output, output_min_, output_max_);
    last_output_ = output;

    return output;
}

void PIDController::reset() {
    integral_ = 0.0;
    prev_error_ = 0.0;
    filtered_derivative_ = 0.0;
    first_update_ = true;
    p_term_ = i_term_ = d_term_ = last_output_ = 0.0;
}

void PIDController::setGains(Scalar kp, Scalar ki, Scalar kd) {
    kp_ = kp;
    ki_ = ki;
    kd_ = kd;
}

Scalar PIDController::clamp(Scalar value, Scalar lo, Scalar hi) const {
    return std::max(lo, std::min(hi, value));
}

} // namespace alrc
