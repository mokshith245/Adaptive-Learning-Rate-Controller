#pragma once

#include "common/types.h"

namespace alrc {

class PIDController {
public:
    PIDController(Scalar kp, Scalar ki, Scalar kd,
                  Scalar output_min, Scalar output_max,
                  Scalar integral_clamp, Scalar derivative_alpha);

    // Compute PID output given error and dt
    Scalar compute(Scalar error, Scalar dt);

    // Reset internal state
    void reset();

    // Set gains dynamically (for gain scheduling)
    void setGains(Scalar kp, Scalar ki, Scalar kd);

    // Accessors
    Scalar pTerm() const { return p_term_; }
    Scalar iTerm() const { return i_term_; }
    Scalar dTerm() const { return d_term_; }
    Scalar lastOutput() const { return last_output_; }

private:
    Scalar kp_, ki_, kd_;
    Scalar output_min_, output_max_;
    Scalar integral_clamp_;
    Scalar derivative_alpha_;  // low-pass filter coefficient for derivative

    // State
    Scalar integral_ = 0.0;
    Scalar prev_error_ = 0.0;
    Scalar filtered_derivative_ = 0.0;
    bool first_update_ = true;

    // Last computed terms
    Scalar p_term_ = 0.0;
    Scalar i_term_ = 0.0;
    Scalar d_term_ = 0.0;
    Scalar last_output_ = 0.0;

    Scalar clamp(Scalar value, Scalar lo, Scalar hi) const;
};

} // namespace alrc
