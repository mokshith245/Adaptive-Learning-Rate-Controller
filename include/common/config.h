#pragma once

#include "common/types.h"
#include <cstddef>

namespace alrc {

struct Config {
    // Network architecture
    size_t input_size   = 2;
    size_t hidden_size  = 64;
    size_t output_size  = 2;

    // Dataset
    size_t samples_per_class = 200;
    size_t batch_size        = 32;
    Scalar noise             = 0.15;

    // Training
    size_t max_epochs        = 150;
    Scalar initial_lr        = 0.01;
    Scalar momentum          = 0.9;

    // PID controller
    Scalar pid_kp            = 0.5;
    Scalar pid_ki            = 0.05;
    Scalar pid_kd            = 0.1;
    Scalar target_loss       = 0.05;
    Scalar min_lr            = 1e-5;
    Scalar max_lr            = 0.1;
    Scalar integral_clamp    = 0.5;
    Scalar derivative_alpha  = 0.2;  // low-pass filter coefficient

    // Control loop
    double control_freq_hz   = 50.0;
    double sensor_freq_hz    = 200.0;

    // Ring buffer
    size_t ring_buffer_size  = 256;

    // Convergence thresholds
    Scalar convergence_loss  = 0.05;
    Scalar plateau_threshold = 0.001;
    size_t plateau_window    = 10;

    // Security
    size_t token_lifetime_sec = 3600;

    static Config defaults();
};

} // namespace alrc
