#pragma once

#include "controller/pid_controller.h"
#include "controller/control_signal.h"
#include "sensors/sensor_hub.h"
#include "common/config.h"
#include <chrono>

namespace alrc {

class AdaptiveLRController {
public:
    explicit AdaptiveLRController(const Config& config);

    // Compute new learning rate based on sensor snapshot
    ControlSignal update(const MetricSnapshot& snapshot);

    // Reset controller state
    void reset();

    // Get current regime
    ControlRegime regime() const { return regime_; }

private:
    Config config_;
    PIDController pid_;
    ControlRegime regime_ = ControlRegime::WARMUP;
    Scalar current_lr_;
    size_t update_count_ = 0;

    using Clock = std::chrono::steady_clock;
    Clock::time_point start_time_;
    Clock::time_point last_update_;

    // Regime detection
    ControlRegime detectRegime(const MetricSnapshot& snapshot) const;

    // Gain scheduling based on regime
    void applyGainSchedule(ControlRegime regime);

    // Gradient-aware correction
    Scalar gradientCorrection(const MetricSnapshot& snapshot) const;
};

} // namespace alrc
