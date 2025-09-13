#include "controller/adaptive_lr_controller.h"
#include "common/logger.h"
#include <algorithm>
#include <cmath>
#include <sstream>

namespace alrc {

AdaptiveLRController::AdaptiveLRController(const Config& config)
    : config_(config),
      pid_(config.pid_kp, config.pid_ki, config.pid_kd,
           config.min_lr, config.max_lr,
           config.integral_clamp, config.derivative_alpha),
      current_lr_(config.initial_lr),
      start_time_(Clock::now()),
      last_update_(Clock::now()) {}

ControlSignal AdaptiveLRController::update(const MetricSnapshot& snapshot) {
    auto now = Clock::now();
    double dt = std::chrono::duration<double>(now - last_update_).count();
    double elapsed = std::chrono::duration<double>(now - start_time_).count();
    last_update_ = now;

    // Detect regime
    ControlRegime newRegime = detectRegime(snapshot);
    if (newRegime != regime_) {
        regime_ = newRegime;
        applyGainSchedule(regime_);
    }

    // PID error: target_loss - current_loss (positive = need to decrease LR since loss is below target)
    // We want higher LR when loss is high (to learn faster) and lower LR when loss is low (to fine-tune)
    // So error = current_loss - target_loss; positive error -> increase LR
    Scalar error = snapshot.loss_smoothed - config_.target_loss;

    // Compute PID output (this gives us the learning rate directly)
    Scalar pid_output = pid_.compute(error, dt);

    // Apply gradient-aware correction
    Scalar grad_correction = gradientCorrection(snapshot);
    Scalar adjusted_lr = pid_output * grad_correction;

    // Clamp to valid range
    adjusted_lr = std::max(config_.min_lr, std::min(config_.max_lr, adjusted_lr));

    // Build control signal
    ControlSignal signal;
    signal.learning_rate = adjusted_lr;
    signal.delta = adjusted_lr - current_lr_;
    signal.timestamp = elapsed;
    signal.p_term = pid_.pTerm();
    signal.i_term = pid_.iTerm();
    signal.d_term = pid_.dTerm();
    signal.regime = regime_;

    current_lr_ = adjusted_lr;
    ++update_count_;

    return signal;
}

ControlRegime AdaptiveLRController::detectRegime(const MetricSnapshot& snapshot) const {
    // Warmup: first few updates
    if (update_count_ < 10) return ControlRegime::WARMUP;

    // Converged: loss below target
    if (snapshot.loss_smoothed < config_.convergence_loss) return ControlRegime::CONVERGED;

    // Diverging: loss increasing rapidly or gradient exploding
    if (snapshot.loss_rate > 0.1 || snapshot.gradient_exploding || snapshot.loss_spike) {
        return ControlRegime::DIVERGING;
    }

    // Plateau: loss barely changing
    if (std::abs(snapshot.loss_rate) < config_.plateau_threshold) {
        return ControlRegime::PLATEAU;
    }

    return ControlRegime::NORMAL;
}

void AdaptiveLRController::applyGainSchedule(ControlRegime regime) {
    switch (regime) {
        case ControlRegime::WARMUP:
            // Conservative gains during warmup
            pid_.setGains(config_.pid_kp * 0.5, config_.pid_ki * 0.2, config_.pid_kd * 0.1);
            break;
        case ControlRegime::NORMAL:
            // Standard gains
            pid_.setGains(config_.pid_kp, config_.pid_ki, config_.pid_kd);
            break;
        case ControlRegime::PLATEAU:
            // Aggressive: boost proportional and integral to escape plateau
            pid_.setGains(config_.pid_kp * 1.5, config_.pid_ki * 2.0, config_.pid_kd * 0.5);
            break;
        case ControlRegime::DIVERGING:
            // Emergency: reduce LR aggressively
            pid_.setGains(config_.pid_kp * 0.3, config_.pid_ki * 0.1, config_.pid_kd * 2.0);
            break;
        case ControlRegime::CONVERGED:
            // Fine-tuning: small adjustments
            pid_.setGains(config_.pid_kp * 0.2, config_.pid_ki * 0.1, config_.pid_kd * 0.3);
            break;
    }
}

Scalar AdaptiveLRController::gradientCorrection(const MetricSnapshot& snapshot) const {
    // Scale LR based on gradient health
    if (snapshot.gradient_vanishing) {
        return 2.0;  // Increase LR to combat vanishing gradients
    }
    if (snapshot.gradient_exploding) {
        return 0.1;  // Reduce LR drastically
    }

    // Moderate correction based on gradient magnitude
    Scalar norm = snapshot.gradient_smoothed;
    if (norm < 0.01) return 1.5;    // gradients are small, increase LR
    if (norm > 10.0) return 0.5;    // gradients are large, decrease LR
    return 1.0;                     // normal range
}

void AdaptiveLRController::reset() {
    pid_.reset();
    regime_ = ControlRegime::WARMUP;
    current_lr_ = config_.initial_lr;
    update_count_ = 0;
    start_time_ = Clock::now();
    last_update_ = Clock::now();
}

} // namespace alrc
