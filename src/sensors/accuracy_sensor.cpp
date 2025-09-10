#include "sensors/accuracy_sensor.h"
#include <algorithm>
#include <cmath>

namespace alrc {

AccuracySensor::AccuracySensor(Scalar ema_alpha, size_t window_size)
    : ema_alpha_(ema_alpha), window_size_(window_size) {}

void AccuracySensor::update(Scalar value) {
    current_ = value;
    if (!initialized_) {
        ema_ = value;
        initialized_ = true;
    } else {
        ema_ = ema_alpha_ * value + (1.0 - ema_alpha_) * ema_;
    }

    min_ = std::min(min_, value);
    max_ = std::max(max_, value);
    sum_ += value;
    ++count_;

    window_.push_back(value);
    if (window_.size() > window_size_) window_.pop_front();
}

Scalar AccuracySensor::rate() const {
    if (window_.size() < 2) return 0.0;
    return (window_.back() - window_.front()) / static_cast<Scalar>(window_.size() - 1);
}

SensorStatistics AccuracySensor::statistics() const {
    SensorStatistics s;
    s.current = current_;
    s.smoothed = ema_;
    s.rate = rate();
    s.min = min_;
    s.max = max_;
    s.mean = count_ > 0 ? sum_ / static_cast<Scalar>(count_) : 0.0;
    s.count = count_;
    return s;
}

AccuracySensor::Trend AccuracySensor::trend() const {
    Scalar r = rate();
    if (r > 0.001) return Trend::IMPROVING;
    if (r < -0.001) return Trend::DECLINING;
    return Trend::STABLE;
}

void AccuracySensor::reset() {
    current_ = 0.0;
    ema_ = 0.0;
    min_ = 1e30;
    max_ = -1e30;
    sum_ = 0.0;
    count_ = 0;
    initialized_ = false;
    window_.clear();
}

} // namespace alrc
