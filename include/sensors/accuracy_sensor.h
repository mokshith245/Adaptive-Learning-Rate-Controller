#pragma once

#include "sensors/metric_sensor.h"
#include <deque>

namespace alrc {

class AccuracySensor : public MetricSensor {
public:
    explicit AccuracySensor(Scalar ema_alpha = 0.1, size_t window_size = 20);

    void update(Scalar value) override;  // value = batch accuracy [0,1]
    Scalar currentValue() const override { return current_; }
    Scalar smoothedValue() const override { return ema_; }
    Scalar rate() const override;
    SensorStatistics statistics() const override;
    std::string name() const override { return "accuracy"; }
    void reset() override;

    // Trend detection
    enum class Trend { IMPROVING, STABLE, DECLINING };
    Trend trend() const;

private:
    Scalar ema_alpha_;
    size_t window_size_;

    Scalar current_ = 0.0;
    Scalar ema_ = 0.0;
    Scalar min_ = 1e30;
    Scalar max_ = -1e30;
    Scalar sum_ = 0.0;
    size_t count_ = 0;
    bool initialized_ = false;

    std::deque<Scalar> window_;
};

} // namespace alrc
