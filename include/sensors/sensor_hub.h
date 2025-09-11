#pragma once

#include "sensors/loss_sensor.h"
#include "sensors/gradient_sensor.h"
#include "sensors/accuracy_sensor.h"
#include "training/training_engine.h"
#include "threading/sync_primitives.h"
#include <memory>

namespace alrc {

struct MetricSnapshot {
    Scalar loss_current = 0.0;
    Scalar loss_smoothed = 0.0;
    Scalar loss_rate = 0.0;
    bool loss_spike = false;

    Scalar gradient_norm = 0.0;
    Scalar gradient_smoothed = 0.0;
    bool gradient_vanishing = false;
    bool gradient_exploding = false;

    Scalar accuracy_current = 0.0;
    Scalar accuracy_smoothed = 0.0;
    Scalar accuracy_rate = 0.0;

    size_t epoch = 0;
    size_t step = 0;
};

class SensorHub {
public:
    SensorHub();

    // Push metrics from training thread (lock-free via ring buffer)
    void pushMetrics(const TrainingMetrics& metrics);

    // Process pending metrics and update sensors (called from sensor thread)
    void processPending();

    // Get latest snapshot (called from controller thread, lock-free via double buffer)
    MetricSnapshot snapshot() const;

    // Direct sensor access (for testing)
    const LossSensor& lossSensor() const { return lossSensor_; }
    const GradientSensor& gradientSensor() const { return gradientSensor_; }
    const AccuracySensor& accuracySensor() const { return accuracySensor_; }

    void reset();

private:
    // SPSC ring buffer: training thread -> sensor thread
    SPSCRingBuffer<TrainingMetrics, 256> ringBuffer_;

    // Sensors (owned by sensor thread)
    LossSensor lossSensor_;
    GradientSensor gradientSensor_;
    AccuracySensor accuracySensor_;

    // Double buffer: sensor thread -> controller thread
    AtomicSnapshot<MetricSnapshot> snapshotBuffer_;
};

} // namespace alrc
