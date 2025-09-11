#include "sensors/sensor_hub.h"

namespace alrc {

SensorHub::SensorHub()
    : lossSensor_(0.1, 20),
      gradientSensor_(0.1, 20),
      accuracySensor_(0.1, 20) {}

void SensorHub::pushMetrics(const TrainingMetrics& metrics) {
    ringBuffer_.push(metrics);  // drop if full
}

void SensorHub::processPending() {
    TrainingMetrics m;
    while (ringBuffer_.pop(m)) {
        lossSensor_.update(m.loss);
        gradientSensor_.update(m.gradient_norm);
        accuracySensor_.update(m.accuracy);

        // Publish snapshot
        MetricSnapshot snap;
        snap.loss_current = lossSensor_.currentValue();
        snap.loss_smoothed = lossSensor_.smoothedValue();
        snap.loss_rate = lossSensor_.rate();
        snap.loss_spike = lossSensor_.spikeDetected();

        snap.gradient_norm = gradientSensor_.currentValue();
        snap.gradient_smoothed = gradientSensor_.smoothedValue();
        snap.gradient_vanishing = gradientSensor_.vanishingDetected();
        snap.gradient_exploding = gradientSensor_.explodingDetected();

        snap.accuracy_current = accuracySensor_.currentValue();
        snap.accuracy_smoothed = accuracySensor_.smoothedValue();
        snap.accuracy_rate = accuracySensor_.rate();

        snap.epoch = m.epoch;
        snap.step = m.step;

        snapshotBuffer_.publish(snap);
    }
}

MetricSnapshot SensorHub::snapshot() const {
    return snapshotBuffer_.read();
}

void SensorHub::reset() {
    lossSensor_.reset();
    gradientSensor_.reset();
    accuracySensor_.reset();
    // Drain ring buffer
    TrainingMetrics m;
    while (ringBuffer_.pop(m)) {}
}

} // namespace alrc
