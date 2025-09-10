#pragma once

#include "common/types.h"
#include <string>

namespace alrc {

struct SensorStatistics {
    Scalar current = 0.0;
    Scalar smoothed = 0.0;
    Scalar rate = 0.0;     // rate of change
    Scalar min = 0.0;
    Scalar max = 0.0;
    Scalar mean = 0.0;
    size_t count = 0;
};

class MetricSensor {
public:
    virtual ~MetricSensor() = default;

    virtual void update(Scalar value) = 0;
    virtual Scalar currentValue() const = 0;
    virtual Scalar smoothedValue() const = 0;
    virtual Scalar rate() const = 0;
    virtual SensorStatistics statistics() const = 0;
    virtual std::string name() const = 0;
    virtual void reset() = 0;
};

} // namespace alrc
