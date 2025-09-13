#pragma once

#include "common/types.h"
#include <chrono>
#include <string>

namespace alrc {

enum class ControlRegime {
    WARMUP,
    NORMAL,
    PLATEAU,
    DIVERGING,
    CONVERGED
};

inline std::string regimeToString(ControlRegime r) {
    switch (r) {
        case ControlRegime::WARMUP:    return "WARMUP";
        case ControlRegime::NORMAL:    return "NORMAL";
        case ControlRegime::PLATEAU:   return "PLATEAU";
        case ControlRegime::DIVERGING: return "DIVERGING";
        case ControlRegime::CONVERGED: return "CONVERGED";
    }
    return "UNKNOWN";
}

struct ControlSignal {
    Scalar learning_rate = 0.01;
    Scalar delta = 0.0;            // change from previous LR
    double timestamp = 0.0;        // seconds since start
    Scalar p_term = 0.0;
    Scalar i_term = 0.0;
    Scalar d_term = 0.0;
    ControlRegime regime = ControlRegime::WARMUP;
};

} // namespace alrc
