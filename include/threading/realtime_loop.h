#pragma once

#include <functional>
#include <atomic>
#include <thread>
#include <chrono>

namespace alrc {

class RealtimeLoop {
public:
    using Clock = std::chrono::steady_clock;
    using Callback = std::function<void()>;

    RealtimeLoop(double frequency_hz, Callback callback);
    ~RealtimeLoop();

    void start();
    void stop();
    bool isRunning() const { return running_.load(); }

    // Statistics
    double averageJitterUs() const;
    size_t iterationCount() const { return iterations_.load(); }

private:
    double frequency_hz_;
    Callback callback_;
    std::atomic<bool> running_{false};
    std::atomic<bool> stopRequested_{false};
    std::atomic<size_t> iterations_{0};
    std::atomic<double> totalJitterUs_{0.0};
    std::thread thread_;

    void loop();
};

} // namespace alrc
