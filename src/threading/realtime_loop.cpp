#include "threading/realtime_loop.h"
#include <cmath>

namespace alrc {

RealtimeLoop::RealtimeLoop(double frequency_hz, Callback callback)
    : frequency_hz_(frequency_hz), callback_(std::move(callback)) {}

RealtimeLoop::~RealtimeLoop() {
    stop();
}

void RealtimeLoop::start() {
    stopRequested_.store(false);
    running_.store(true);
    thread_ = std::thread([this]() { loop(); });
}

void RealtimeLoop::stop() {
    stopRequested_.store(true);
    if (thread_.joinable()) thread_.join();
    running_.store(false);
}

void RealtimeLoop::loop() {
    auto period = std::chrono::duration_cast<Clock::duration>(
        std::chrono::duration<double>(1.0 / frequency_hz_));

    auto next_tick = Clock::now() + period;

    while (!stopRequested_.load(std::memory_order_relaxed)) {
        callback_();

        auto now = Clock::now();
        auto jitter = std::chrono::duration_cast<std::chrono::microseconds>(
            now - (next_tick - period)).count();
        double jitterAbs = std::abs(static_cast<double>(jitter));

        // Relaxed atomics for stats - no ordering needed
        size_t iters = iterations_.fetch_add(1, std::memory_order_relaxed) + 1;
        double prev = totalJitterUs_.load(std::memory_order_relaxed);
        totalJitterUs_.store(prev + jitterAbs, std::memory_order_relaxed);

        // Sleep until next tick
        next_tick += period;
        if (next_tick > now) {
            std::this_thread::sleep_until(next_tick);
        }
    }
}

double RealtimeLoop::averageJitterUs() const {
    size_t iters = iterations_.load(std::memory_order_relaxed);
    if (iters == 0) return 0.0;
    return totalJitterUs_.load(std::memory_order_relaxed) / static_cast<double>(iters);
}

} // namespace alrc
