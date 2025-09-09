#pragma once

#include "training/neural_network.h"
#include "training/gradient_descent.h"
#include "training/dataset.h"
#include "common/config.h"
#include <atomic>
#include <thread>
#include <functional>

namespace alrc {

struct TrainingMetrics {
    Scalar loss = 0.0;
    Scalar accuracy = 0.0;
    Scalar gradient_norm = 0.0;
    size_t epoch = 0;
    size_t step = 0;
};

// Callback to push metrics to sensor hub
using MetricsCallback = std::function<void(const TrainingMetrics&)>;

class TrainingEngine {
public:
    TrainingEngine(const Config& config, unsigned seed = 42);

    // Set callback for metric publishing
    void setMetricsCallback(MetricsCallback cb);

    // Set the optimizer (to share atomic LR with controller)
    GradientDescent& optimizer() { return optimizer_; }

    // Run training synchronously (for baseline comparison)
    void runSync(size_t max_epochs);

    // Start/stop async training thread
    void startAsync(size_t max_epochs);
    void stop();
    bool isRunning() const { return running_.load(); }

    // Get results
    NeuralNetwork& network() { return net_; }
    const std::vector<TrainingMetrics>& history() const { return history_; }

    // Evaluate on full dataset
    Scalar fullLoss();
    Scalar fullAccuracy();

    // Copy initial weights for fair comparison
    void resetWeights(const NeuralNetwork& source);

    // Get convergence epoch (first epoch where loss < threshold)
    int convergenceEpoch(Scalar threshold) const;

private:
    Config config_;
    NeuralNetwork net_;
    GradientDescent optimizer_;
    Dataset dataset_;
    MetricsCallback metricsCallback_;
    std::vector<TrainingMetrics> history_;

    std::atomic<bool> running_{false};
    std::atomic<bool> stopRequested_{false};
    std::thread thread_;

    void trainLoop(size_t max_epochs);
};

} // namespace alrc
