#include "training/training_engine.h"
#include "common/logger.h"
#include <sstream>

namespace alrc {

TrainingEngine::TrainingEngine(const Config& config, unsigned seed)
    : config_(config),
      net_(config.input_size, config.hidden_size, config.output_size, seed),
      optimizer_(config.initial_lr, config.momentum),
      dataset_(config.samples_per_class, config.output_size, config.noise, seed) {}

void TrainingEngine::setMetricsCallback(MetricsCallback cb) {
    metricsCallback_ = std::move(cb);
}

void TrainingEngine::runSync(size_t max_epochs) {
    stopRequested_.store(false);
    running_.store(true);
    trainLoop(max_epochs);
    running_.store(false);
}

void TrainingEngine::startAsync(size_t max_epochs) {
    stopRequested_.store(false);
    running_.store(true);
    thread_ = std::thread([this, max_epochs]() {
        trainLoop(max_epochs);
        running_.store(false);
    });
}

void TrainingEngine::stop() {
    stopRequested_.store(true);
    if (thread_.joinable()) thread_.join();
}

void TrainingEngine::trainLoop(size_t max_epochs) {
    size_t step = 0;
    size_t batches_per_epoch = dataset_.size() / config_.batch_size;
    if (batches_per_epoch == 0) batches_per_epoch = 1;

    for (size_t epoch = 0; epoch < max_epochs && !stopRequested_.load(); ++epoch) {
        dataset_.reset();
        Scalar epoch_loss = 0.0;

        for (size_t b = 0; b < batches_per_epoch && !stopRequested_.load(); ++b) {
            Batch batch = dataset_.nextBatch(config_.batch_size);
            NNGradients grads = net_.batchGradients(batch.inputs, batch.labels);
            optimizer_.step(net_, grads);

            Scalar batch_loss = net_.batchLoss(batch.inputs, batch.labels);
            epoch_loss += batch_loss;

            if (metricsCallback_) {
                TrainingMetrics m;
                m.loss = batch_loss;
                m.accuracy = net_.batchAccuracy(batch.inputs, batch.labels);
                m.gradient_norm = NeuralNetwork::gradientNorm(grads);
                m.epoch = epoch;
                m.step = step;
                metricsCallback_(m);
            }
            ++step;
        }

        Scalar avg_loss = epoch_loss / static_cast<Scalar>(batches_per_epoch);
        Scalar acc = fullAccuracy();

        TrainingMetrics epochMetrics;
        epochMetrics.loss = avg_loss;
        epochMetrics.accuracy = acc;
        epochMetrics.epoch = epoch;
        epochMetrics.step = step;
        history_.push_back(epochMetrics);
    }
}

Scalar TrainingEngine::fullLoss() {
    return net_.batchLoss(dataset_.inputs(), dataset_.labels());
}

Scalar TrainingEngine::fullAccuracy() {
    return net_.batchAccuracy(dataset_.inputs(), dataset_.labels());
}

void TrainingEngine::resetWeights(const NeuralNetwork& source) {
    net_.copyWeightsFrom(source);
    history_.clear();
}

int TrainingEngine::convergenceEpoch(Scalar threshold) const {
    for (size_t i = 0; i < history_.size(); ++i) {
        if (history_[i].loss < threshold) return static_cast<int>(i);
    }
    return -1;
}

} // namespace alrc
