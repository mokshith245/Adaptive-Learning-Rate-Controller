#include "training/dataset.h"
#include <cmath>
#include <algorithm>
#include <sstream>

namespace alrc {

Dataset::Dataset(size_t samples_per_class, size_t num_classes, Scalar noise, unsigned seed)
    : rng_(seed) {
    std::normal_distribution<Scalar> noise_dist(0.0, noise);

    for (size_t c = 0; c < num_classes; ++c) {
        for (size_t i = 0; i < samples_per_class; ++i) {
            Scalar t = static_cast<Scalar>(i) / static_cast<Scalar>(samples_per_class);
            // Spiral: r increases with t, angle offset per class
            Scalar r = t * 5.0;
            Scalar angle = t * 4.0 * M_PI + static_cast<Scalar>(c) * M_PI;
            Scalar x = r * std::cos(angle) + noise_dist(rng_);
            Scalar y = r * std::sin(angle) + noise_dist(rng_);
            inputs_.push_back({x, y});
            labels_.push_back(c);
        }
    }

    shuffle();
}

Batch Dataset::nextBatch(size_t batch_size) {
    Batch batch;
    for (size_t i = 0; i < batch_size; ++i) {
        if (cursor_ >= inputs_.size()) {
            shuffle();
            cursor_ = 0;
        }
        batch.inputs.push_back(inputs_[cursor_]);
        batch.labels.push_back(labels_[cursor_]);
        ++cursor_;
    }
    return batch;
}

void Dataset::reset() {
    cursor_ = 0;
    shuffle();
}

void Dataset::shuffle() {
    // Fisher-Yates shuffle keeping inputs and labels aligned
    for (size_t i = inputs_.size() - 1; i > 0; --i) {
        std::uniform_int_distribution<size_t> dist(0, i);
        size_t j = dist(rng_);
        std::swap(inputs_[i], inputs_[j]);
        std::swap(labels_[i], labels_[j]);
    }
}

std::string Dataset::serialize() const {
    std::ostringstream oss;
    oss << inputs_.size() << " " << (inputs_.empty() ? 0 : inputs_[0].size()) << "\n";
    for (size_t i = 0; i < inputs_.size(); ++i) {
        for (auto v : inputs_[i]) oss << v << " ";
        oss << labels_[i] << "\n";
    }
    return oss.str();
}

Dataset Dataset::deserialize(const std::string& data) {
    std::istringstream iss(data);
    size_t n, dim;
    iss >> n >> dim;

    Dataset ds(0, 0, 0.0);
    ds.inputs_.resize(n, Vector(dim));
    ds.labels_.resize(n);
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < dim; ++j) {
            iss >> ds.inputs_[i][j];
        }
        iss >> ds.labels_[i];
    }
    return ds;
}

} // namespace alrc
