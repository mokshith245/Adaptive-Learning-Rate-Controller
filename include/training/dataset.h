#pragma once

#include "common/types.h"
#include <vector>
#include <random>
#include <cstddef>
#include <string>

namespace alrc {

struct Batch {
    Matrix inputs;            // batch_size x input_dim
    std::vector<size_t> labels;  // batch_size
};

class Dataset {
public:
    Dataset(size_t samples_per_class, size_t num_classes, Scalar noise, unsigned seed = 42);

    // Get next batch, cycling through data
    Batch nextBatch(size_t batch_size);

    // Reset iterator
    void reset();

    // Total samples
    size_t size() const { return inputs_.size(); }

    // Access all data
    const Matrix& inputs() const { return inputs_; }
    const std::vector<size_t>& labels() const { return labels_; }

    // Serialize/deserialize
    std::string serialize() const;
    static Dataset deserialize(const std::string& data);

private:
    Matrix inputs_;
    std::vector<size_t> labels_;
    size_t cursor_ = 0;
    std::mt19937 rng_;

    void shuffle();
};

} // namespace alrc
