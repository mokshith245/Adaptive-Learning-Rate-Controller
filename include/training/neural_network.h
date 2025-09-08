#pragma once

#include "common/types.h"
#include <string>
#include <random>
#include <cstddef>

namespace alrc {

struct NNGradients {
    Matrix dW1;   // hidden x input
    Vector db1;   // hidden
    Matrix dW2;   // output x hidden
    Vector db2;   // output
};

class NeuralNetwork {
public:
    NeuralNetwork(size_t input_size, size_t hidden_size, size_t output_size, unsigned seed = 42);

    // Forward pass: returns softmax probabilities
    Vector forward(const Vector& input);

    // Backward pass: computes gradients for a single sample
    NNGradients backward(const Vector& input, size_t target);

    // Accumulate gradients over a batch
    NNGradients batchGradients(const Matrix& inputs, const std::vector<size_t>& targets);

    // Apply weight updates
    void applyGradients(const NNGradients& grads, Scalar lr);

    // Compute loss on a batch
    Scalar batchLoss(const Matrix& inputs, const std::vector<size_t>& targets);

    // Compute accuracy on a batch
    Scalar batchAccuracy(const Matrix& inputs, const std::vector<size_t>& targets);

    // Predict class
    size_t predict(const Vector& input);

    // Gradient L2 norm
    static Scalar gradientNorm(const NNGradients& grads);

    // Serialize/deserialize weights
    std::string serialize() const;
    void deserializeFrom(const std::string& data);

    // Copy weights from another network
    void copyWeightsFrom(const NeuralNetwork& other);

    // Accessors
    size_t inputSize() const { return input_size_; }
    size_t hiddenSize() const { return hidden_size_; }
    size_t outputSize() const { return output_size_; }

    const Matrix& W1() const { return W1_; }
    const Vector& b1() const { return b1_; }
    const Matrix& W2() const { return W2_; }
    const Vector& b2() const { return b2_; }

private:
    size_t input_size_, hidden_size_, output_size_;
    Matrix W1_;  // hidden x input
    Vector b1_;  // hidden
    Matrix W2_;  // output x hidden
    Vector b2_;  // output

    // Cached activations for backward pass
    Vector last_input_;
    Vector last_hidden_pre_;  // before ReLU
    Vector last_hidden_;      // after ReLU
    Vector last_output_;      // softmax output
};

} // namespace alrc
