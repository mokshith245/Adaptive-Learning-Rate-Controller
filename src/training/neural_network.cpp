#include "training/neural_network.h"
#include <cmath>
#include <algorithm>
#include <sstream>

namespace alrc {

NeuralNetwork::NeuralNetwork(size_t input_size, size_t hidden_size, size_t output_size, unsigned seed)
    : input_size_(input_size), hidden_size_(hidden_size), output_size_(output_size) {
    std::mt19937 rng(seed);

    // Xavier initialization
    Scalar std1 = std::sqrt(2.0 / static_cast<Scalar>(input_size));
    Scalar std2 = std::sqrt(2.0 / static_cast<Scalar>(hidden_size));
    std::normal_distribution<Scalar> dist1(0.0, std1);
    std::normal_distribution<Scalar> dist2(0.0, std2);

    W1_.resize(hidden_size, Vector(input_size));
    b1_.assign(hidden_size, 0.0);
    for (auto& row : W1_)
        for (auto& w : row) w = dist1(rng);

    W2_.resize(output_size, Vector(hidden_size));
    b2_.assign(output_size, 0.0);
    for (auto& row : W2_)
        for (auto& w : row) w = dist2(rng);
}

Vector NeuralNetwork::forward(const Vector& input) {
    last_input_ = input;

    // Hidden layer: z1 = W1*x + b1
    last_hidden_pre_ = vec_add(matvec(W1_, input), b1_);
    last_hidden_ = relu(last_hidden_pre_);

    // Output layer: z2 = W2*h + b2
    Vector z2 = vec_add(matvec(W2_, last_hidden_), b2_);
    last_output_ = softmax(z2);

    return last_output_;
}

NNGradients NeuralNetwork::backward(const Vector& input, size_t target) {
    // Must call forward first
    forward(input);

    NNGradients grads;

    // Output layer gradient: dL/dz2 = softmax_output - one_hot(target)
    Vector dz2 = last_output_;
    dz2[target] -= 1.0;

    // dW2 = dz2 * hidden^T
    grads.dW2 = outer(dz2, last_hidden_);
    grads.db2 = dz2;

    // Hidden layer gradient
    // dh = W2^T * dz2
    Vector dh = matvec_transpose(W2_, dz2);
    // dz1 = dh * relu'(z1)
    Vector dz1 = vec_mul(dh, relu_derivative(last_hidden_pre_));

    grads.dW1 = outer(dz1, input);
    grads.db1 = dz1;

    return grads;
}

NNGradients NeuralNetwork::batchGradients(const Matrix& inputs, const std::vector<size_t>& targets) {
    size_t n = inputs.size();

    NNGradients accum;
    accum.dW1.assign(hidden_size_, Vector(input_size_, 0.0));
    accum.db1.assign(hidden_size_, 0.0);
    accum.dW2.assign(output_size_, Vector(hidden_size_, 0.0));
    accum.db2.assign(output_size_, 0.0);

    for (size_t i = 0; i < n; ++i) {
        NNGradients g = backward(inputs[i], targets[i]);
        for (size_t r = 0; r < hidden_size_; ++r) {
            for (size_t c = 0; c < input_size_; ++c)
                accum.dW1[r][c] += g.dW1[r][c];
            accum.db1[r] += g.db1[r];
        }
        for (size_t r = 0; r < output_size_; ++r) {
            for (size_t c = 0; c < hidden_size_; ++c)
                accum.dW2[r][c] += g.dW2[r][c];
            accum.db2[r] += g.db2[r];
        }
    }

    // Average
    Scalar inv_n = 1.0 / static_cast<Scalar>(n);
    for (auto& row : accum.dW1) for (auto& w : row) w *= inv_n;
    for (auto& b : accum.db1) b *= inv_n;
    for (auto& row : accum.dW2) for (auto& w : row) w *= inv_n;
    for (auto& b : accum.db2) b *= inv_n;

    return accum;
}

void NeuralNetwork::applyGradients(const NNGradients& grads, Scalar lr) {
    for (size_t r = 0; r < hidden_size_; ++r) {
        for (size_t c = 0; c < input_size_; ++c)
            W1_[r][c] -= lr * grads.dW1[r][c];
        b1_[r] -= lr * grads.db1[r];
    }
    for (size_t r = 0; r < output_size_; ++r) {
        for (size_t c = 0; c < hidden_size_; ++c)
            W2_[r][c] -= lr * grads.dW2[r][c];
        b2_[r] -= lr * grads.db2[r];
    }
}

Scalar NeuralNetwork::batchLoss(const Matrix& inputs, const std::vector<size_t>& targets) {
    Scalar total = 0.0;
    for (size_t i = 0; i < inputs.size(); ++i) {
        Vector probs = forward(inputs[i]);
        total += cross_entropy(probs, targets[i]);
    }
    return total / static_cast<Scalar>(inputs.size());
}

Scalar NeuralNetwork::batchAccuracy(const Matrix& inputs, const std::vector<size_t>& targets) {
    size_t correct = 0;
    for (size_t i = 0; i < inputs.size(); ++i) {
        if (predict(inputs[i]) == targets[i]) ++correct;
    }
    return static_cast<Scalar>(correct) / static_cast<Scalar>(inputs.size());
}

size_t NeuralNetwork::predict(const Vector& input) {
    Vector probs = forward(input);
    return static_cast<size_t>(
        std::max_element(probs.begin(), probs.end()) - probs.begin());
}

Scalar NeuralNetwork::gradientNorm(const NNGradients& grads) {
    Scalar sum = 0.0;
    for (auto& row : grads.dW1) for (auto w : row) sum += w * w;
    for (auto b : grads.db1) sum += b * b;
    for (auto& row : grads.dW2) for (auto w : row) sum += w * w;
    for (auto b : grads.db2) sum += b * b;
    return std::sqrt(sum);
}

std::string NeuralNetwork::serialize() const {
    std::ostringstream oss;
    oss.precision(17);
    oss << input_size_ << " " << hidden_size_ << " " << output_size_ << "\n";
    for (auto& row : W1_) { for (auto w : row) oss << w << " "; oss << "\n"; }
    for (auto b : b1_) oss << b << " "; oss << "\n";
    for (auto& row : W2_) { for (auto w : row) oss << w << " "; oss << "\n"; }
    for (auto b : b2_) oss << b << " "; oss << "\n";
    return oss.str();
}

void NeuralNetwork::deserializeFrom(const std::string& data) {
    std::istringstream iss(data);
    iss >> input_size_ >> hidden_size_ >> output_size_;
    W1_.assign(hidden_size_, Vector(input_size_));
    b1_.resize(hidden_size_);
    W2_.assign(output_size_, Vector(hidden_size_));
    b2_.resize(output_size_);

    for (auto& row : W1_) for (auto& w : row) iss >> w;
    for (auto& b : b1_) iss >> b;
    for (auto& row : W2_) for (auto& w : row) iss >> w;
    for (auto& b : b2_) iss >> b;
}

void NeuralNetwork::copyWeightsFrom(const NeuralNetwork& other) {
    W1_ = other.W1_;
    b1_ = other.b1_;
    W2_ = other.W2_;
    b2_ = other.b2_;
}

} // namespace alrc
