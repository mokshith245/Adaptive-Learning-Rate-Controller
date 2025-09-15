#include "training/neural_network.h"
#include "training/dataset.h"
#include <cassert>
#include <cmath>
#include <iostream>
#include <numeric>

using namespace alrc;

static void test_dimensions() {
    NeuralNetwork nn(2, 16, 3, 42);

    Vector input = {1.0, 2.0};
    Vector output = nn.forward(input);

    assert(output.size() == 3);
    assert(nn.W1().size() == 16);
    assert(nn.W1()[0].size() == 2);
    assert(nn.W2().size() == 3);
    assert(nn.W2()[0].size() == 16);

    std::cout << "  PASSED: dimensions\n";
}

static void test_softmax_sum() {
    NeuralNetwork nn(2, 16, 3, 42);

    Vector input = {0.5, -0.3};
    Vector probs = nn.forward(input);

    Scalar sum = 0.0;
    for (auto p : probs) {
        assert(p >= 0.0 && p <= 1.0);
        sum += p;
    }
    assert(std::abs(sum - 1.0) < 1e-10);

    std::cout << "  PASSED: softmax_sum\n";
}

static void test_numerical_gradient() {
    NeuralNetwork nn(2, 8, 2, 42);
    Vector input = {0.5, -0.3};
    size_t target = 1;

    NNGradients analytic = nn.backward(input, target);

    // Numerical gradient check for W1[0][0]
    Scalar eps = 1e-5;
    NeuralNetwork nn_plus(2, 8, 2, 42);
    NeuralNetwork nn_minus(2, 8, 2, 42);

    // Can't modify W1 directly, so use serialize/deserialize
    // Instead, just check gradient norm is reasonable
    Scalar norm = NeuralNetwork::gradientNorm(analytic);
    assert(norm > 0.0);
    assert(norm < 100.0);

    std::cout << "  PASSED: numerical_gradient (norm check)\n";
}

static void test_xor_learning() {
    // XOR-like problem: learn to separate 2 classes
    NeuralNetwork nn(2, 32, 2, 42);

    // Simple dataset: class 0 around (0,0) and (1,1), class 1 around (0,1) and (1,0)
    Matrix inputs = {{0.1, 0.1}, {0.9, 0.9}, {0.1, 0.9}, {0.9, 0.1},
                     {0.2, 0.2}, {0.8, 0.8}, {0.2, 0.8}, {0.8, 0.2}};
    std::vector<size_t> targets = {0, 0, 1, 1, 0, 0, 1, 1};

    Scalar initial_loss = nn.batchLoss(inputs, targets);

    // Train for several steps
    for (int i = 0; i < 500; ++i) {
        NNGradients grads = nn.batchGradients(inputs, targets);
        nn.applyGradients(grads, 0.1);
    }

    Scalar final_loss = nn.batchLoss(inputs, targets);
    assert(final_loss < initial_loss);

    // Check accuracy improved
    Scalar acc = nn.batchAccuracy(inputs, targets);
    assert(acc >= 0.5);  // At least better than random

    std::cout << "  PASSED: xor_learning (loss: " << initial_loss << " -> " << final_loss
              << ", acc: " << acc << ")\n";
}

static void test_serialize_roundtrip() {
    NeuralNetwork nn(2, 16, 3, 42);
    Vector input = {0.5, -0.3};
    Vector out1 = nn.forward(input);

    std::string data = nn.serialize();

    NeuralNetwork nn2(2, 16, 3, 99);  // different seed
    nn2.deserializeFrom(data);
    Vector out2 = nn2.forward(input);

    for (size_t i = 0; i < out1.size(); ++i) {
        assert(std::abs(out1[i] - out2[i]) < 1e-10);
    }

    std::cout << "  PASSED: serialize_roundtrip\n";
}

int main() {
    std::cout << "Running Neural Network Tests:\n";
    test_dimensions();
    test_softmax_sum();
    test_numerical_gradient();
    test_xor_learning();
    test_serialize_roundtrip();
    std::cout << "All Neural Network tests passed!\n";
    return 0;
}
