#pragma once

#include "training/neural_network.h"
#include <atomic>

namespace alrc {

class GradientDescent {
public:
    GradientDescent(Scalar initial_lr, Scalar momentum);

    // Perform one update step with momentum
    void step(NeuralNetwork& net, const NNGradients& grads);

    // Set learning rate (called from controller thread)
    void setLearningRate(Scalar lr);

    // Get current learning rate
    Scalar learningRate() const;

private:
    std::atomic<double> lr_;
    Scalar momentum_;

    // Momentum velocity
    NNGradients velocity_;
    bool initialized_ = false;

    void initVelocity(const NNGradients& grads);
};

} // namespace alrc
