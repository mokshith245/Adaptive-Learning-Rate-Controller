#include "training/gradient_descent.h"

namespace alrc {

GradientDescent::GradientDescent(Scalar initial_lr, Scalar momentum)
    : lr_(initial_lr), momentum_(momentum) {}

void GradientDescent::initVelocity(const NNGradients& grads) {
    velocity_.dW1.assign(grads.dW1.size(), Vector(grads.dW1[0].size(), 0.0));
    velocity_.db1.assign(grads.db1.size(), 0.0);
    velocity_.dW2.assign(grads.dW2.size(), Vector(grads.dW2[0].size(), 0.0));
    velocity_.db2.assign(grads.db2.size(), 0.0);
    initialized_ = true;
}

void GradientDescent::step(NeuralNetwork& net, const NNGradients& grads) {
    if (!initialized_) initVelocity(grads);

    Scalar lr = lr_.load(std::memory_order_relaxed);

    // Update velocity: v = momentum * v + grad
    for (size_t r = 0; r < grads.dW1.size(); ++r) {
        for (size_t c = 0; c < grads.dW1[r].size(); ++c)
            velocity_.dW1[r][c] = momentum_ * velocity_.dW1[r][c] + grads.dW1[r][c];
        velocity_.db1[r] = momentum_ * velocity_.db1[r] + grads.db1[r];
    }
    for (size_t r = 0; r < grads.dW2.size(); ++r) {
        for (size_t c = 0; c < grads.dW2[r].size(); ++c)
            velocity_.dW2[r][c] = momentum_ * velocity_.dW2[r][c] + grads.dW2[r][c];
        velocity_.db2[r] = momentum_ * velocity_.db2[r] + grads.db2[r];
    }

    // Apply: w -= lr * velocity
    net.applyGradients(velocity_, lr);
}

void GradientDescent::setLearningRate(Scalar lr) {
    lr_.store(lr, std::memory_order_relaxed);
}

Scalar GradientDescent::learningRate() const {
    return lr_.load(std::memory_order_relaxed);
}

} // namespace alrc
