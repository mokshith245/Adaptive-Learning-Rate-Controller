#pragma once

#include <vector>
#include <cmath>
#include <algorithm>
#include <numeric>
#include <cassert>
#include <cstddef>

namespace alrc {

using Scalar = double;
using Vector = std::vector<Scalar>;
using Matrix = std::vector<Vector>;

// Matrix-vector multiply: y = A * x
inline Vector matvec(const Matrix& A, const Vector& x) {
    Vector y(A.size(), 0.0);
    for (size_t i = 0; i < A.size(); ++i) {
        assert(A[i].size() == x.size());
        for (size_t j = 0; j < x.size(); ++j) {
            y[i] += A[i][j] * x[j];
        }
    }
    return y;
}

// Element-wise ReLU
inline Vector relu(const Vector& x) {
    Vector y(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        y[i] = std::max(0.0, x[i]);
    }
    return y;
}

// ReLU derivative
inline Vector relu_derivative(const Vector& x) {
    Vector y(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        y[i] = x[i] > 0.0 ? 1.0 : 0.0;
    }
    return y;
}

// Softmax
inline Vector softmax(const Vector& x) {
    Scalar maxVal = *std::max_element(x.begin(), x.end());
    Vector y(x.size());
    Scalar sum = 0.0;
    for (size_t i = 0; i < x.size(); ++i) {
        y[i] = std::exp(x[i] - maxVal);
        sum += y[i];
    }
    for (auto& v : y) v /= sum;
    return y;
}

// Cross-entropy loss (single sample, target is one-hot index)
inline Scalar cross_entropy(const Vector& probs, size_t target) {
    assert(target < probs.size());
    return -std::log(std::max(probs[target], 1e-15));
}

// L2 norm of a vector
inline Scalar l2_norm(const Vector& x) {
    Scalar sum = 0.0;
    for (auto v : x) sum += v * v;
    return std::sqrt(sum);
}

// Vector addition: a + b
inline Vector vec_add(const Vector& a, const Vector& b) {
    assert(a.size() == b.size());
    Vector c(a.size());
    for (size_t i = 0; i < a.size(); ++i) c[i] = a[i] + b[i];
    return c;
}

// Vector subtraction: a - b
inline Vector vec_sub(const Vector& a, const Vector& b) {
    assert(a.size() == b.size());
    Vector c(a.size());
    for (size_t i = 0; i < a.size(); ++i) c[i] = a[i] - b[i];
    return c;
}

// Scalar multiply
inline Vector vec_scale(const Vector& a, Scalar s) {
    Vector c(a.size());
    for (size_t i = 0; i < a.size(); ++i) c[i] = a[i] * s;
    return c;
}

// Element-wise multiply
inline Vector vec_mul(const Vector& a, const Vector& b) {
    assert(a.size() == b.size());
    Vector c(a.size());
    for (size_t i = 0; i < a.size(); ++i) c[i] = a[i] * b[i];
    return c;
}

// Outer product: a * b^T -> Matrix
inline Matrix outer(const Vector& a, const Vector& b) {
    Matrix M(a.size(), Vector(b.size()));
    for (size_t i = 0; i < a.size(); ++i)
        for (size_t j = 0; j < b.size(); ++j)
            M[i][j] = a[i] * b[j];
    return M;
}

// Transpose matrix-vector: y = A^T * x
inline Vector matvec_transpose(const Matrix& A, const Vector& x) {
    assert(!A.empty());
    Vector y(A[0].size(), 0.0);
    assert(A.size() == x.size());
    for (size_t i = 0; i < A.size(); ++i)
        for (size_t j = 0; j < A[0].size(); ++j)
            y[j] += A[i][j] * x[i];
    return y;
}

} // namespace alrc
