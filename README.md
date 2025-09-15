# Adaptive Learning Rate Controller

A real-time C++ system that uses PID-based motion control to dynamically adjust learning rates in a neural network.

## Features

- **PID Controller** — Anti-windup clamping, derivative low-pass filter, regime-based gain scheduling
- **2-Layer MLP** — From-scratch neural network with Xavier init, ReLU/softmax, SGD with momentum
- **Lock-Free Communication** — SPSC ring buffers and atomic double-buffer between threads
- **3-Thread Architecture** — Training, sensor monitoring (200Hz), control loop (50Hz)
- **AES-256-GCM Encryption** — Encrypted model storage with HMAC-SHA256 token authentication
- **Baseline vs Adaptive Comparison** — Demonstrates convergence and accuracy improvements

## Build

```bash
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
cmake --build . -j8
```

## Test

```bash
cd build
ctest --output-on-failure
```

## Run

```bash
./adaptive_lr_controller
```

## Requirements

- C++17 compiler
- OpenSSL 3
- CMake 3.16+
