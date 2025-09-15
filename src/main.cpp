#include "common/types.h"
#include "common/config.h"
#include "common/logger.h"
#include "controller/adaptive_lr_controller.h"
#include "training/training_engine.h"
#include "sensors/sensor_hub.h"
#include "threading/realtime_loop.h"
#include "security/aes_crypto.h"
#include "security/secure_store.h"
#include <iostream>
#include <iomanip>
#include <chrono>
#include <thread>

using namespace alrc;

static void printHeader(const std::string& title) {
    std::cout << "\n" << std::string(60, '=') << "\n";
    std::cout << "  " << title << "\n";
    std::cout << std::string(60, '=') << "\n";
}

static void printMetric(const std::string& label, double value, const std::string& unit = "") {
    std::cout << "  " << std::left << std::setw(30) << label
              << std::fixed << std::setprecision(4) << value;
    if (!unit.empty()) std::cout << " " << unit;
    std::cout << "\n";
}

int main() {
    Config config = Config::defaults();
    Logger::instance().setLevel(LogLevel::WARN);

    constexpr unsigned SEED = 42;

    // =========================================================
    // Phase 1: Baseline training (fixed learning rate)
    // =========================================================
    printHeader("Phase 1: Baseline Training (Fixed LR = " + std::to_string(config.initial_lr) + ")");

    TrainingEngine baselineEngine(config, SEED);
    auto baseline_start = std::chrono::steady_clock::now();
    baselineEngine.runSync(config.max_epochs);
    auto baseline_end = std::chrono::steady_clock::now();

    double baseline_time = std::chrono::duration<double>(baseline_end - baseline_start).count();
    Scalar baseline_loss = baselineEngine.fullLoss();
    Scalar baseline_acc = baselineEngine.fullAccuracy();
    int baseline_conv = baselineEngine.convergenceEpoch(config.convergence_loss);

    std::cout << "\n  Baseline Results:\n";
    printMetric("Final loss", baseline_loss);
    printMetric("Final accuracy", baseline_acc * 100.0, "%");
    printMetric("Training time", baseline_time, "sec");
    if (baseline_conv >= 0)
        printMetric("Convergence epoch", static_cast<double>(baseline_conv));
    else
        std::cout << "  " << std::left << std::setw(30) << "Convergence epoch" << "NOT CONVERGED\n";

    // Save initial weights for fair comparison
    NeuralNetwork initialWeights(config.input_size, config.hidden_size, config.output_size, SEED);

    // =========================================================
    // Phase 2: Adaptive training (PID-controlled LR)
    // =========================================================
    printHeader("Phase 2: Adaptive Training (PID-Controlled LR)");

    TrainingEngine adaptiveEngine(config, SEED);
    adaptiveEngine.resetWeights(initialWeights);  // Same starting weights

    SensorHub sensorHub;
    AdaptiveLRController controller(config);

    // Wire metrics callback: training -> sensor hub (lock-free push)
    adaptiveEngine.setMetricsCallback([&sensorHub](const TrainingMetrics& m) {
        sensorHub.pushMetrics(m);
    });

    // Start training thread
    adaptiveEngine.startAsync(config.max_epochs);

    // Sensor monitoring loop (200Hz)
    RealtimeLoop sensorLoop(config.sensor_freq_hz, [&sensorHub]() {
        sensorHub.processPending();
    });
    sensorLoop.start();

    // Control loop (50Hz)
    RealtimeLoop controlLoop(config.control_freq_hz, [&]() {
        MetricSnapshot snap = sensorHub.snapshot();
        ControlSignal signal = controller.update(snap);
        adaptiveEngine.optimizer().setLearningRate(signal.learning_rate);
    });
    controlLoop.start();

    // Wait for training to complete
    while (adaptiveEngine.isRunning()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }

    // Stop control loops
    controlLoop.stop();
    sensorLoop.stop();
    adaptiveEngine.stop();

    auto adaptive_end = std::chrono::steady_clock::now();
    // Measure adaptive time from just after baseline ended
    double adaptive_time = std::chrono::duration<double>(adaptive_end - baseline_end).count();
    Scalar adaptive_loss = adaptiveEngine.fullLoss();
    Scalar adaptive_acc = adaptiveEngine.fullAccuracy();
    int adaptive_conv = adaptiveEngine.convergenceEpoch(config.convergence_loss);

    std::cout << "\n  Adaptive Results:\n";
    printMetric("Final loss", adaptive_loss);
    printMetric("Final accuracy", adaptive_acc * 100.0, "%");
    printMetric("Training time", adaptive_time, "sec");
    if (adaptive_conv >= 0)
        printMetric("Convergence epoch", static_cast<double>(adaptive_conv));
    else
        std::cout << "  " << std::left << std::setw(30) << "Convergence epoch" << "NOT CONVERGED\n";
    std::cout << "  " << std::left << std::setw(30) << "Final regime"
              << regimeToString(controller.regime()) << "\n";

    // =========================================================
    // Phase 3: Comparison
    // =========================================================
    printHeader("Comparison: Baseline vs Adaptive");

    Scalar acc_improvement = (adaptive_acc - baseline_acc) / std::max(baseline_acc, 1e-10) * 100.0;
    std::cout << "\n";
    printMetric("Baseline final accuracy", baseline_acc * 100.0, "%");
    printMetric("Adaptive final accuracy", adaptive_acc * 100.0, "%");
    printMetric("Accuracy improvement", acc_improvement, "%");

    printMetric("Baseline final loss", baseline_loss);
    printMetric("Adaptive final loss", adaptive_loss);

    if (baseline_conv >= 0 && adaptive_conv >= 0) {
        double speedup = static_cast<double>(baseline_conv - adaptive_conv)
                       / static_cast<double>(baseline_conv) * 100.0;
        printMetric("Baseline convergence epoch", static_cast<double>(baseline_conv));
        printMetric("Adaptive convergence epoch", static_cast<double>(adaptive_conv));
        printMetric("Convergence speedup", speedup, "%");
    } else if (adaptive_conv >= 0 && baseline_conv < 0) {
        std::cout << "  Adaptive converged at epoch " << adaptive_conv
                  << ", baseline did NOT converge!\n";
    }

    // =========================================================
    // Phase 4: Encrypt and save model
    // =========================================================
    printHeader("Phase 4: Secure Model Storage");

    auto encKey = AesCrypto::generateKey();
    auto authSecret = AuthToken::generateSecret();
    SecureStore store(encKey, authSecret);

    std::string token = store.issueToken("training_pipeline");
    std::string modelData = adaptiveEngine.network().serialize();
    AesCrypto::Bytes modelBytes(modelData.begin(), modelData.end());

    std::string modelPath = "model_encrypted.bin";
    store.save(modelPath, modelBytes, token);

    // Verify round-trip
    auto loaded = store.load(modelPath, token);
    std::string loadedStr(loaded.begin(), loaded.end());
    bool verified = (loadedStr == modelData);

    std::cout << "\n";
    std::cout << "  Model encrypted with AES-256-GCM and saved to: " << modelPath << "\n";
    std::cout << "  Token-authenticated access: ENABLED\n";
    std::cout << "  Round-trip verification: " << (verified ? "PASSED" : "FAILED") << "\n";

    // =========================================================
    // Summary
    // =========================================================
    printHeader("Summary");
    std::cout << "\n";
    std::cout << "  Architecture: 2-layer MLP (" << config.input_size << " -> "
              << config.hidden_size << " -> " << config.output_size << ")\n";
    std::cout << "  Dataset: Spiral classification (" << config.samples_per_class * config.output_size
              << " samples)\n";
    std::cout << "  Threading: 3 threads (training, sensor@"
              << config.sensor_freq_hz << "Hz, control@"
              << config.control_freq_hz << "Hz)\n";
    std::cout << "  Communication: Lock-free SPSC ring buffers + atomic double-buffer\n";
    std::cout << "  Security: AES-256-GCM encryption + HMAC-SHA256 token auth\n";
    std::cout << "\n" << std::string(60, '=') << "\n";

    return 0;
}
