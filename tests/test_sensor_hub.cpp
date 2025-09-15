#include "sensors/sensor_hub.h"
#include "threading/sync_primitives.h"
#include <cassert>
#include <iostream>
#include <thread>
#include <atomic>
#include <vector>

using namespace alrc;

static void test_ring_buffer_ordering() {
    SPSCRingBuffer<int, 16> rb;

    for (int i = 0; i < 10; ++i) {
        assert(rb.push(i));
    }

    for (int i = 0; i < 10; ++i) {
        int val;
        assert(rb.pop(val));
        assert(val == i);
    }

    // Should be empty now
    int val;
    assert(!rb.pop(val));

    std::cout << "  PASSED: ring_buffer_ordering\n";
}

static void test_ring_buffer_full() {
    SPSCRingBuffer<int, 4> rb;  // capacity 4, usable = 3

    assert(rb.push(1));
    assert(rb.push(2));
    assert(rb.push(3));
    assert(!rb.push(4));  // full

    int val;
    assert(rb.pop(val));
    assert(val == 1);
    assert(rb.push(4));  // now there's room

    std::cout << "  PASSED: ring_buffer_full\n";
}

static void test_concurrent_ring_buffer() {
    SPSCRingBuffer<int, 1024> rb;
    constexpr int N = 10000;
    std::atomic<int> produced{0};
    std::atomic<int> consumed{0};

    // Producer thread
    std::thread producer([&]() {
        for (int i = 0; i < N; ++i) {
            while (!rb.push(i)) {
                std::this_thread::yield();
            }
            produced.fetch_add(1, std::memory_order_relaxed);
        }
    });

    // Consumer thread
    std::vector<int> results;
    results.reserve(N);
    std::thread consumer([&]() {
        while (consumed.load(std::memory_order_relaxed) < N) {
            int val;
            if (rb.pop(val)) {
                results.push_back(val);
                consumed.fetch_add(1, std::memory_order_relaxed);
            } else {
                std::this_thread::yield();
            }
        }
    });

    producer.join();
    consumer.join();

    assert(static_cast<int>(results.size()) == N);
    // Verify ordering
    for (int i = 0; i < N; ++i) {
        assert(results[i] == i);
    }

    std::cout << "  PASSED: concurrent_ring_buffer\n";
}

static void test_atomic_snapshot() {
    AtomicSnapshot<MetricSnapshot> snap;

    MetricSnapshot s1;
    s1.loss_current = 1.5;
    s1.accuracy_current = 0.7;
    snap.publish(s1);

    MetricSnapshot read1 = snap.read();
    assert(std::abs(read1.loss_current - 1.5) < 1e-10);
    assert(std::abs(read1.accuracy_current - 0.7) < 1e-10);

    // Publish new snapshot
    MetricSnapshot s2;
    s2.loss_current = 0.5;
    s2.accuracy_current = 0.9;
    snap.publish(s2);

    MetricSnapshot read2 = snap.read();
    assert(std::abs(read2.loss_current - 0.5) < 1e-10);

    std::cout << "  PASSED: atomic_snapshot\n";
}

static void test_sensor_hub_integration() {
    SensorHub hub;

    // Push some metrics
    for (int i = 0; i < 50; ++i) {
        TrainingMetrics m;
        m.loss = 2.0 - static_cast<Scalar>(i) * 0.03;
        m.accuracy = 0.5 + static_cast<Scalar>(i) * 0.008;
        m.gradient_norm = 1.0 + static_cast<Scalar>(i) * 0.01;
        m.epoch = static_cast<size_t>(i / 10);
        m.step = static_cast<size_t>(i);
        hub.pushMetrics(m);
    }

    hub.processPending();

    MetricSnapshot snap = hub.snapshot();
    assert(snap.loss_current > 0.0);
    assert(snap.accuracy_current > 0.0);
    assert(snap.gradient_norm > 0.0);

    std::cout << "  PASSED: sensor_hub_integration\n";
}

static void test_concurrent_publish_read() {
    SensorHub hub;
    constexpr int N = 1000;
    std::atomic<bool> done{false};

    // Producer: training thread pushes metrics
    std::thread producer([&]() {
        for (int i = 0; i < N; ++i) {
            TrainingMetrics m;
            m.loss = 2.0 - static_cast<Scalar>(i) * 0.001;
            m.accuracy = 0.5 + static_cast<Scalar>(i) * 0.0004;
            m.gradient_norm = 1.0;
            m.step = static_cast<size_t>(i);
            hub.pushMetrics(m);
            std::this_thread::sleep_for(std::chrono::microseconds(10));
        }
        done.store(true);
    });

    // Sensor thread: processes metrics
    std::thread sensor([&]() {
        while (!done.load()) {
            hub.processPending();
            std::this_thread::sleep_for(std::chrono::microseconds(5));
        }
        hub.processPending();  // drain remaining
    });

    // Controller thread: reads snapshots
    std::thread controller([&]() {
        int reads = 0;
        while (!done.load()) {
            MetricSnapshot snap = hub.snapshot();
            // Snapshot should be internally consistent
            (void)snap;
            ++reads;
            std::this_thread::sleep_for(std::chrono::microseconds(20));
        }
        assert(reads > 0);
    });

    producer.join();
    sensor.join();
    controller.join();

    std::cout << "  PASSED: concurrent_publish_read\n";
}

int main() {
    std::cout << "Running Sensor Hub Tests:\n";
    test_ring_buffer_ordering();
    test_ring_buffer_full();
    test_concurrent_ring_buffer();
    test_atomic_snapshot();
    test_sensor_hub_integration();
    test_concurrent_publish_read();
    std::cout << "All Sensor Hub tests passed!\n";
    return 0;
}
