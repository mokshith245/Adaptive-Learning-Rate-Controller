#pragma once

#include <atomic>
#include <array>
#include <cstddef>
#include <type_traits>

namespace alrc {

// Single-Producer Single-Consumer lock-free ring buffer
template <typename T, size_t Capacity>
class SPSCRingBuffer {
    static_assert((Capacity & (Capacity - 1)) == 0, "Capacity must be power of 2");

public:
    SPSCRingBuffer() : head_(0), tail_(0) {}

    // Producer: try to push an item. Returns false if full.
    bool push(const T& item) {
        size_t head = head_.load(std::memory_order_relaxed);
        size_t next = (head + 1) & (Capacity - 1);
        if (next == tail_.load(std::memory_order_acquire)) return false; // full
        buffer_[head] = item;
        head_.store(next, std::memory_order_release);
        return true;
    }

    // Consumer: try to pop an item. Returns false if empty.
    bool pop(T& item) {
        size_t tail = tail_.load(std::memory_order_relaxed);
        if (tail == head_.load(std::memory_order_acquire)) return false; // empty
        item = buffer_[tail];
        tail_.store((tail + 1) & (Capacity - 1), std::memory_order_release);
        return true;
    }

    bool empty() const {
        return head_.load(std::memory_order_acquire) == tail_.load(std::memory_order_acquire);
    }

    size_t size() const {
        size_t h = head_.load(std::memory_order_acquire);
        size_t t = tail_.load(std::memory_order_acquire);
        return (h - t + Capacity) & (Capacity - 1);
    }

private:
    std::array<T, Capacity> buffer_;
    alignas(64) std::atomic<size_t> head_;
    alignas(64) std::atomic<size_t> tail_;
};

// Double-buffer for publishing complex snapshots atomically
// Writer writes to inactive buffer, then swaps the active index.
// Reader reads from active buffer.
template <typename T>
class AtomicSnapshot {
public:
    AtomicSnapshot() : active_(0) {}

    // Writer: get reference to inactive buffer, fill it, then publish
    void publish(const T& data) {
        size_t inactive = 1 - active_.load(std::memory_order_acquire);
        buffers_[inactive] = data;
        active_.store(inactive, std::memory_order_release);
    }

    // Reader: read the active snapshot
    T read() const {
        size_t idx = active_.load(std::memory_order_acquire);
        return buffers_[idx];
    }

private:
    std::array<T, 2> buffers_;
    std::atomic<size_t> active_;
};

} // namespace alrc
