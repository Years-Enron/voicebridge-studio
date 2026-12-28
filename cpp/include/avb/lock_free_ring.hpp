#pragma once

#include <atomic>
#include <cstddef>
#include <cstring>
#include <vector>

namespace avb {

// Wait-free Single-Producer Single-Consumer (SPSC) audio sample ring buffer.
// Mirrors Broadcast's real-time boundary: audio callbacks never allocate or block on mutexes.
class LockFreeRingBuffer {
public:
    explicit LockFreeRingBuffer(size_t min_capacity_samples) {
        size_t cap = 1024;
        while (cap < min_capacity_samples) {
            cap <<= 1;
        }
        buffer_.assign(cap, 0.0f);
        mask_ = cap - 1;
    }

    size_t Capacity() const noexcept { return buffer_.size(); }

    size_t AvailableToRead() const noexcept {
        const size_t w = write_pos_.load(std::memory_order_acquire);
        const size_t r = read_pos_.load(std::memory_order_relaxed);
        return w - r;
    }

    size_t AvailableToWrite() const noexcept {
        const size_t r = read_pos_.load(std::memory_order_acquire);
        const size_t w = write_pos_.load(std::memory_order_relaxed);
        return buffer_.size() - (w - r);
    }

    // Returns exact number of samples written (either count or 0 when atomic frame semantics requested).
    size_t Push(const float* data, size_t count) noexcept {
        if (data == nullptr || count == 0) {
            return 0;
        }
        const size_t avail = AvailableToWrite();
        const size_t to_write = (count <= avail) ? count : avail;
        if (to_write == 0) {
            return 0;
        }

        const size_t w = write_pos_.load(std::memory_order_relaxed);
        const size_t idx = w & mask_;
        const size_t first = std::min(to_write, buffer_.size() - idx);
        std::memcpy(buffer_.data() + idx, data, first * sizeof(float));
        if (to_write > first) {
            std::memcpy(buffer_.data(), data + first, (to_write - first) * sizeof(float));
        }

        write_pos_.store(w + to_write, std::memory_order_release);
        return to_write;
    }

    // All-or-nothing frame read: prevents partial reads from desyncing audio frames.
    bool PopExact(float* out, size_t count) noexcept {
        if (out == nullptr || count == 0) {
            return false;
        }
        if (AvailableToRead() < count) {
            return false;
        }

        const size_t r = read_pos_.load(std::memory_order_relaxed);
        const size_t idx = r & mask_;
        const size_t first = std::min(count, buffer_.size() - idx);
        std::memcpy(out, buffer_.data() + idx, first * sizeof(float));
        if (count > first) {
            std::memcpy(out + first, buffer_.data(), (count - first) * sizeof(float));
        }

        read_pos_.store(r + count, std::memory_order_release);
        return true;
    }

    void Reset() noexcept {
        read_pos_.store(0, std::memory_order_relaxed);
        write_pos_.store(0, std::memory_order_release);
    }

private:
    std::vector<float> buffer_;
    size_t mask_ = 0;

    alignas(64) std::atomic<size_t> read_pos_{0};
    alignas(64) std::atomic<size_t> write_pos_{0};
};

} // namespace avb
