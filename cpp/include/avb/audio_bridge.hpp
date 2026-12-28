#pragma once

#include "avb/lock_free_ring.hpp"
#include "avb/types.hpp"

#include <atomic>
#include <memory>
#include <string>
#include <vector>

namespace avb {

struct AudioDeviceInfo {
    std::string id;
    std::string friendly_name;
    bool is_capture = false;
    uint32_t default_sample_rate = 0;
    uint32_t channels = 0;
};

// Cross-platform real-time audio bridge:
// - macOS: CoreAudio HAL AudioUnit (AUHAL) @ 48 kHz Float32 (zero-alloc real-time callback)
// - Windows: WASAPI event-driven shared mode with MMCSS "Pro Audio" priority
// Both backends interact strictly through LockFreeRingBuffer so audio callbacks never block.
class AudioBridge {
public:
    AudioBridge();
    ~AudioBridge();

    AudioBridge(const AudioBridge&) = delete;
    AudioBridge& operator=(const AudioBridge&) = delete;

    static std::vector<AudioDeviceInfo> ListDevices(std::string& out_error);
    static std::string PlatformBackendName();

    bool Start(
        const AudioRoutingConfig& routing,
        uint32_t sample_rate,
        LockFreeRingBuffer* capture_ring,
        LockFreeRingBuffer* render_ring,
        std::atomic<uint64_t>* overrun_counter,
        std::atomic<uint64_t>* underrun_counter,
        std::string& out_error);

    void Stop() noexcept;
    bool IsRunning() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace avb
