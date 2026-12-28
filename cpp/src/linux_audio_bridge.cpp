#include "avb/audio_bridge.hpp"

#if defined(__linux__)

#include <cstdio>
#include <sstream>
#include <string>

#if defined(AVB_ENABLE_PIPEWIRE)
// Future PipeWire native stream hooks (<pipewire/pipewire.h>) live behind AVB_ENABLE_PIPEWIRE=1.
#endif

namespace avb {

namespace {

std::string RunQuietProbe(const char* cmd) {
    std::string out;
    FILE* fp = popen(cmd, "r");
    if (fp == nullptr) {
        return out;
    }
    char buf[512];
    while (fgets(buf, sizeof(buf), fp) != nullptr) {
        out += buf;
    }
    pclose(fp);
    return out;
}

} // namespace

struct AudioBridge::Impl {
    std::atomic<bool> running{false};
};

AudioBridge::AudioBridge() : impl_(std::make_unique<Impl>()) {}
AudioBridge::~AudioBridge() { Stop(); }

std::string AudioBridge::PlatformBackendName() {
#if defined(AVB_ENABLE_PIPEWIRE)
    return "Linux-PipeWire-Native";
#else
    return "Linux-PipeWire-Reserved";
#endif
}

std::vector<AudioDeviceInfo> AudioBridge::ListDevices(std::string& out_error) {
    std::vector<AudioDeviceInfo> list;
    // Best-effort read-only enumeration via pactl (PipeWire-Pulse / PulseAudio) when available.
    const auto parse_pactl = [&](const char* cmd, bool is_capture) {
        std::istringstream iss(RunQuietProbe(cmd));
        std::string line;
        while (std::getline(iss, line)) {
            std::istringstream ls(line);
            std::string idx, name;
            if (ls >> idx >> name) {
                list.push_back({idx, name, is_capture, kBroadcastSampleRate, is_capture ? 1U : 2U});
            }
        }
    };
    parse_pactl("pactl list short sources 2>/dev/null", true);
    parse_pactl("pactl list short sinks 2>/dev/null", false);

    if (list.empty()) {
        out_error =
            "Linux audio capture/render is currently reserved for PipeWire/ALSA implementation "
            "(no PipeWire-Pulse devices detected via pactl). Offline --in-wav / --benchmark modes work natively.";
    }
    return list;
}

bool AudioBridge::Start(
    const AudioRoutingConfig& /*routing*/,
    uint32_t /*sample_rate*/,
    LockFreeRingBuffer* /*capture_ring*/,
    LockFreeRingBuffer* /*render_ring*/,
    std::atomic<uint64_t>* /*overrun_counter*/,
    std::atomic<uint64_t>* /*underrun_counter*/,
    std::string& out_error) {
    out_error =
        "Linux live PipeWire/ALSA AudioBridge is reserved (not yet wired). "
        "Offline WAV audition (--in-wav / --out-wav), --benchmark, ONNX Runtime, and TensorRT CUDA "
        "work natively on Linux; wire libpipewire-0.3 in cpp/src/linux_audio_bridge.cpp to enable live mic.";
    return false;
}

void AudioBridge::Stop() noexcept {
    impl_->running.store(false, std::memory_order_release);
}

bool AudioBridge::IsRunning() const noexcept {
    return impl_->running.load(std::memory_order_acquire);
}

} // namespace avb

#endif
