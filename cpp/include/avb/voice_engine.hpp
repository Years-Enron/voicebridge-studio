#pragma once

#include "avb/types.hpp"

#include <cstddef>
#include <string>

namespace avb {

// Broadcast-inspired stateful audio effect contract.
// Mirrors NvAFX_Load / NvAFX_Run / NvAFX_Reset semantics:
// - Fixed frame size validated at Load()
// - Internal temporal state persists across RunHop() calls
// - Reset() flushes state cleanly on device switch, silence gap, or underrun
class IVoiceEngine {
public:
    virtual ~IVoiceEngine() = default;

    virtual bool Load(const VoiceProfileConfig& config, std::string& out_error) = 0;

    // Processes one sliding context window at 48 kHz (input_window) and writes
    // a synthesized candidate segment (out_candidate, length >= hop + overlap + search)
    // ready for SOLA stitching.
    virtual bool RunWindow(
        const float* input_window_48k,
        size_t input_window_len,
        const float* input_window_16k,
        size_t input_window_16k_len,
        float* out_candidate_48k,
        size_t out_candidate_len,
        std::string& out_error) = 0;

    virtual void UpdateTuning(const AnimeVoiceTuning& tuning) = 0;
    virtual void Reset() = 0;
    virtual std::string BackendName() const = 0;
};

// Zero-dependency dry/passthrough engine used for loopback latency measurement,
// WASAPI routing verification, and CI checks before TensorRT engines are generated.
class PassthroughVoiceEngine final : public IVoiceEngine {
public:
    bool Load(const VoiceProfileConfig& config, std::string& out_error) override;
    bool RunWindow(
        const float* input_window_48k,
        size_t input_window_len,
        const float* input_window_16k,
        size_t input_window_16k_len,
        float* out_candidate_48k,
        size_t out_candidate_len,
        std::string& out_error) override;
    void UpdateTuning(const AnimeVoiceTuning& tuning) override;
    void Reset() override;
    std::string BackendName() const override { return "PassthroughLoopback"; }

private:
    VoiceProfileConfig cfg_{};
    bool loaded_ = false;
};

} // namespace avb
