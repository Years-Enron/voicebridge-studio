#pragma once

#include "avb/dsp_pipeline.hpp"
#include "avb/types.hpp"
#include "avb/voice_engine.hpp"

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace avb {

// Stateful streaming processor implementing Broadcast's core design patterns:
// 1. Fixed io_frame_samples (10 ms) I/O cadence decoupled from hop_samples (20 ms) inference cadence
// 2. Companion VAD gate (inspired by Broadcast ENA-VAD) to skip silent GPU work and prevent breath artifacts
// 3. Sliding 48 kHz + 16 kHz context buffers with zero runtime heap allocations in ProcessHop()
// 4. SOLA phase-aligned stitching + soft peak limiting
// 5. Explicit Reset() to clear temporal state cleanly after device switches or underruns
class StreamingVoiceProcessor {
public:
    StreamingVoiceProcessor(
        const VoiceProfileConfig& config,
        std::unique_ptr<IVoiceEngine> engine);

    bool Initialize(std::string& out_error);

    // Consumes exactly hop_samples (e.g. 960 @ 48 kHz = 20 ms) of mono float32 audio
    // and writes exactly hop_samples of converted audio.
    bool ProcessHop(
        const float* in_hop_48k,
        float* out_hop_48k,
        std::string& out_error);

    void SetBypass(bool bypass) noexcept { bypass_ = bypass; }
    bool IsBypassed() const noexcept { return bypass_; }

    void UpdateTuning(const AnimeVoiceTuning& tuning);
    void Reset() noexcept;

    const VoiceProfileConfig& Config() const noexcept { return cfg_; }
    EngineRuntimeStats Stats() const noexcept { return stats_; }

private:
    VoiceProfileConfig cfg_{};
    std::unique_ptr<IVoiceEngine> engine_;
    VadGate vad_gate_;
    SolaCrossfader sola_;
    Decimator48To16 decimator_;
    HighPassFilter80Hz hpf_;
    SpectralNoiseSuppressor denoiser_;

    std::vector<float> filtered_hop_48k_;
    std::vector<float> window_48k_;
    std::vector<float> window_16k_;
    std::vector<float> hop_16k_;
    std::vector<float> candidate_48k_;
    std::vector<float> wet_hop_48k_;

    bool initialized_ = false;
    bool bypass_ = false;
    bool was_silent_ = true;
    float prev_rms_gain_ = 1.0f;
    EngineRuntimeStats stats_{};
};

} // namespace avb
