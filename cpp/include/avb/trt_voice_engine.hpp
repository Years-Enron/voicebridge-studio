#pragma once

#include "avb/dsp_pipeline.hpp"
#include "avb/voice_engine.hpp"

#include <memory>
#include <string>

namespace avb {

// TensorRT 10.8+ FP16 streaming voice conversion backend targeting RTX 5070 Ti (sm_120).
// Borrows Broadcast's runtime discipline:
// - Verifies GPU compute capability against expected_gpu_sm before engine deserialization
// - Pre-allocates pinned host buffers + GPU device buffers once in Load() (zero runtime alloc)
// - Executes ContentVec -> RMVPE + AnimePitchMapper -> NSF-HiFiGAN on a dedicated CUDA stream
class TensorRtVoiceEngine final : public IVoiceEngine {
public:
    TensorRtVoiceEngine();
    ~TensorRtVoiceEngine() override;

    TensorRtVoiceEngine(const TensorRtVoiceEngine&) = delete;
    TensorRtVoiceEngine& operator=(const TensorRtVoiceEngine&) = delete;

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
    std::string BackendName() const override { return "TensorRT-FP16-Blackwell"; }

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace avb
