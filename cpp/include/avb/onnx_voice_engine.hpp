#pragma once

#include "avb/dsp_pipeline.hpp"
#include "avb/voice_engine.hpp"

#include <memory>
#include <string>

namespace avb {

// Cross-platform ONNX Runtime neural voice conversion engine.
// Uses the EXACT same 3-model fixed-shape tensor contract as TensorRtVoiceEngine:
//   - content_encoder.onnx: "audio_16k" [1, T16] -> "feats" [1, F, C]
//   - rmvpe.onnx:           "audio_16k" [1, T16] -> "f0_hz" [1, F]
//   - vocoder_48k.onnx:     "feats", "f0_hz", "formant_shift" [1] -> "audio_48k" [1, T48]
// Runs on macOS (Apple Silicon CoreML / CPU) for real neural testing before exporting
// the exact same ONNX files to TensorRT sm_120 on Windows RTX 5070 Ti.
class OnnxVoiceEngine final : public IVoiceEngine {
public:
    OnnxVoiceEngine();
    ~OnnxVoiceEngine() override;

    OnnxVoiceEngine(const OnnxVoiceEngine&) = delete;
    OnnxVoiceEngine& operator=(const OnnxVoiceEngine&) = delete;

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
    std::string BackendName() const override { return "ONNXRuntime-CrossPlatform"; }

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace avb
