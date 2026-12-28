#pragma once

#include "avb/voice_engine.hpp"

#include <complex>
#include <vector>

namespace avb {

// Zero-dependency real-time DSP Anime Female Voice Engine (Phase Vocoder + Cepstral Formant Shifter).
// Enables immediate live auditioning on macOS and Windows before neural RVC/ONNX models are trained:
// - Independently shifts harmonic pitch (pitch_shift_semitones) and vocal-tract formant envelope
//   (formant_shift_semitones) to avoid the naive "chipmunk" distortion.
// - Pre-allocates all FFT/cepstrum buffers in Load() for zero runtime heap allocation.
class AnimeDspVoiceEngine final : public IVoiceEngine {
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
    std::string BackendName() const override { return "AnimeDSP-FormantPhaseVocoder"; }

private:
    static constexpr size_t kFftSize = 1024;
    static constexpr size_t kStftHop = 256;
    static constexpr size_t kHalfBins = kFftSize / 2 + 1;
    static constexpr size_t kCepstrumLifterOrder = 64; // ~1.33 ms @ 48 kHz (separates formant from F0)

    void TransformSegment(const float* in, size_t len, float* out) noexcept;

    VoiceProfileConfig cfg_{};
    bool loaded_ = false;

    std::vector<float> hann_;
    std::vector<std::complex<float>> fft_buf_;
    std::vector<std::complex<float>> cep_buf_;
    std::vector<float> mag_;
    std::vector<float> env_;
    std::vector<float> exc_;
    std::vector<float> phase_;
    std::vector<float> prev_phase_;
    std::vector<float> inst_freq_;
    std::vector<float> synth_phase_;
    std::vector<float> warped_mag_;
    std::vector<float> warped_freq_;
    std::vector<float> ola_accum_;
    std::vector<float> ola_norm_;
    std::vector<float> tmp_out_;
};

} // namespace avb
