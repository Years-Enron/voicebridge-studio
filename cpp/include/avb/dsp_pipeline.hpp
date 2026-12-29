#pragma once

#include "avb/types.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace avb {

// Computes RMS amplitude in dBFS (returns -120.0f for silence or non-finite inputs).
float ComputeRmsDbfs(const float* samples, size_t count) noexcept;

// Broadcast-inspired companion VAD gate (lightweight RMS + hysteresis + hangover)
// to avoid feeding room silence into the neural vocoder and save RTX GPU cycles.
class VadGate {
public:
    explicit VadGate(const VadGateConfig& cfg, uint32_t sample_rate);

    // Evaluates the frame, updates smooth gain envelope, and returns true if voice is active.
    bool ProcessFrame(const float* samples, size_t count, float& out_gain) noexcept;
    void Reset() noexcept;

private:
    VadGateConfig cfg_;
    uint32_t sample_rate_ = kBroadcastSampleRate;
    bool gate_open_ = false;
    uint32_t hangover_samples_remaining_ = 0;
    float current_gain_ = 0.0f;
};

// Maps extracted source F0 contour (Hz, 0 = unvoiced) to anime character pitch contour.
// Preserves unvoiced frames (0 Hz), applies semitone shift + expressiveness scaling around
// running speaker median, and clamps to anime-safe upper bound (e.g. 1300 Hz).
class AnimePitchMapper {
public:
    explicit AnimePitchMapper(const AnimeVoiceTuning& tuning);

    void TransformF0(
        const float* in_f0_hz,
        float* out_f0_hz,
        size_t count) noexcept;

    void UpdateTuning(const AnimeVoiceTuning& tuning) noexcept;
    void Reset() noexcept;

private:
    AnimeVoiceTuning tuning_;
    float running_log_f0_center_ = 0.0f;
    bool has_center_ = false;
};

// Synchronous Overlap-Add (SOLA) aligner for glitch-free chunk stitching.
// Finds the sub-block lag that maximizes normalized cross-correlation with the previous tail,
// then applies raised-cosine (Hann^2) constant-power crossfade.
class SolaCrossfader {
public:
    SolaCrossfader(size_t overlap_samples, size_t search_samples);

    // candidate must contain at least (hop_samples + overlap_samples + search_samples) samples.
    // Writes exactly hop_samples seamless audio samples to out_hop.
    bool StitchHop(
        const float* candidate,
        size_t candidate_len,
        size_t hop_samples,
        float* out_hop) noexcept;

    size_t LastBestLag() const noexcept { return last_best_lag_; }
    void Reset() noexcept;

private:
    size_t overlap_samples_ = 0;
    size_t search_samples_ = 0;
    size_t last_best_lag_ = 0;
    bool has_prev_tail_ = false;
    std::vector<float> prev_tail_;
    std::vector<float> fade_in_;
    std::vector<float> fade_out_;
};

// 3:1 anti-aliased FIR decimator for 48 kHz -> 16 kHz (ContentVec / RMVPE input).
class Decimator48To16 {
public:
    Decimator48To16();

    // in_count must be a multiple of 3. Writes in_count / 3 samples to out_16k.
    size_t Process(const float* in_48k, size_t in_count, float* out_16k) noexcept;
    void Reset() noexcept;

private:
    static constexpr size_t kNumTaps = 31;
    std::vector<float> taps_;
    std::vector<float> history_;
};

// 2nd-order Butterworth 80 Hz high-pass filter @ 48 kHz.
// Removes desk thumps, plosives, and AC hum before VAD, F0 tracking, and neural VC.
class HighPassFilter80Hz {
public:
    explicit HighPassFilter80Hz(uint32_t sample_rate = kBroadcastSampleRate);
    void ProcessInPlace(float* samples, size_t count) noexcept;
    void Reset() noexcept;

private:
    float b0_ = 1.0f;
    float b1_ = 0.0f;
    float b2_ = 0.0f;
    float a1_ = 0.0f;
    float a2_ = 0.0f;
    float z1_ = 0.0f;
    float z2_ = 0.0f;
};

// Built-in 48 kHz real-time spectral noise suppressor (512-pt FFT, 50% OLA Hann,
// adaptive SPP noise-floor tracker + Decision-Directed Wiener gain).
// Eliminates PC fans, AC hum, keyboard/room hiss with <0.25 ms CPU overhead across all GPUs/OSes.
class SpectralNoiseSuppressor {
public:
    explicit SpectralNoiseSuppressor(float strength = 0.70f);

    void SetStrength(float strength) noexcept;
    float Strength() const noexcept { return strength_; }
    void ProcessInPlace(float* samples, size_t count) noexcept;
    void Reset() noexcept;

private:
    static constexpr size_t kFftSize = 512;
    static constexpr size_t kHopSize = 256;
    static constexpr size_t kNumBins = kFftSize / 2 + 1;

    void ProcessFrame256() noexcept;

    float strength_ = 0.70f;
    bool initialized_noise_ = false;
    size_t in_fill_ = 0;

    std::vector<float> window_;
    std::vector<float> in_ring_;
    std::vector<float> out_overlap_;
    std::vector<float> out_ready_;
    std::vector<float> fft_re_;
    std::vector<float> fft_im_;
    std::vector<float> smooth_psd_;
    std::vector<float> noise_psd_;
    std::vector<float> prev_gain_;
    std::vector<float> prev_post_snr_;
    std::vector<float> twiddle_cos_;
    std::vector<float> twiddle_sin_;
};

// Pre-ContentVec 16 kHz cepstral Vocal-Tract Length Perturbation (VTLP) formant pre-aligner.
// Warps ONLY the smooth spectral envelope (lifter=18) while leaving pitch harmonics & phase intact,
// eliminating cross-gender male->female vocal-tract resonance leakage before ContentVec-768 (< 0.5 ms).
class CepstralVtlpWarper16k {
public:
    CepstralVtlpWarper16k();

    // Warps `in_16k[0..count)` into `out_16k[0..count)` with frequency scale `alpha` (1.0 = bypass).
    void ProcessWindow(const float* in_16k, float* out_16k, size_t count, float alpha) noexcept;

private:
    static constexpr size_t kFftSize = 512;
    static constexpr size_t kHopSize = 128;
    static constexpr size_t kNumBins = kFftSize / 2 + 1;
    static constexpr size_t kCepLifter = 18;

    std::vector<float> window_;
    std::vector<float> twiddle_cos_;
    std::vector<float> twiddle_sin_;
    std::vector<float> re_;
    std::vector<float> im_;
    std::vector<float> cep_re_;
    std::vector<float> cep_im_;
    std::vector<float> env_;
    std::vector<float> norm_acc_;
};

// Soft tanh peak limiter + gain stage ensuring finite [-ceiling, +ceiling] output.
void ApplyOutputGainAndLimiter(
    float* samples,
    size_t count,
    float gain_db,
    float ceiling) noexcept;

} // namespace avb
