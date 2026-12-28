#include "avb/anime_dsp_engine.hpp"
#include "avb/config_loader.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace avb {

namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kTwoPi = 6.28318530717958647692f;

float WrapPhase(float p) noexcept {
    p = std::fmod(p + kPi, kTwoPi);
    if (p < 0.0f) {
        p += kTwoPi;
    }
    return p - kPi;
}

// In-place iterative radix-2 Cooley-Tukey FFT (power-of-two N, zero allocations).
void Radix2Fft(std::vector<std::complex<float>>& a, bool inverse) noexcept {
    const size_t n = a.size();
    for (size_t i = 1, j = 0; i < n; ++i) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) {
            j ^= bit;
        }
        j ^= bit;
        if (i < j) {
            std::swap(a[i], a[j]);
        }
    }

    for (size_t len = 2; len <= n; len <<= 1) {
        const float ang = (inverse ? kTwoPi : -kTwoPi) / static_cast<float>(len);
        const std::complex<float> wlen(std::cos(ang), std::sin(ang));
        for (size_t i = 0; i < n; i += len) {
            std::complex<float> w(1.0f, 0.0f);
            const size_t half = len >> 1;
            for (size_t j = 0; j < half; ++j) {
                const auto u = a[i + j];
                const auto v = a[i + j + half] * w;
                a[i + j] = u + v;
                a[i + j + half] = u - v;
                w *= wlen;
            }
        }
    }

    if (inverse) {
        const float inv_n = 1.0f / static_cast<float>(n);
        for (auto& x : a) {
            x *= inv_n;
        }
    }
}

float SampleLinear(const std::vector<float>& arr, float idx) noexcept {
    if (idx <= 0.0f) {
        return arr[0];
    }
    const size_t last = arr.size() - 1;
    if (idx >= static_cast<float>(last)) {
        return arr[last];
    }
    const size_t i0 = static_cast<size_t>(idx);
    const float frac = idx - static_cast<float>(i0);
    return arr[i0] * (1.0f - frac) + arr[i0 + 1] * frac;
}

} // namespace

bool AnimeDspVoiceEngine::Load(const VoiceProfileConfig& config, std::string& out_error) {
    auto valid = ValidateConfig(config);
    if (!valid.ok) {
        out_error = valid.error;
        return false;
    }

    cfg_ = config;
    hann_.resize(kFftSize);
    for (size_t i = 0; i < kFftSize; ++i) {
        hann_[i] = 0.5f * (1.0f - std::cos(kTwoPi * static_cast<float>(i) / static_cast<float>(kFftSize)));
    }

    fft_buf_.assign(kFftSize, {0.0f, 0.0f});
    cep_buf_.assign(kFftSize, {0.0f, 0.0f});
    mag_.assign(kHalfBins, 0.0f);
    env_.assign(kHalfBins, 1.0f);
    exc_.assign(kHalfBins, 0.0f);
    phase_.assign(kHalfBins, 0.0f);
    prev_phase_.assign(kHalfBins, 0.0f);
    inst_freq_.assign(kHalfBins, 0.0f);
    synth_phase_.assign(kHalfBins, 0.0f);
    warped_mag_.assign(kHalfBins, 0.0f);
    warped_freq_.assign(kHalfBins, 0.0f);

    const size_t seg_len =
        static_cast<size_t>(cfg_.streaming.hop_samples) +
        static_cast<size_t>(cfg_.streaming.sola_overlap_samples) +
        static_cast<size_t>(cfg_.streaming.sola_search_samples) +
        kFftSize * 2;
    ola_accum_.assign(seg_len + kFftSize, 0.0f);
    ola_norm_.assign(seg_len + kFftSize, 0.0f);
    tmp_out_.assign(seg_len, 0.0f);

    loaded_ = true;
    Reset();
    return true;
}

void AnimeDspVoiceEngine::UpdateTuning(const AnimeVoiceTuning& tuning) {
    cfg_.tuning = tuning;
}

void AnimeDspVoiceEngine::Reset() {
    std::fill(prev_phase_.begin(), prev_phase_.end(), 0.0f);
    std::fill(synth_phase_.begin(), synth_phase_.end(), 0.0f);
}

void AnimeDspVoiceEngine::TransformSegment(const float* in, size_t len, float* out) noexcept {
    const float pitch_ratio = std::pow(2.0f, cfg_.tuning.pitch_shift_semitones / 12.0f);
    const float formant_ratio = std::pow(2.0f, cfg_.tuning.formant_shift_semitones / 12.0f);
    const float expected_hop_phase = kTwoPi * static_cast<float>(kStftHop) / static_cast<float>(kFftSize);

    if (ola_accum_.size() < len + kFftSize) {
        ola_accum_.resize(len + kFftSize, 0.0f);
        ola_norm_.resize(len + kFftSize, 0.0f);
    }
    std::fill(ola_accum_.begin(), ola_accum_.begin() + static_cast<std::ptrdiff_t>(len + kFftSize), 0.0f);
    std::fill(ola_norm_.begin(), ola_norm_.begin() + static_cast<std::ptrdiff_t>(len + kFftSize), 0.0f);

    // Local phase continuity per segment (downstream SOLA aligns chunk-to-chunk phase cleanly).
    std::fill(prev_phase_.begin(), prev_phase_.end(), 0.0f);
    std::fill(synth_phase_.begin(), synth_phase_.end(), 0.0f);

    for (size_t pos = 0; pos + kFftSize <= len; pos += kStftHop) {
        for (size_t i = 0; i < kFftSize; ++i) {
            fft_buf_[i] = {in[pos + i] * hann_[i], 0.0f};
        }
        Radix2Fft(fft_buf_, false);

        // 1. Magnitude, phase, and log-magnitude for cepstral formant envelope extraction
        for (size_t k = 0; k < kHalfBins; ++k) {
            const float re = fft_buf_[k].real();
            const float im = fft_buf_[k].imag();
            const float m = std::sqrt(re * re + im * im);
            mag_[k] = m;
            phase_[k] = std::atan2(im, re);
            const float log_m = std::log(m + 1e-6f);
            cep_buf_[k] = {log_m, 0.0f};
            if (k > 0 && k < kHalfBins - 1) {
                cep_buf_[kFftSize - k] = {log_m, 0.0f};
            }
        }

        // 2. Real cepstrum low-quefrency lifter -> smooth vocal-tract formant envelope
        Radix2Fft(cep_buf_, true);
        for (size_t q = kCepstrumLifterOrder; q <= kFftSize - kCepstrumLifterOrder; ++q) {
            cep_buf_[q] = {0.0f, 0.0f};
        }
        // Smooth cosine roll-off near lifter boundary to avoid spectral ringing
        for (size_t q = kCepstrumLifterOrder - 12; q < kCepstrumLifterOrder; ++q) {
            const float t = static_cast<float>(q - (kCepstrumLifterOrder - 12)) / 12.0f;
            const float w = 0.5f * (1.0f + std::cos(kPi * t));
            cep_buf_[q] *= w;
            cep_buf_[kFftSize - q] *= w;
        }
        Radix2Fft(cep_buf_, false);

        for (size_t k = 0; k < kHalfBins; ++k) {
            const float e = std::exp(std::clamp(cep_buf_[k].real(), -16.0f, 8.0f));
            env_[k] = e;
            exc_[k] = mag_[k] / std::max(e, 1e-6f);
        }

        // 3. Compute true instantaneous bin frequency for all analysis bins
        for (size_t k = 1; k < kHalfBins - 1; ++k) {
            const float dphi = WrapPhase(phase_[k] - prev_phase_[k] - static_cast<float>(k) * expected_hop_phase);
            inst_freq_[k] = static_cast<float>(k) * expected_hop_phase + dphi;
            prev_phase_[k] = phase_[k];
        }

        // 4. Inverse-pull spectral warping (eliminates odd-bin holes for female/cartoon up-shifts
        //    AND prevents energy pile-up distortion for deep male/villain down-shifts).
        std::fill(warped_mag_.begin(), warped_mag_.end(), 0.0f);
        std::fill(warped_freq_.begin(), warped_freq_.end(), 0.0f);

        for (size_t dst = 1; dst < kHalfBins - 1; ++dst) {
            const float src_f = static_cast<float>(dst) / pitch_ratio;
            if (src_f >= 1.0f && src_f <= static_cast<float>(kHalfBins - 2)) {
                const float exc_val = SampleLinear(exc_, src_f);
                const float env_src = static_cast<float>(dst) / formant_ratio;
                const float env_val = SampleLinear(env_, env_src);
                const size_t nearest = std::clamp<size_t>(
                    static_cast<size_t>(std::lround(src_f)), 1, kHalfBins - 2);
                warped_mag_[dst] = exc_val * env_val;
                warped_freq_[dst] = inst_freq_[nearest] * pitch_ratio;
            }
        }

        // 5. Adaptive vocal-register tone shaping + Identity Phase-Locking around spectral peaks
        //    (Laroche & Dolson 1999: keeps harmonic sidebands coherent, eliminating phasiness).
        const float pitch_st = cfg_.tuning.pitch_shift_semitones;
        fft_buf_[0] = {0.0f, 0.0f};
        fft_buf_[kHalfBins - 1] = {0.0f, 0.0f};
        for (size_t k = 1; k < kHalfBins - 1; ++k) {
            const float step_phase = (warped_freq_[k] != 0.0f)
                                         ? warped_freq_[k]
                                         : static_cast<float>(k) * expected_hop_phase;
            synth_phase_[k] = WrapPhase(synth_phase_[k] + step_phase);
        }

        // Phase-lock immediate sidebands to local spectral peak so harmonic lobes add constructively
        for (size_t k = 2; k < kHalfBins - 2; ++k) {
            if (warped_mag_[k] > warped_mag_[k - 1] && warped_mag_[k] >= warped_mag_[k + 1]) {
                const float peak_phase = synth_phase_[k];
                synth_phase_[k - 1] = WrapPhase(peak_phase - kPi);
                synth_phase_[k + 1] = WrapPhase(peak_phase + kPi);
            }
        }

        double in_energy = 1e-12;
        double out_energy = 1e-12;
        for (size_t k = 1; k < kHalfBins - 1; ++k) {
            in_energy += static_cast<double>(mag_[k]) * static_cast<double>(mag_[k]);
            const float hz = static_cast<float>(k) * static_cast<float>(cfg_.streaming.sample_rate) /
                             static_cast<float>(kFftSize);
            float tone_gain = 1.0f;
            if (pitch_st > 3.5f && hz > 4200.0f && hz < 9500.0f) {
                tone_gain = 1.15f;
            } else if (pitch_st < -2.5f) {
                if (hz >= 95.0f && hz <= 280.0f) {
                    tone_gain = 1.18f;
                } else if (hz > 7500.0f) {
                    tone_gain = 0.85f;
                }
            }
            const float m = warped_mag_[k] * tone_gain;
            out_energy += static_cast<double>(m) * static_cast<double>(m);
            const std::complex<float> c(m * std::cos(synth_phase_[k]), m * std::sin(synth_phase_[k]));
            fft_buf_[k] = c;
            fft_buf_[kFftSize - k] = std::conj(c);
        }

        // Per-frame spectral RMS energy preservation (prevents loudness drop on large pitch shifts)
        const float energy_makeup = std::clamp(
            static_cast<float>(std::sqrt(in_energy / out_energy)), 0.6f, 2.8f);
        for (size_t k = 1; k < kHalfBins - 1; ++k) {
            fft_buf_[k] *= energy_makeup;
            fft_buf_[kFftSize - k] *= energy_makeup;
        }

        // 5. IFFT + Hann overlap-add
        Radix2Fft(fft_buf_, true);
        for (size_t i = 0; i < kFftSize; ++i) {
            const float w = hann_[i];
            ola_accum_[pos + i] += fft_buf_[i].real() * w;
            ola_norm_[pos + i] += w * w;
        }
    }

    for (size_t i = 0; i < len; ++i) {
        const float denom = ola_norm_[i];
        out[i] = (denom > 1e-4f) ? (ola_accum_[i] / denom) : 0.0f;
    }
}

bool AnimeDspVoiceEngine::RunWindow(
    const float* input_window_48k,
    size_t input_window_len,
    const float* /*input_window_16k*/,
    size_t /*input_window_16k_len*/,
    float* out_candidate_48k,
    size_t out_candidate_len,
    std::string& out_error) {
    if (!loaded_) {
        out_error = "AnimeDspVoiceEngine::RunWindow called before Load()";
        return false;
    }
    if (input_window_48k == nullptr || out_candidate_48k == nullptr) {
        out_error = "Null audio buffer passed to AnimeDspVoiceEngine";
        return false;
    }

    // Pull enough leading/trailing margin around the candidate tail so OLA normalization is flat.
    const size_t margin = kFftSize;
    const size_t seg_len = out_candidate_len + margin * 2;
    if (input_window_len < seg_len) {
        out_error = "Input sliding window too short for AnimeDspVoiceEngine STFT margin";
        return false;
    }

    const size_t src_offset = input_window_len - seg_len;
    if (tmp_out_.size() < seg_len) {
        tmp_out_.resize(seg_len, 0.0f);
    }
    TransformSegment(input_window_48k + src_offset, seg_len, tmp_out_.data());
    std::memcpy(out_candidate_48k, tmp_out_.data() + margin, out_candidate_len * sizeof(float));
    return true;
}

} // namespace avb
