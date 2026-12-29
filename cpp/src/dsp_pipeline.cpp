#include "avb/dsp_pipeline.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace avb {

namespace {
constexpr float kPi = 3.14159265358979323846f;
constexpr float kMinRms = 1e-6f;
} // namespace

float ComputeRmsDbfs(const float* samples, size_t count) noexcept {
    if (samples == nullptr || count == 0) {
        return -120.0f;
    }
    double sum_sq = 0.0;
    for (size_t i = 0; i < count; ++i) {
        const float s = samples[i];
        if (!std::isfinite(s)) {
            return -120.0f;
        }
        sum_sq += static_cast<double>(s) * static_cast<double>(s);
    }
    const double rms = std::sqrt(sum_sq / static_cast<double>(count));
    if (rms <= static_cast<double>(kMinRms)) {
        return -120.0f;
    }
    return static_cast<float>(20.0 * std::log10(rms));
}

VadGate::VadGate(const VadGateConfig& cfg, uint32_t sample_rate)
    : cfg_(cfg), sample_rate_(sample_rate > 0 ? sample_rate : kBroadcastSampleRate) {}

bool VadGate::ProcessFrame(const float* samples, size_t count, float& out_gain) noexcept {
    const float dbfs = ComputeRmsDbfs(samples, count);
    const uint32_t hangover_total =
        static_cast<uint32_t>((static_cast<uint64_t>(cfg_.hangover_ms) * sample_rate_) / 1000ULL);

    if (dbfs >= cfg_.open_threshold_dbfs) {
        gate_open_ = true;
        hangover_samples_remaining_ = hangover_total;
    } else if (gate_open_) {
        if (dbfs >= cfg_.close_threshold_dbfs) {
            hangover_samples_remaining_ = hangover_total;
        } else if (hangover_samples_remaining_ > count) {
            hangover_samples_remaining_ -= static_cast<uint32_t>(count);
        } else {
            hangover_samples_remaining_ = 0;
            gate_open_ = false;
        }
    }

    if (gate_open_) {
        current_gain_ = 1.0f;
    } else {
        const float frame_ms = (static_cast<float>(count) * 1000.0f) / static_cast<float>(sample_rate_);
        const float decay = std::exp(-frame_ms / std::max(cfg_.release_ms, 1.0f));
        current_gain_ *= decay;
        if (current_gain_ < 1e-4f) {
            current_gain_ = 0.0f;
        }
    }

    out_gain = current_gain_;
    return gate_open_ || current_gain_ > 0.0f;
}

void VadGate::Reset() noexcept {
    gate_open_ = false;
    hangover_samples_remaining_ = 0;
    current_gain_ = 0.0f;
}

AnimePitchMapper::AnimePitchMapper(const AnimeVoiceTuning& tuning) : tuning_(tuning) {}

void AnimePitchMapper::UpdateTuning(const AnimeVoiceTuning& tuning) noexcept {
    tuning_ = tuning;
}

void AnimePitchMapper::Reset() noexcept {
    running_log_f0_center_ = 0.0f;
    has_center_ = false;
}

void AnimePitchMapper::TransformF0(
    const float* in_f0_hz,
    float* out_f0_hz,
    size_t count) noexcept {
    if (in_f0_hz == nullptr || out_f0_hz == nullptr || count == 0) {
        return;
    }

    const float shift_log2 = tuning_.pitch_shift_semitones / 12.0f;
    const float var_scale = tuning_.f0_variance_scale;

    for (size_t i = 0; i < count; ++i) {
        const float f0 = in_f0_hz[i];
        if (!std::isfinite(f0) || f0 <= 0.0f) {
            out_f0_hz[i] = 0.0f;
            continue;
        }

        const float log_f0 = std::log2(f0);
        if (!has_center_) {
            running_log_f0_center_ = log_f0;
            has_center_ = true;
        } else {
            // Slow exponential tracker for speaker baseline pitch so prosody variance
            // scales around natural speaking center without drifting wildly on giggles.
            running_log_f0_center_ = 0.992f * running_log_f0_center_ + 0.008f * log_f0;
        }

        const float delta = (log_f0 - running_log_f0_center_) * var_scale;
        const float mapped_log_f0 = running_log_f0_center_ + delta + shift_log2;
        const float mapped_hz = std::exp2(mapped_log_f0);
        out_f0_hz[i] = std::clamp(mapped_hz, tuning_.f0_min_hz, tuning_.f0_max_hz);
    }

    // 3-point median filter across consecutive voiced frames (removes RMVPE micro-jitter)
    if (count >= 3) {
        float prev_raw = out_f0_hz[0];
        for (size_t i = 1; i + 1 < count; ++i) {
            const float cur_raw = out_f0_hz[i];
            const float next_raw = out_f0_hz[i + 1];
            if (prev_raw > 0.0f && cur_raw > 0.0f && next_raw > 0.0f) {
                const float lo = std::min(prev_raw, next_raw);
                const float hi = std::max(prev_raw, next_raw);
                out_f0_hz[i] = std::clamp(cur_raw, lo, hi);
            }
            prev_raw = cur_raw;
        }
    }
}

SolaCrossfader::SolaCrossfader(size_t overlap_samples, size_t search_samples)
    : overlap_samples_(overlap_samples),
      search_samples_(search_samples),
      prev_tail_(overlap_samples, 0.0f),
      fade_in_(overlap_samples, 0.0f),
      fade_out_(overlap_samples, 0.0f) {
    for (size_t i = 0; i < overlap_samples_; ++i) {
        const float t = (overlap_samples_ > 1)
                            ? static_cast<float>(i) / static_cast<float>(overlap_samples_ - 1)
                            : 1.0f;
        const float s = std::sin(0.5f * kPi * t);
        const float c = std::cos(0.5f * kPi * t);
        fade_in_[i] = s * s;
        fade_out_[i] = c * c;
    }
}

bool SolaCrossfader::StitchHop(
    const float* candidate,
    size_t candidate_len,
    size_t hop_samples,
    float* out_hop) noexcept {
    if (candidate == nullptr || out_hop == nullptr || hop_samples == 0 || overlap_samples_ == 0) {
        return false;
    }
    if (candidate_len < hop_samples + overlap_samples_ + search_samples_) {
        return false;
    }

    size_t best_lag = 0;
    if (has_prev_tail_ && search_samples_ > 0) {
        double prev_energy = 1e-12;
        for (size_t i = 0; i < overlap_samples_; ++i) {
            prev_energy += static_cast<double>(prev_tail_[i]) * static_cast<double>(prev_tail_[i]);
        }

        double best_score = -1e30;
        for (size_t lag = 0; lag <= search_samples_; ++lag) {
            double dot = 0.0;
            double cand_energy = 1e-12;
            const float* seg = candidate + lag;
            for (size_t i = 0; i < overlap_samples_; ++i) {
                const double c = static_cast<double>(seg[i]);
                dot += static_cast<double>(prev_tail_[i]) * c;
                cand_energy += c * c;
            }
            const double score = dot / std::sqrt(prev_energy * cand_energy);
            if (score > best_score) {
                best_score = score;
                best_lag = lag;
            }
        }
    }

    last_best_lag_ = best_lag;
    const float* aligned = candidate + best_lag;

    if (!has_prev_tail_) {
        std::memcpy(out_hop, aligned, hop_samples * sizeof(float));
        has_prev_tail_ = true;
    } else {
        const size_t blend = std::min(overlap_samples_, hop_samples);
        for (size_t i = 0; i < blend; ++i) {
            out_hop[i] = prev_tail_[i] * fade_out_[i] + aligned[i] * fade_in_[i];
        }
        if (hop_samples > blend) {
            std::memcpy(out_hop + blend, aligned + blend, (hop_samples - blend) * sizeof(float));
        }
    }

    // Store next overlap tail immediately following the emitted hop.
    std::memcpy(prev_tail_.data(), aligned + hop_samples, overlap_samples_ * sizeof(float));
    return true;
}

void SolaCrossfader::Reset() noexcept {
    std::fill(prev_tail_.begin(), prev_tail_.end(), 0.0f);
    has_prev_tail_ = false;
    last_best_lag_ = 0;
}

Decimator48To16::Decimator48To16()
    : taps_(kNumTaps, 0.0f), history_(kNumTaps - 1, 0.0f) {
    // Windowed-sinc low-pass filter with cutoff slightly below Nyquist/3 (7.2 kHz @ 48 kHz)
    constexpr float fc = 7200.0f / 48000.0f;
    const int half = static_cast<int>(kNumTaps / 2);
    double sum = 0.0;
    for (size_t n = 0; n < kNumTaps; ++n) {
        const int k = static_cast<int>(n) - half;
        const double sinc = (k == 0)
                                ? 2.0 * fc
                                : std::sin(2.0 * kPi * fc * k) / (kPi * k);
        const double window = 0.54 - 0.46 * std::cos(2.0 * kPi * static_cast<double>(n) /
                                                     static_cast<double>(kNumTaps - 1));
        taps_[n] = static_cast<float>(sinc * window);
        sum += taps_[n];
    }
    for (float& tap : taps_) {
        tap = static_cast<float>(tap / sum);
    }
}

size_t Decimator48To16::Process(const float* in_48k, size_t in_count, float* out_16k) noexcept {
    if (in_48k == nullptr || out_16k == nullptr || in_count == 0 || (in_count % 3) != 0) {
        return 0;
    }

    const size_t hist_len = history_.size();
    size_t out_idx = 0;

    for (size_t i = 0; i < in_count; i += 3) {
        // Compute FIR output at sample index (i + 2)
        const size_t center = i + 2;
        double acc = 0.0;
        for (size_t t = 0; t < kNumTaps; ++t) {
            float sample = 0.0f;
            if (center >= t) {
                sample = in_48k[center - t];
            } else {
                const size_t back = t - center;
                if (back <= hist_len) {
                    sample = history_[hist_len - back];
                }
            }
            if (std::isfinite(sample)) {
                acc += static_cast<double>(taps_[t]) * static_cast<double>(sample);
            }
        }
        out_16k[out_idx++] = static_cast<float>(acc);
    }

    if (in_count >= hist_len) {
        std::memcpy(history_.data(), in_48k + (in_count - hist_len), hist_len * sizeof(float));
    } else {
        const size_t keep = hist_len - in_count;
        std::memmove(history_.data(), history_.data() + in_count, keep * sizeof(float));
        std::memcpy(history_.data() + keep, in_48k, in_count * sizeof(float));
    }

    return out_idx;
}

void Decimator48To16::Reset() noexcept {
    std::fill(history_.begin(), history_.end(), 0.0f);
}

HighPassFilter80Hz::HighPassFilter80Hz(uint32_t sample_rate) {
    const double sr = sample_rate > 0 ? static_cast<double>(sample_rate) : 48000.0;
    const double fc = 80.0;
    const double w0 = 2.0 * static_cast<double>(kPi) * fc / sr;
    const double cos_w0 = std::cos(w0);
    const double sin_w0 = std::sin(w0);
    const double q = 0.7071067811865476; // Butterworth Q = 1/sqrt(2)
    const double alpha = sin_w0 / (2.0 * q);
    const double a0 = 1.0 + alpha;

    b0_ = static_cast<float>(((1.0 + cos_w0) * 0.5) / a0);
    b1_ = static_cast<float>((-(1.0 + cos_w0)) / a0);
    b2_ = static_cast<float>(((1.0 + cos_w0) * 0.5) / a0);
    a1_ = static_cast<float>((-2.0 * cos_w0) / a0);
    a2_ = static_cast<float>((1.0 - alpha) / a0);
}

void HighPassFilter80Hz::ProcessInPlace(float* samples, size_t count) noexcept {
    if (samples == nullptr || count == 0) {
        return;
    }
    for (size_t i = 0; i < count; ++i) {
        const float x = std::isfinite(samples[i]) ? samples[i] : 0.0f;
        const float y = b0_ * x + z1_;
        z1_ = b1_ * x - a1_ * y + z2_;
        z2_ = b2_ * x - a2_ * y;
        samples[i] = y;
    }
}

void HighPassFilter80Hz::Reset() noexcept {
    z1_ = 0.0f;
    z2_ = 0.0f;
}

namespace {

void Radix2Fft512(float* re, float* im, const float* cos_tbl, const float* sin_tbl, bool inverse) noexcept {
    constexpr size_t N = 512;
    // Bit-reversal permutation
    size_t j = 0;
    for (size_t i = 1; i < N; ++i) {
        size_t bit = N >> 1;
        while (j & bit) {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if (i < j) {
            std::swap(re[i], re[j]);
            std::swap(im[i], im[j]);
        }
    }
    for (size_t len = 2; len <= N; len <<= 1) {
        const size_t half = len >> 1;
        const size_t stride = N / len;
        for (size_t i = 0; i < N; i += len) {
            for (size_t k = 0; k < half; ++k) {
                const size_t tw = k * stride;
                const float wr = cos_tbl[tw];
                const float wi = inverse ? sin_tbl[tw] : -sin_tbl[tw];
                const float xr = re[i + k + half];
                const float xi = im[i + k + half];
                const float tr = wr * xr - wi * xi;
                const float ti = wr * xi + wi * xr;
                re[i + k + half] = re[i + k] - tr;
                im[i + k + half] = im[i + k] - ti;
                re[i + k] += tr;
                im[i + k] += ti;
            }
        }
    }
    if (inverse) {
        constexpr float inv_n = 1.0f / static_cast<float>(N);
        for (size_t i = 0; i < N; ++i) {
            re[i] *= inv_n;
            im[i] *= inv_n;
        }
    }
}

} // namespace

SpectralNoiseSuppressor::SpectralNoiseSuppressor(float strength)
    : strength_(std::clamp(strength, 0.0f, 1.0f)),
      window_(kFftSize, 0.0f),
      in_ring_(kFftSize, 0.0f),
      out_overlap_(kHopSize, 0.0f),
      out_ready_(kHopSize, 0.0f),
      fft_re_(kFftSize, 0.0f),
      fft_im_(kFftSize, 0.0f),
      smooth_psd_(kNumBins, 1e-6f),
      noise_psd_(kNumBins, 1e-6f),
      prev_gain_(kNumBins, 1.0f),
      prev_post_snr_(kNumBins, 1.0f),
      twiddle_cos_(kFftSize / 2, 0.0f),
      twiddle_sin_(kFftSize / 2, 0.0f) {
    // Periodic sqrt-Hann window satisfies exact COLA (analysis * synthesis = Hann, sum of 50% overlaps = 1.0)
    for (size_t i = 0; i < kFftSize; ++i) {
        const float hann = 0.5f * (1.0f - std::cos(2.0f * kPi * static_cast<float>(i) / static_cast<float>(kFftSize)));
        window_[i] = std::sqrt(std::max(hann, 0.0f));
    }
    for (size_t k = 0; k < kFftSize / 2; ++k) {
        const float ang = 2.0f * kPi * static_cast<float>(k) / static_cast<float>(kFftSize);
        twiddle_cos_[k] = std::cos(ang);
        twiddle_sin_[k] = std::sin(ang);
    }
}

void SpectralNoiseSuppressor::SetStrength(float strength) noexcept {
    strength_ = std::clamp(strength, 0.0f, 1.0f);
}

void SpectralNoiseSuppressor::Reset() noexcept {
    initialized_noise_ = false;
    in_fill_ = 0;
    std::fill(in_ring_.begin(), in_ring_.end(), 0.0f);
    std::fill(out_overlap_.begin(), out_overlap_.end(), 0.0f);
    std::fill(out_ready_.begin(), out_ready_.end(), 0.0f);
    std::fill(smooth_psd_.begin(), smooth_psd_.end(), 1e-6f);
    std::fill(noise_psd_.begin(), noise_psd_.end(), 1e-6f);
    std::fill(prev_gain_.begin(), prev_gain_.end(), 1.0f);
    std::fill(prev_post_snr_.begin(), prev_post_snr_.end(), 1.0f);
}

void SpectralNoiseSuppressor::ProcessFrame256() noexcept {
    for (size_t i = 0; i < kFftSize; ++i) {
        fft_re_[i] = in_ring_[i] * window_[i];
        fft_im_[i] = 0.0f;
    }

    Radix2Fft512(fft_re_.data(), fft_im_.data(), twiddle_cos_.data(), twiddle_sin_.data(), false);

    // Minimum gain floor scales smoothly in dB with strength_ (0.70 -> -18.2 dB, 0.85 -> -22.1 dB, 1.0 -> -26 dB)
    const float gain_floor = std::pow(10.0f, (-26.0f * strength_) / 20.0f);
    const float over_sub = 1.0f + 1.4f * strength_;
    constexpr float kDdAlpha = 0.92f;

    if (!initialized_noise_) {
        // Cap initial bin PSD (~-41 dBFS broadband room floor) so starting mid-speech or on
        // zero-silence WAV clips never poisons the noise estimator with vocal harmonics.
        constexpr float kMaxInitNoiseBinPsd = 0.02f;
        for (size_t k = 0; k < kNumBins; ++k) {
            const float psd = fft_re_[k] * fft_re_[k] + fft_im_[k] * fft_im_[k];
            const float init_p = std::clamp(psd, 1e-8f, kMaxInitNoiseBinPsd);
            smooth_psd_[k] = init_p;
            noise_psd_[k] = init_p;
        }
        initialized_noise_ = true;
    }

    for (size_t k = 0; k < kNumBins; ++k) {
        const float psd = fft_re_[k] * fft_re_[k] + fft_im_[k] * fft_im_[k];
        // Temporally smoothed periodogram suppresses exponential variance of stationary noise bins
        smooth_psd_[k] = 0.65f * smooth_psd_[k] + 0.35f * psd;
        float n_psd = std::max(noise_psd_[k], 1e-8f);

        // Speech Presence Probability (SPP) from smoothed posterior SNR
        const float smooth_gamma = std::min(smooth_psd_[k] / n_psd, 1e4f);
        const float spp = std::clamp((smooth_gamma - 1.8f) / 3.2f, 0.0f, 1.0f);

        // Symmetric tracking during noise-only frames (spp ~ 0); freeze upward drift during speech (spp ~ 1)
        const float alpha_n = 0.88f + 0.118f * spp;
        n_psd = alpha_n * n_psd + (1.0f - alpha_n) * smooth_psd_[k];
        noise_psd_[k] = std::max(n_psd, 1e-8f);

        // Decision-directed a-priori SNR estimate (prevents musical-noise warbling)
        const float gamma = std::min(psd / noise_psd_[k], 1e4f);
        const float inst_xi = std::max(gamma - over_sub, 0.0f);
        const float prev_xi = prev_gain_[k] * prev_gain_[k] * prev_post_snr_[k];
        const float xi = std::max(kDdAlpha * prev_xi + (1.0f - kDdAlpha) * inst_xi, 0.0f);

        // Smooth Wiener spectral gain with dB-scaled floor (no linear leakage cap)
        const float wiener = xi / (xi + 1.0f);
        const float final_gain = std::max(gain_floor, std::pow(std::max(wiener, gain_floor), strength_));

        prev_gain_[k] = final_gain;
        prev_post_snr_[k] = gamma;

        fft_re_[k] *= final_gain;
        fft_im_[k] *= final_gain;
        if (k > 0 && k < kNumBins - 1) {
            fft_re_[kFftSize - k] = fft_re_[k];
            fft_im_[kFftSize - k] = -fft_im_[k];
        }
    }

    Radix2Fft512(fft_re_.data(), fft_im_.data(), twiddle_cos_.data(), twiddle_sin_.data(), true);

    for (size_t i = 0; i < kHopSize; ++i) {
        out_ready_[i] = out_overlap_[i] + fft_re_[i] * window_[i];
        out_overlap_[i] = fft_re_[i + kHopSize] * window_[i + kHopSize];
    }
}

void SpectralNoiseSuppressor::ProcessInPlace(float* samples, size_t count) noexcept {
    if (samples == nullptr || count == 0 || strength_ <= 1e-4f) {
        return;
    }
    for (size_t i = 0; i < count; ++i) {
        const float x = std::isfinite(samples[i]) ? samples[i] : 0.0f;
        in_ring_[kHopSize + in_fill_] = x;
        samples[i] = out_ready_[in_fill_];
        ++in_fill_;
        if (in_fill_ == kHopSize) {
            ProcessFrame256();
            std::memmove(in_ring_.data(), in_ring_.data() + kHopSize, kHopSize * sizeof(float));
            in_fill_ = 0;
        }
    }
}

CepstralVtlpWarper16k::CepstralVtlpWarper16k()
    : window_(kFftSize, 0.0f),
      twiddle_cos_(kFftSize / 2, 0.0f),
      twiddle_sin_(kFftSize / 2, 0.0f),
      re_(kFftSize, 0.0f),
      im_(kFftSize, 0.0f),
      cep_re_(kFftSize, 0.0f),
      cep_im_(kFftSize, 0.0f),
      env_(kNumBins, 1.0f) {
    for (size_t i = 0; i < kFftSize; ++i) {
        window_[i] = 0.5f * (1.0f - std::cos(2.0f * kPi * static_cast<float>(i) / static_cast<float>(kFftSize)));
    }
    for (size_t k = 0; k < kFftSize / 2; ++k) {
        const float ang = 2.0f * kPi * static_cast<float>(k) / static_cast<float>(kFftSize);
        twiddle_cos_[k] = std::cos(ang);
        twiddle_sin_[k] = std::sin(ang);
    }
}

void CepstralVtlpWarper16k::ProcessWindow(
    const float* in_16k,
    float* out_16k,
    size_t count,
    float alpha) noexcept {
    if (in_16k == nullptr || out_16k == nullptr || count == 0) {
        return;
    }
    const float safe_alpha = std::clamp(alpha, 0.85f, 1.20f);
    if (std::fabs(safe_alpha - 1.0f) < 0.015f || count < kFftSize) {
        if (in_16k != out_16k) {
            std::memcpy(out_16k, in_16k, count * sizeof(float));
        }
        return;
    }

    if (norm_acc_.size() < count) {
        norm_acc_.resize(count);
    }
    std::fill(out_16k, out_16k + count, 0.0f);
    std::fill(norm_acc_.begin(), norm_acc_.begin() + static_cast<std::ptrdiff_t>(count), 0.0f);

    const float inv_alpha = 1.0f / safe_alpha;
    const size_t max_bin = kNumBins - 1;

    for (size_t start = 0; start < count; start += kHopSize) {
        for (size_t i = 0; i < kFftSize; ++i) {
            const size_t idx = start + i;
            const float s = (idx < count && std::isfinite(in_16k[idx])) ? in_16k[idx] : 0.0f;
            re_[i] = s * window_[i];
            im_[i] = 0.0f;
        }
        Radix2Fft512(re_.data(), im_.data(), twiddle_cos_.data(), twiddle_sin_.data(), false);

        // Compute log-magnitude spectrum for real cepstrum
        for (size_t k = 0; k < kNumBins; ++k) {
            const float mag = std::sqrt(re_[k] * re_[k] + im_[k] * im_[k] + 1e-12f);
            const float lm = std::log(mag + 1e-6f);
            cep_re_[k] = lm;
            cep_im_[k] = 0.0f;
            if (k > 0 && k < max_bin) {
                cep_re_[kFftSize - k] = lm;
                cep_im_[kFftSize - k] = 0.0f;
            }
        }
        // Inverse FFT -> cepstrum, low-pass lifter -> smooth vocal-tract spectral envelope
        Radix2Fft512(cep_re_.data(), cep_im_.data(), twiddle_cos_.data(), twiddle_sin_.data(), true);
        for (size_t q = kCepLifter; q <= kFftSize - kCepLifter; ++q) {
            cep_re_[q] = 0.0f;
            cep_im_[q] = 0.0f;
        }
        Radix2Fft512(cep_re_.data(), cep_im_.data(), twiddle_cos_.data(), twiddle_sin_.data(), false);

        for (size_t k = 0; k < kNumBins; ++k) {
            env_[k] = std::exp(std::clamp(cep_re_[k], -12.0f, 12.0f));
        }

        // Apply warped envelope ratio `env(k / alpha) / env(k)` preserving original harmonic fine structure & phase
        for (size_t k = 0; k < kNumBins; ++k) {
            const float src_f = static_cast<float>(k) * inv_alpha;
            float warped_e = env_[max_bin] * 0.5f;
            if (src_f < static_cast<float>(max_bin)) {
                const size_t lo = static_cast<size_t>(src_f);
                const float frac = src_f - static_cast<float>(lo);
                warped_e = env_[lo] * (1.0f - frac) + env_[lo + 1] * frac;
            }
            const float gain = std::clamp(warped_e / (env_[k] + 1e-6f), 0.15f, 6.0f);
            re_[k] *= gain;
            im_[k] *= gain;
            if (k > 0 && k < max_bin) {
                re_[kFftSize - k] = re_[k];
                im_[kFftSize - k] = -im_[k];
            }
        }

        Radix2Fft512(re_.data(), im_.data(), twiddle_cos_.data(), twiddle_sin_.data(), true);
        const size_t end = std::min(kFftSize, count - start);
        for (size_t i = 0; i < end; ++i) {
            const float w = window_[i];
            out_16k[start + i] += re_[i] * w;
            norm_acc_[start + i] += w * w;
        }
    }

    for (size_t i = 0; i < count; ++i) {
        if (norm_acc_[i] > 1e-5f) {
            out_16k[i] /= norm_acc_[i];
        } else {
            out_16k[i] = in_16k[i];
        }
    }
}

void ApplyOutputGainAndLimiter(
    float* samples,
    size_t count,
    float gain_db,
    float ceiling) noexcept {
    if (samples == nullptr || count == 0) {
        return;
    }
    const float lin_gain = std::pow(10.0f, gain_db / 20.0f);
    const float safe_ceiling = std::clamp(ceiling, 0.1f, 1.0f);

    for (size_t i = 0; i < count; ++i) {
        float x = samples[i];
        if (!std::isfinite(x)) {
            samples[i] = 0.0f;
            continue;
        }
        x *= lin_gain;
        // Smooth soft-knee saturation approaching [-safe_ceiling, +safe_ceiling]
        samples[i] = safe_ceiling * std::tanh(x / safe_ceiling);
    }
}

} // namespace avb
