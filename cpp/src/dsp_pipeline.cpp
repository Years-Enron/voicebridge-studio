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
