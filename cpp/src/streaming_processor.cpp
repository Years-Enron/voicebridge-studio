#include "avb/streaming_processor.hpp"
#include "avb/config_loader.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>

namespace avb {

StreamingVoiceProcessor::StreamingVoiceProcessor(
    const VoiceProfileConfig& config,
    std::unique_ptr<IVoiceEngine> engine)
    : cfg_(config),
      engine_(std::move(engine)),
      vad_gate_(config.vad, config.streaming.sample_rate),
      sola_(config.streaming.sola_overlap_samples, config.streaming.sola_search_samples),
      hpf_(config.streaming.sample_rate),
      denoiser_(config.tuning.denoise_strength) {}

bool StreamingVoiceProcessor::Initialize(std::string& out_error) {
    auto valid = ValidateConfig(cfg_);
    if (!valid.ok) {
        out_error = valid.error;
        return false;
    }
    if (!engine_) {
        out_error = "StreamingVoiceProcessor requires a non-null IVoiceEngine";
        return false;
    }
    if (!engine_->Load(cfg_, out_error)) {
        return false;
    }

    const size_t total_window_48k =
        static_cast<size_t>(cfg_.streaming.context_samples) +
        static_cast<size_t>(cfg_.streaming.hop_samples) +
        static_cast<size_t>(cfg_.streaming.lookahead_samples);
    const size_t total_window_16k = total_window_48k / 3;
    const size_t candidate_len =
        static_cast<size_t>(cfg_.streaming.hop_samples) +
        static_cast<size_t>(cfg_.streaming.sola_overlap_samples) +
        static_cast<size_t>(cfg_.streaming.sola_search_samples);

    filtered_hop_48k_.assign(cfg_.streaming.hop_samples, 0.0f);
    window_48k_.assign(total_window_48k, 0.0f);
    window_16k_.assign(total_window_16k, 0.0f);
    hop_16k_.assign(cfg_.streaming.hop_samples / 3, 0.0f);
    candidate_48k_.assign(candidate_len, 0.0f);
    wet_hop_48k_.assign(cfg_.streaming.hop_samples, 0.0f);

    Reset();
    initialized_ = true;
    return true;
}

bool StreamingVoiceProcessor::ProcessHop(
    const float* in_hop_48k,
    float* out_hop_48k,
    std::string& out_error) {
    if (!initialized_) {
        out_error = "StreamingVoiceProcessor::ProcessHop called before Initialize()";
        return false;
    }
    if (in_hop_48k == nullptr || out_hop_48k == nullptr) {
        out_error = "Null audio buffer in ProcessHop";
        return false;
    }

    const size_t hop48 = cfg_.streaming.hop_samples;
    const size_t hop16 = hop48 / 3;

    // 80 Hz Butterworth HPF + built-in 48 kHz spectral noise suppressor clean room noise & plosives
    // across all GPUs/OSes without needing NVIDIA Broadcast.
    std::memcpy(filtered_hop_48k_.data(), in_hop_48k, hop48 * sizeof(float));
    hpf_.ProcessInPlace(filtered_hop_48k_.data(), hop48);
    denoiser_.ProcessInPlace(filtered_hop_48k_.data(), hop48);
    const float* clean_hop = filtered_hop_48k_.data();

    // Shift rolling 48 kHz window and append clean incoming hop (no allocations).
    std::memmove(
        window_48k_.data(),
        window_48k_.data() + hop48,
        (window_48k_.size() - hop48) * sizeof(float));
    std::memcpy(
        window_48k_.data() + (window_48k_.size() - hop48),
        clean_hop,
        hop48 * sizeof(float));

    // Decimate incoming 48 kHz hop to 16 kHz and shift 16 kHz rolling window.
    decimator_.Process(clean_hop, hop48, hop_16k_.data());
    std::memmove(
        window_16k_.data(),
        window_16k_.data() + hop16,
        (window_16k_.size() - hop16) * sizeof(float));
    std::memcpy(
        window_16k_.data() + (window_16k_.size() - hop16),
        hop_16k_.data(),
        hop16 * sizeof(float));

    ++stats_.frames_processed;
    stats_.last_input_dbfs = ComputeRmsDbfs(clean_hop, hop48);

    if (bypass_) {
        std::memcpy(out_hop_48k, in_hop_48k, hop48 * sizeof(float));
        ApplyOutputGainAndLimiter(
            out_hop_48k, hop48, cfg_.tuning.output_gain_db, cfg_.tuning.limiter_ceiling);
        stats_.last_vad_active = true;
        stats_.last_output_dbfs = ComputeRmsDbfs(out_hop_48k, hop48);
        return true;
    }

    const size_t lookahead = cfg_.streaming.lookahead_samples;
    const size_t aligned_off =
        (window_48k_.size() >= lookahead + hop48) ? (window_48k_.size() - lookahead - hop48) : 0;
    const float* aligned_in = window_48k_.data() + aligned_off;

    float vad_gain = 0.0f;
    const bool voice_active = vad_gate_.ProcessFrame(aligned_in, hop48, vad_gain);
    stats_.last_vad_active = voice_active;
    if (!voice_active) {
        ++stats_.vad_skipped_frames;
        std::fill(out_hop_48k, out_hop_48k + hop48, 0.0f);
        stats_.last_output_dbfs = -120.0f;
        prev_rms_gain_ = 1.0f;
        if (!was_silent_) {
            // Reset temporal stitcher after prolonged silence (Broadcast NvAFX_Reset pattern)
            sola_.Reset();
            engine_->Reset();
            was_silent_ = true;
        }
        return true;
    }
    was_silent_ = false;

    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = engine_->RunWindow(
        window_48k_.data(),
        window_48k_.size(),
        window_16k_.data(),
        window_16k_.size(),
        candidate_48k_.data(),
        candidate_48k_.size(),
        out_error);
    const auto t1 = std::chrono::steady_clock::now();

    if (!ok) {
        return false;
    }

    const double infer_ms =
        std::chrono::duration<double, std::milli>(t1 - t0).count();
    stats_.last_infer_ms = infer_ms;
    stats_.max_infer_ms = std::max(stats_.max_infer_ms, infer_ms);
    const uint64_t active_frames = stats_.frames_processed - stats_.vad_skipped_frames;
    if (active_frames > 0) {
        stats_.avg_infer_ms += (infer_ms - stats_.avg_infer_ms) / static_cast<double>(active_frames);
    }

    if (!sola_.StitchHop(candidate_48k_.data(), candidate_48k_.size(), hop48, wet_hop_48k_.data())) {
        out_error = "SOLA crossfade failed due to invalid candidate dimensions";
        return false;
    }

    // Official RVC change_rms envelope blending (rms_mix_rate=0.25) computed at 20 ms
    // sub-frame resolution (960 samples @ 48 kHz) so syllable onsets right after pauses
    // never get ducked by a stale 160 ms silence gain.
    constexpr size_t kRmsSubFrame = 960;
    constexpr float kRmsMixRate = 0.25f;
    const float wet = std::clamp(cfg_.tuning.dry_wet_mix, 0.0f, 1.0f);
    const float dry = 1.0f - wet;

    for (size_t sub = 0; sub < hop48; sub += kRmsSubFrame) {
        const size_t sub_len = std::min(kRmsSubFrame, hop48 - sub);
        double in_sq = 0.0;
        double wet_sq = 0.0;
        for (size_t i = 0; i < sub_len; ++i) {
            const double a = static_cast<double>(aligned_in[sub + i]);
            const double b = static_cast<double>(wet_hop_48k_[sub + i]);
            in_sq += a * a;
            wet_sq += b * b;
        }
        const float in_rms = static_cast<float>(std::sqrt(in_sq / static_cast<double>(sub_len)));
        const float wet_rms = static_cast<float>(std::sqrt(wet_sq / static_cast<double>(sub_len)));
        float target_rms_gain = 1.0f;
        if (wet_rms > 1e-4f && in_rms > 1e-5f) {
            target_rms_gain = std::clamp(
                std::pow(in_rms / wet_rms, 1.0f - kRmsMixRate), 0.20f, 2.5f);
        }
        const float start_g = prev_rms_gain_;
        prev_rms_gain_ = target_rms_gain;
        const float inv_sub = 1.0f / static_cast<float>(std::max<size_t>(sub_len, 1));
        for (size_t i = 0; i < sub_len; ++i) {
            const float env_g = start_g + (target_rms_gain - start_g) * (static_cast<float>(i) * inv_sub);
            out_hop_48k[sub + i] =
                (wet * wet_hop_48k_[sub + i] * env_g + dry * aligned_in[sub + i]) * vad_gain;
        }
    }

    ApplyOutputGainAndLimiter(
        out_hop_48k, hop48, cfg_.tuning.output_gain_db, cfg_.tuning.limiter_ceiling);
    stats_.last_output_dbfs = ComputeRmsDbfs(out_hop_48k, hop48);
    return true;
}

void StreamingVoiceProcessor::UpdateTuning(const AnimeVoiceTuning& tuning) {
    cfg_.tuning = tuning;
    denoiser_.SetStrength(tuning.denoise_strength);
    if (engine_) {
        engine_->UpdateTuning(tuning);
    }
}

void StreamingVoiceProcessor::Reset() noexcept {
    std::fill(window_48k_.begin(), window_48k_.end(), 0.0f);
    std::fill(window_16k_.begin(), window_16k_.end(), 0.0f);
    std::fill(hop_16k_.begin(), hop_16k_.end(), 0.0f);
    std::fill(candidate_48k_.begin(), candidate_48k_.end(), 0.0f);
    std::fill(wet_hop_48k_.begin(), wet_hop_48k_.end(), 0.0f);
    vad_gate_.Reset();
    sola_.Reset();
    decimator_.Reset();
    hpf_.Reset();
    denoiser_.Reset();
    was_silent_ = true;
    prev_rms_gain_ = 1.0f;
    if (engine_) {
        engine_->Reset();
    }
}

} // namespace avb
