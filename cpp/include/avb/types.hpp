#pragma once

#include <cstdint>
#include <optional>
#include <string>

namespace avb {

inline constexpr uint32_t kProfileSchemaVersion = 2;
inline constexpr uint32_t kBroadcastSampleRate = 48000;
inline constexpr uint32_t kFeatureSampleRate = 16000;
inline constexpr uint32_t kBroadcastFrameSamples = 480; // 10 ms @ 48 kHz (matches typical Broadcast/WASAPI cadence)
inline constexpr uint32_t kMaxSupportedChannels = 2;

struct StreamingGeometry {
    uint32_t sample_rate = kBroadcastSampleRate;
    uint32_t io_frame_samples = kBroadcastFrameSamples;   // 10 ms capture/render tick
    uint32_t hop_samples = 960;                           // 20 ms inference hop
    uint32_t context_samples = 9600;                      // 200 ms rolling history context
    uint32_t lookahead_samples = 960;                     // 20 ms look-ahead window
    uint32_t sola_overlap_samples = 240;                  // 5 ms crossfade window
    uint32_t sola_search_samples = 192;                   // 4 ms phase-alignment search range
};

struct AnimeVoiceTuning {
    float pitch_shift_semitones = 12.0f;   // e.g. male -> anime female (+10 to +14 st)
    float f0_variance_scale = 1.15f;       // slightly expands cartoon intonation expressiveness
    float formant_shift_semitones = 2.0f;  // shorter vocal tract timbre cue (applied in RVC/vocoder conditioning)
    float f0_min_hz = 75.0f;
    float f0_max_hz = 1300.0f;             // higher ceiling than normal speech to keep anime giggles/exclamations intact
    float index_blend_rate = 0.45f;        // retrieval feature mix [0.0, 1.0]
    float protect_voiceless = 0.33f;       // RVC v2 unvoiced consonant protection [0.0, 0.5] (preserves s/sh/t/k/breaths)
    float denoise_strength = 0.70f;        // built-in 48 kHz spectral noise suppression [0.0 = off, 1.0 = max]
    float dry_wet_mix = 1.0f;              // 1.0 = full converted voice, 0.0 = dry input
    float output_gain_db = 0.0f;
    float limiter_ceiling = 0.96f;
};

struct VadGateConfig {
    float open_threshold_dbfs = -42.0f;
    float close_threshold_dbfs = -48.0f;   // hysteresis prevents chatter at word endings
    uint32_t hangover_ms = 180;            // keep gate open across brief syllable pauses
    float release_ms = 40.0f;
};

struct ModelArtifacts {
    // Explicitly optional so "unset" is never confused with a placeholder path.
    std::optional<std::string> content_encoder_engine;
    std::optional<std::string> f0_extractor_engine;
    std::optional<std::string> vocoder_generator_engine;
    std::optional<std::string> metadata_json;
    std::string expected_gpu_sm = "sm_120"; // RTX 5070 Ti Blackwell target
};

struct AudioRoutingConfig {
    std::string input_device_match = "default";
    std::string output_device_match = "CABLE Input"; // VB-Cable or BlackHole 2ch virtual mic
};

struct VoiceProfileConfig {
    uint32_t schema_version = kProfileSchemaVersion;
    std::string profile_name = "voicebridge_default";
    StreamingGeometry streaming{};
    AnimeVoiceTuning tuning{};
    VadGateConfig vad{};
    ModelArtifacts models{};
    AudioRoutingConfig routing{};
};

struct EngineRuntimeStats {
    uint64_t frames_processed = 0;
    uint64_t vad_skipped_frames = 0;
    uint64_t input_overruns = 0;
    uint64_t output_underruns = 0;
    double last_infer_ms = 0.0;
    double max_infer_ms = 0.0;
    double avg_infer_ms = 0.0;
    float last_input_dbfs = -120.0f;
    float last_output_dbfs = -120.0f;
    bool last_vad_active = false;
};

} // namespace avb
