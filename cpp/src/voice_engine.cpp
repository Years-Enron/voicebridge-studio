#include "avb/voice_engine.hpp"
#include "avb/config_loader.hpp"

#include <cstring>

namespace avb {

bool PassthroughVoiceEngine::Load(const VoiceProfileConfig& config, std::string& out_error) {
    auto valid = ValidateConfig(config);
    if (!valid.ok) {
        out_error = valid.error;
        return false;
    }
    cfg_ = config;
    loaded_ = true;
    return true;
}

bool PassthroughVoiceEngine::RunWindow(
    const float* input_window_48k,
    size_t input_window_len,
    const float* /*input_window_16k*/,
    size_t /*input_window_16k_len*/,
    float* out_candidate_48k,
    size_t out_candidate_len,
    std::string& out_error) {
    if (!loaded_) {
        out_error = "PassthroughVoiceEngine::RunWindow called before Load()";
        return false;
    }
    if (input_window_48k == nullptr || out_candidate_48k == nullptr) {
        out_error = "Null audio buffer passed to PassthroughVoiceEngine";
        return false;
    }
    if (input_window_len < out_candidate_len) {
        out_error = "Input window shorter than requested output candidate length";
        return false;
    }

    // Emit the most recent segment from the sliding context window so SOLA & WASAPI latency
    // can be measured end-to-end before TensorRT models are trained/exported.
    const size_t offset = input_window_len - out_candidate_len;
    std::memcpy(out_candidate_48k, input_window_48k + offset, out_candidate_len * sizeof(float));
    return true;
}

void PassthroughVoiceEngine::UpdateTuning(const AnimeVoiceTuning& tuning) {
    cfg_.tuning = tuning;
}

void PassthroughVoiceEngine::Reset() {
    // Stateless dry passthrough.
}

} // namespace avb
