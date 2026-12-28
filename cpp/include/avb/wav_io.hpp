#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace avb {

// Minimal bounds-checked RIFF WAV reader/writer (supports PCM16 and IEEE Float32, mono or stereo->mono).
// Enables deterministic real-time streaming evaluation on macOS and Windows without microphone feedback.
bool ReadWavMonoFloat(
    const std::string& path,
    std::vector<float>& out_samples,
    uint32_t& out_sample_rate,
    std::string& out_error);

bool WriteWavMonoPcm16(
    const std::string& path,
    const std::vector<float>& samples,
    uint32_t sample_rate,
    std::string& out_error);

} // namespace avb
