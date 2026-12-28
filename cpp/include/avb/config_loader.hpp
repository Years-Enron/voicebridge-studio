#pragma once

#include "avb/types.hpp"

#include <string>

namespace avb {

struct ConfigValidationResult {
    bool ok = false;
    std::string error;
};

ConfigValidationResult ValidateConfig(const VoiceProfileConfig& cfg);

// Minimal dependency-free flat/nested JSON loader tailored to VoiceProfileConfig.
// Rejects unknown malformed syntax, non-finite numbers, and invalid audio parameters.
bool LoadProfileConfigFromFile(
    const std::string& path,
    VoiceProfileConfig& out_config,
    std::string& out_error);

bool ParseProfileConfigJson(
    const std::string& json_text,
    VoiceProfileConfig& out_config,
    std::string& out_error);

} // namespace avb
