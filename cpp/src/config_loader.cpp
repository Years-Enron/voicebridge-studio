#include "avb/config_loader.hpp"

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <unordered_map>

namespace avb {

namespace {

bool IsFinite(float v) noexcept { return std::isfinite(v); }

// Minimal strict JSON tokenizer for key/value extraction supporting nested objects,
// strings, numbers, booleans, and null. Only used for our profile config files.
class SimpleJsonReader {
public:
    explicit SimpleJsonReader(const std::string& src) : src_(src) {}

    bool ParseRootObject(
        std::unordered_map<std::string, std::string>& out_flat,
        std::string& out_error) {
        SkipWs();
        if (!Consume('{')) {
            out_error = "JSON root must be an object";
            return false;
        }
        if (!ParseObject("", out_flat, out_error)) {
            return false;
        }
        SkipWs();
        if (pos_ != src_.size()) {
            out_error = "Trailing unexpected characters after JSON root object";
            return false;
        }
        return true;
    }

private:
    const std::string& src_;
    size_t pos_ = 0;

    void SkipWs() noexcept {
        while (pos_ < src_.size() &&
               (src_[pos_] == ' ' || src_[pos_] == '\t' || src_[pos_] == '\r' || src_[pos_] == '\n')) {
            ++pos_;
        }
    }

    bool Consume(char ch) noexcept {
        if (pos_ < src_.size() && src_[pos_] == ch) {
            ++pos_;
            return true;
        }
        return false;
    }

    bool ParseString(std::string& out, std::string& out_error) {
        if (!Consume('"')) {
            out_error = "Expected '\"' at byte " + std::to_string(pos_);
            return false;
        }
        out.clear();
        while (pos_ < src_.size()) {
            char c = src_[pos_++];
            if (c == '"') {
                return true;
            }
            if (c == '\\') {
                if (pos_ >= src_.size()) {
                    out_error = "Unterminated escape sequence in JSON string";
                    return false;
                }
                char esc = src_[pos_++];
                switch (esc) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    default:
                        out_error = "Unsupported escape character in JSON string";
                        return false;
                }
            } else {
                out.push_back(c);
            }
        }
        out_error = "Unterminated JSON string";
        return false;
    }

    bool ParsePrimitive(std::string& out, std::string& out_error) {
        size_t start = pos_;
        while (pos_ < src_.size()) {
            char c = src_[pos_];
            if (c == ',' || c == '}' || c == ']' || c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                break;
            }
            ++pos_;
        }
        if (pos_ == start) {
            out_error = "Expected JSON value at byte " + std::to_string(pos_);
            return false;
        }
        out = src_.substr(start, pos_ - start);
        return true;
    }

    bool ParseObject(
        const std::string& prefix,
        std::unordered_map<std::string, std::string>& out_flat,
        std::string& out_error) {
        SkipWs();
        if (Consume('}')) {
            return true;
        }
        while (true) {
            SkipWs();
            std::string key;
            if (!ParseString(key, out_error)) {
                return false;
            }
            SkipWs();
            if (!Consume(':')) {
                out_error = "Expected ':' after key '" + key + "'";
                return false;
            }
            SkipWs();
            const std::string full_key = prefix.empty() ? key : (prefix + "." + key);
            if (pos_ >= src_.size()) {
                out_error = "Unexpected end of JSON after key '" + full_key + "'";
                return false;
            }
            if (src_[pos_] == '{') {
                ++pos_;
                if (!ParseObject(full_key, out_flat, out_error)) {
                    return false;
                }
            } else if (src_[pos_] == '"') {
                std::string val;
                if (!ParseString(val, out_error)) {
                    return false;
                }
                out_flat[full_key] = "str:" + val;
            } else {
                std::string raw;
                if (!ParsePrimitive(raw, out_error)) {
                    return false;
                }
                out_flat[full_key] = "raw:" + raw;
            }
            SkipWs();
            if (Consume('}')) {
                return true;
            }
            if (!Consume(',')) {
                out_error = "Expected ',' or '}' after key '" + full_key + "'";
                return false;
            }
        }
    }
};

bool ReadU32(
    const std::unordered_map<std::string, std::string>& map,
    const std::string& key,
    uint32_t& dst,
    std::string& err) {
    auto it = map.find(key);
    if (it == map.end()) {
        return true;
    }
    if (it->second.rfind("raw:", 0) != 0) {
        err = "Field '" + key + "' must be an unsigned integer";
        return false;
    }
    const std::string raw = it->second.substr(4);
    char* endp = nullptr;
    unsigned long val = std::strtoul(raw.c_str(), &endp, 10);
    if (endp == raw.c_str() || *endp != '\0' || raw[0] == '-') {
        err = "Invalid unsigned integer for '" + key + "': " + raw;
        return false;
    }
    dst = static_cast<uint32_t>(val);
    return true;
}

bool ReadFloat(
    const std::unordered_map<std::string, std::string>& map,
    const std::string& key,
    float& dst,
    std::string& err) {
    auto it = map.find(key);
    if (it == map.end()) {
        return true;
    }
    if (it->second.rfind("raw:", 0) != 0) {
        err = "Field '" + key + "' must be a number";
        return false;
    }
    const std::string raw = it->second.substr(4);
    char* endp = nullptr;
    float val = std::strtof(raw.c_str(), &endp);
    if (endp == raw.c_str() || *endp != '\0' || !std::isfinite(val)) {
        err = "Invalid finite float for '" + key + "': " + raw;
        return false;
    }
    dst = val;
    return true;
}

bool ReadString(
    const std::unordered_map<std::string, std::string>& map,
    const std::string& key,
    std::string& dst,
    std::string& err) {
    auto it = map.find(key);
    if (it == map.end()) {
        return true;
    }
    if (it->second.rfind("str:", 0) != 0) {
        err = "Field '" + key + "' must be a string";
        return false;
    }
    dst = it->second.substr(4);
    return true;
}

bool ReadOptionalString(
    const std::unordered_map<std::string, std::string>& map,
    const std::string& key,
    std::optional<std::string>& dst,
    std::string& err) {
    auto it = map.find(key);
    if (it == map.end()) {
        return true;
    }
    if (it->second == "raw:null") {
        dst = std::nullopt;
        return true;
    }
    if (it->second.rfind("str:", 0) != 0) {
        err = "Field '" + key + "' must be a string or null";
        return false;
    }
    const std::string val = it->second.substr(4);
    if (val.empty()) {
        dst = std::nullopt;
    } else {
        dst = val;
    }
    return true;
}

} // namespace

ConfigValidationResult ValidateConfig(const VoiceProfileConfig& cfg) {
    if (cfg.schema_version != kProfileSchemaVersion) {
        return {false, "Unsupported or missing config schema_version; expected 2"};
    }
    if (cfg.profile_name.empty()) {
        return {false, "profile_name must not be empty"};
    }
    if (cfg.streaming.sample_rate != kBroadcastSampleRate) {
        return {false, "streaming.sample_rate must be 48000 Hz to stay locked with NVIDIA Broadcast"};
    }
    if (cfg.streaming.io_frame_samples == 0 || (cfg.streaming.io_frame_samples % 3) != 0) {
        return {false, "streaming.io_frame_samples must be > 0 and divisible by 3 (48k -> 16k decimation)"};
    }
    if (cfg.streaming.hop_samples == 0 || (cfg.streaming.hop_samples % 3) != 0 ||
        (cfg.streaming.hop_samples % cfg.streaming.io_frame_samples) != 0) {
        return {false, "streaming.hop_samples must be a positive multiple of io_frame_samples and 3"};
    }
    if (cfg.streaming.context_samples < cfg.streaming.hop_samples ||
        (cfg.streaming.context_samples % 3) != 0) {
        return {false, "streaming.context_samples must be >= hop_samples and divisible by 3"};
    }
    if ((cfg.streaming.lookahead_samples % 3) != 0) {
        return {false, "streaming.lookahead_samples must be divisible by 3"};
    }
    if (cfg.streaming.sola_overlap_samples == 0 ||
        cfg.streaming.sola_overlap_samples >= cfg.streaming.hop_samples) {
        return {false, "streaming.sola_overlap_samples must be in (0, hop_samples)"};
    }
    if (cfg.streaming.sola_search_samples > cfg.streaming.hop_samples) {
        return {false, "streaming.sola_search_samples must be <= hop_samples"};
    }

    const auto& t = cfg.tuning;
    if (!IsFinite(t.pitch_shift_semitones) || t.pitch_shift_semitones < -24.0f || t.pitch_shift_semitones > 24.0f) {
        return {false, "tuning.pitch_shift_semitones must be within [-24, +24]"};
    }
    if (!IsFinite(t.f0_variance_scale) || t.f0_variance_scale < 0.25f || t.f0_variance_scale > 2.5f) {
        return {false, "tuning.f0_variance_scale must be within [0.25, 2.5]"};
    }
    if (!IsFinite(t.formant_shift_semitones) || t.formant_shift_semitones < -12.0f || t.formant_shift_semitones > 12.0f) {
        return {false, "tuning.formant_shift_semitones must be within [-12, +12]"};
    }
    if (!IsFinite(t.f0_min_hz) || !IsFinite(t.f0_max_hz) || t.f0_min_hz < 30.0f ||
        t.f0_max_hz <= t.f0_min_hz || t.f0_max_hz > 2000.0f) {
        return {false, "tuning.f0_min_hz / f0_max_hz range is invalid"};
    }
    if (!IsFinite(t.index_blend_rate) || t.index_blend_rate < 0.0f || t.index_blend_rate > 1.0f) {
        return {false, "tuning.index_blend_rate must be within [0, 1]"};
    }
    if (!IsFinite(t.protect_voiceless) || t.protect_voiceless < 0.0f || t.protect_voiceless > 0.5f) {
        return {false, "tuning.protect_voiceless must be within [0, 0.5]"};
    }
    if (!IsFinite(t.denoise_strength) || t.denoise_strength < 0.0f || t.denoise_strength > 1.0f) {
        return {false, "tuning.denoise_strength must be within [0, 1]"};
    }
    if (!IsFinite(t.dry_wet_mix) || t.dry_wet_mix < 0.0f || t.dry_wet_mix > 1.0f) {
        return {false, "tuning.dry_wet_mix must be within [0, 1]"};
    }
    if (!IsFinite(t.output_gain_db) || t.output_gain_db < -24.0f || t.output_gain_db > 18.0f) {
        return {false, "tuning.output_gain_db must be within [-24, +18] dB"};
    }
    if (!IsFinite(t.limiter_ceiling) || t.limiter_ceiling <= 0.1f || t.limiter_ceiling > 1.0f) {
        return {false, "tuning.limiter_ceiling must be within (0.1, 1.0]"};
    }

    const auto& v = cfg.vad;
    if (!IsFinite(v.open_threshold_dbfs) || !IsFinite(v.close_threshold_dbfs) ||
        v.close_threshold_dbfs > v.open_threshold_dbfs || v.open_threshold_dbfs > 0.0f ||
        v.close_threshold_dbfs < -100.0f) {
        return {false, "vad thresholds must satisfy -100 <= close <= open <= 0 dBFS"};
    }
    if (!IsFinite(v.release_ms) || v.release_ms <= 0.0f || v.release_ms > 2000.0f) {
        return {false, "vad.release_ms must be within (0, 2000]"};
    }
    return {true, ""};
}

bool ParseProfileConfigJson(
    const std::string& json_text,
    VoiceProfileConfig& out_config,
    std::string& out_error) {
    std::unordered_map<std::string, std::string> kv;
    SimpleJsonReader reader(json_text);
    if (!reader.ParseRootObject(kv, out_error)) {
        return false;
    }

    VoiceProfileConfig cfg{};
    cfg.schema_version = 0; // Require explicit schema_version in JSON
    if (kv.find("schema_version") == kv.end()) {
        out_error = "Missing required config field 'schema_version' (expected 2)";
        return false;
    }
    if (!ReadU32(kv, "schema_version", cfg.schema_version, out_error) ||
        !ReadString(kv, "profile_name", cfg.profile_name, out_error) ||
        !ReadU32(kv, "streaming.sample_rate", cfg.streaming.sample_rate, out_error) ||
        !ReadU32(kv, "streaming.io_frame_samples", cfg.streaming.io_frame_samples, out_error) ||
        !ReadU32(kv, "streaming.hop_samples", cfg.streaming.hop_samples, out_error) ||
        !ReadU32(kv, "streaming.context_samples", cfg.streaming.context_samples, out_error) ||
        !ReadU32(kv, "streaming.lookahead_samples", cfg.streaming.lookahead_samples, out_error) ||
        !ReadU32(kv, "streaming.sola_overlap_samples", cfg.streaming.sola_overlap_samples, out_error) ||
        !ReadU32(kv, "streaming.sola_search_samples", cfg.streaming.sola_search_samples, out_error) ||
        !ReadFloat(kv, "tuning.pitch_shift_semitones", cfg.tuning.pitch_shift_semitones, out_error) ||
        !ReadFloat(kv, "tuning.f0_variance_scale", cfg.tuning.f0_variance_scale, out_error) ||
        !ReadFloat(kv, "tuning.formant_shift_semitones", cfg.tuning.formant_shift_semitones, out_error) ||
        !ReadFloat(kv, "tuning.f0_min_hz", cfg.tuning.f0_min_hz, out_error) ||
        !ReadFloat(kv, "tuning.f0_max_hz", cfg.tuning.f0_max_hz, out_error) ||
        !ReadFloat(kv, "tuning.index_blend_rate", cfg.tuning.index_blend_rate, out_error) ||
        !ReadFloat(kv, "tuning.protect_voiceless", cfg.tuning.protect_voiceless, out_error) ||
        !ReadFloat(kv, "tuning.denoise_strength", cfg.tuning.denoise_strength, out_error) ||
        !ReadFloat(kv, "tuning.dry_wet_mix", cfg.tuning.dry_wet_mix, out_error) ||
        !ReadFloat(kv, "tuning.output_gain_db", cfg.tuning.output_gain_db, out_error) ||
        !ReadFloat(kv, "tuning.limiter_ceiling", cfg.tuning.limiter_ceiling, out_error) ||
        !ReadFloat(kv, "vad.open_threshold_dbfs", cfg.vad.open_threshold_dbfs, out_error) ||
        !ReadFloat(kv, "vad.close_threshold_dbfs", cfg.vad.close_threshold_dbfs, out_error) ||
        !ReadU32(kv, "vad.hangover_ms", cfg.vad.hangover_ms, out_error) ||
        !ReadFloat(kv, "vad.release_ms", cfg.vad.release_ms, out_error) ||
        !ReadOptionalString(kv, "models.content_encoder_engine", cfg.models.content_encoder_engine, out_error) ||
        !ReadOptionalString(kv, "models.f0_extractor_engine", cfg.models.f0_extractor_engine, out_error) ||
        !ReadOptionalString(kv, "models.vocoder_generator_engine", cfg.models.vocoder_generator_engine, out_error) ||
        !ReadOptionalString(kv, "models.metadata_json", cfg.models.metadata_json, out_error) ||
        !ReadString(kv, "models.expected_gpu_sm", cfg.models.expected_gpu_sm, out_error) ||
        !ReadString(kv, "routing.input_device_match", cfg.routing.input_device_match, out_error) ||
        !ReadString(kv, "routing.output_device_match", cfg.routing.output_device_match, out_error)) {
        return false;
    }

    auto valid = ValidateConfig(cfg);
    if (!valid.ok) {
        out_error = valid.error;
        return false;
    }

    out_config = std::move(cfg);
    return true;
}

bool LoadProfileConfigFromFile(
    const std::string& path,
    VoiceProfileConfig& out_config,
    std::string& out_error) {
    std::ifstream file(path);
    if (!file.is_open()) {
        out_error = "Failed to open config file: " + path;
        return false;
    }
    std::ostringstream ss;
    ss << file.rdbuf();
    if (!ParseProfileConfigJson(ss.str(), out_config, out_error)) {
        return false;
    }

    // Resolve relative model paths against CWD first, then config directory, then repo root (parent of configs/).
    namespace fs = std::filesystem;
    const fs::path cfg_dir = fs::path(path).parent_path();
    const auto resolve_opt = [&](std::optional<std::string>& p) {
        if (!p.has_value() || p->empty()) {
            return;
        }
        fs::path fp(*p);
        if (fp.is_absolute() || fs::exists(fp)) {
            return;
        }
        if (!cfg_dir.empty()) {
            fs::path rel_cfg = cfg_dir / fp;
            if (fs::exists(rel_cfg)) {
                *p = rel_cfg.string();
                return;
            }
            fs::path rel_parent = cfg_dir.parent_path() / fp;
            if (fs::exists(rel_parent)) {
                *p = rel_parent.string();
                return;
            }
        }
    };
    resolve_opt(out_config.models.content_encoder_engine);
    resolve_opt(out_config.models.f0_extractor_engine);
    resolve_opt(out_config.models.vocoder_generator_engine);
    resolve_opt(out_config.models.metadata_json);
    return true;
}

} // namespace avb
