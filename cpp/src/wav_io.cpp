#include "avb/wav_io.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>

namespace avb {

namespace {

uint16_t ReadLe16(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

uint32_t ReadLe32(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

void WriteLe16(std::ofstream& os, uint16_t v) {
    uint8_t b[2] = {static_cast<uint8_t>(v & 0xFF), static_cast<uint8_t>((v >> 8) & 0xFF)};
    os.write(reinterpret_cast<const char*>(b), 2);
}

void WriteLe32(std::ofstream& os, uint32_t v) {
    uint8_t b[4] = {
        static_cast<uint8_t>(v & 0xFF),
        static_cast<uint8_t>((v >> 8) & 0xFF),
        static_cast<uint8_t>((v >> 16) & 0xFF),
        static_cast<uint8_t>((v >> 24) & 0xFF)};
    os.write(reinterpret_cast<const char*>(b), 4);
}

} // namespace

bool ReadWavMonoFloat(
    const std::string& path,
    std::vector<float>& out_samples,
    uint32_t& out_sample_rate,
    std::string& out_error) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        out_error = "Failed to open WAV file: " + path;
        return false;
    }
    const std::streamsize sz = ifs.tellg();
    if (sz < 44) {
        out_error = "WAV file too small: " + path;
        return false;
    }
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    ifs.seekg(0, std::ios::beg);
    if (!ifs.read(reinterpret_cast<char*>(buf.data()), sz)) {
        out_error = "Failed to read WAV file: " + path;
        return false;
    }
    if (std::memcmp(buf.data(), "RIFF", 4) != 0 || std::memcmp(buf.data() + 8, "WAVE", 4) != 0) {
        out_error = "Invalid RIFF/WAVE header: " + path;
        return false;
    }

    uint16_t audio_format = 0;
    uint16_t channels = 0;
    uint32_t sample_rate = 0;
    uint16_t bits_per_sample = 0;
    const uint8_t* data_ptr = nullptr;
    uint32_t data_size = 0;

    size_t pos = 12;
    while (pos + 8 <= buf.size()) {
        const uint32_t chunk_size = ReadLe32(buf.data() + pos + 4);
        const size_t body = pos + 8;
        if (body + chunk_size > buf.size()) {
            out_error = "Truncated WAV chunk in " + path;
            return false;
        }
        if (std::memcmp(buf.data() + pos, "fmt ", 4) == 0 && chunk_size >= 16) {
            audio_format = ReadLe16(buf.data() + body + 0);
            channels = ReadLe16(buf.data() + body + 2);
            sample_rate = ReadLe32(buf.data() + body + 4);
            bits_per_sample = ReadLe16(buf.data() + body + 14);
        } else if (std::memcmp(buf.data() + pos, "data", 4) == 0) {
            data_ptr = buf.data() + body;
            data_size = chunk_size;
        }
        pos = body + chunk_size + (chunk_size & 1U);
    }

    if (data_ptr == nullptr || channels == 0 || sample_rate == 0) {
        out_error = "Missing fmt/data chunks in WAV file: " + path;
        return false;
    }
    const bool is_pcm16 = (audio_format == 1 && bits_per_sample == 16);
    const bool is_f32 = (audio_format == 3 && bits_per_sample == 32);
    if (!is_pcm16 && !is_f32) {
        out_error = "Only PCM16 or IEEE Float32 WAV files are supported";
        return false;
    }

    const size_t bytes_per_sample = bits_per_sample / 8;
    const size_t frame_bytes = bytes_per_sample * channels;
    const size_t num_frames = data_size / frame_bytes;
    out_samples.resize(num_frames);

    const float inv_ch = 1.0f / static_cast<float>(channels);
    for (size_t i = 0; i < num_frames; ++i) {
        float acc = 0.0f;
        for (uint16_t c = 0; c < channels; ++c) {
            const uint8_t* p = data_ptr + i * frame_bytes + c * bytes_per_sample;
            if (is_pcm16) {
                const int16_t s = static_cast<int16_t>(ReadLe16(p));
                acc += static_cast<float>(s) / 32768.0f;
            } else {
                float f = 0.0f;
                std::memcpy(&f, p, sizeof(float));
                acc += std::isfinite(f) ? f : 0.0f;
            }
        }
        out_samples[i] = acc * inv_ch;
    }
    out_sample_rate = sample_rate;
    return true;
}

bool WriteWavMonoPcm16(
    const std::string& path,
    const std::vector<float>& samples,
    uint32_t sample_rate,
    std::string& out_error) {
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs.is_open()) {
        out_error = "Failed to create WAV file: " + path;
        return false;
    }

    const uint32_t data_bytes = static_cast<uint32_t>(samples.size() * sizeof(int16_t));
    ofs.write("RIFF", 4);
    WriteLe32(ofs, 36 + data_bytes);
    ofs.write("WAVE", 4);
    ofs.write("fmt ", 4);
    WriteLe32(ofs, 16);
    WriteLe16(ofs, 1);          // PCM
    WriteLe16(ofs, 1);          // Mono
    WriteLe32(ofs, sample_rate);
    WriteLe32(ofs, sample_rate * 2);
    WriteLe16(ofs, 2);
    WriteLe16(ofs, 16);
    ofs.write("data", 4);
    WriteLe32(ofs, data_bytes);

    for (float s : samples) {
        const float clamped = std::isfinite(s) ? std::clamp(s, -1.0f, 1.0f) : 0.0f;
        const int16_t v = static_cast<int16_t>(std::lround(clamped * 32767.0f));
        WriteLe16(ofs, static_cast<uint16_t>(v));
    }
    if (!ofs.good()) {
        out_error = "Write error while saving WAV file: " + path;
        return false;
    }
    return true;
}

} // namespace avb
