#include "avb/config_loader.hpp"
#include "avb/dsp_pipeline.hpp"
#include "avb/feature_index.hpp"
#include "avb/lock_free_ring.hpp"
#include "avb/streaming_processor.hpp"
#include "avb/voice_engine.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

// Unconditional check macro that remains active in Release (-DNDEBUG) CI builds.
#define AVB_CHECK(expr)                                                                     \
    do {                                                                                    \
        if (!(expr)) {                                                                      \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << " -> " #expr << "\n";  \
            std::abort();                                                                   \
        }                                                                                   \
    } while (0)

namespace {

constexpr float kPi = 3.14159265358979323846f;

std::filesystem::path RepoConfigPath(const std::string& filename) {
#if defined(AVB_REPO_ROOT)
    return std::filesystem::path(AVB_REPO_ROOT) / "configs" / filename;
#else
    return std::filesystem::path("configs") / filename;
#endif
}

void TestConfigLoader() {
    avb::VoiceProfileConfig cfg;
    std::string err;
    const auto mac_cfg = RepoConfigPath("voicebridge_mac.json").string();
    const bool ok = avb::LoadProfileConfigFromFile(mac_cfg, cfg, err);
    AVB_CHECK(ok && err.empty());
    AVB_CHECK(cfg.schema_version == avb::kProfileSchemaVersion);
    AVB_CHECK(cfg.profile_name == "voicebridge_mac_sota_48k");
    AVB_CHECK(cfg.streaming.sample_rate == 48000);
    AVB_CHECK(cfg.tuning.pitch_shift_semitones == 11.0f);
    AVB_CHECK(cfg.tuning.f0_max_hz == 1100.0f);
    AVB_CHECK(cfg.models.vocoder_generator_engine.has_value());
    AVB_CHECK(cfg.models.expected_gpu_sm == "apple_mps");

    // Verify Windows & macOS profiles both satisfy schema v2 & 30720-sample (640 ms, 64-frame RMVPE-aligned) window
    avb::VoiceProfileConfig win_cfg;
    const auto win_path = RepoConfigPath("voicebridge_windows.json").string();
    AVB_CHECK(avb::LoadProfileConfigFromFile(win_path, win_cfg, err));
    AVB_CHECK(win_cfg.schema_version == avb::kProfileSchemaVersion);
    const uint32_t mac_win = cfg.streaming.context_samples + cfg.streaming.hop_samples + cfg.streaming.lookahead_samples;
    const uint32_t win_win = win_cfg.streaming.context_samples + win_cfg.streaming.hop_samples + win_cfg.streaming.lookahead_samples;
    AVB_CHECK(mac_win == 30720 && win_win == 30720);

    // Reject missing schema_version, outdated schema_version, invalid sample rate, out-of-range pitch, malformed JSON
    avb::VoiceProfileConfig bad_cfg;
    AVB_CHECK(!avb::ParseProfileConfigJson(R"({"profile_name":"missing_schema"})", bad_cfg, err));
    AVB_CHECK(!avb::ParseProfileConfigJson(R"({"schema_version":1,"profile_name":"old_schema"})", bad_cfg, err));
    AVB_CHECK(!avb::ParseProfileConfigJson(R"({"schema_version":2,"streaming":{"sample_rate":44100}})", bad_cfg, err));
    AVB_CHECK(!avb::ParseProfileConfigJson(R"({"schema_version":2,"tuning":{"pitch_shift_semitones":99.0}})", bad_cfg, err));
    AVB_CHECK(!avb::ParseProfileConfigJson(R"({bad json)", bad_cfg, err));
    std::cout << "[PASS] ConfigLoader\n";
}

void TestLockFreeRing() {
    avb::LockFreeRingBuffer ring(1024);
    float tmp[8]{};
    AVB_CHECK(!ring.PopExact(tmp, 8));

    constexpr size_t kTotal = 100000;
    std::thread producer([&]() {
        std::vector<float> blk(64);
        size_t sent = 0;
        while (sent < kTotal) {
            const size_t n = std::min<size_t>(64, kTotal - sent);
            for (size_t i = 0; i < n; ++i) {
                blk[i] = static_cast<float>(sent + i);
            }
            const size_t pushed = ring.Push(blk.data(), n);
            sent += pushed;
            if (pushed == 0) {
                std::this_thread::yield();
            }
        }
    });

    size_t received = 0;
    std::vector<float> out(40);
    while (received < kTotal) {
        const size_t n = std::min<size_t>(40, kTotal - received);
        if (ring.PopExact(out.data(), n)) {
            for (size_t i = 0; i < n; ++i) {
                AVB_CHECK(out[i] == static_cast<float>(received + i));
            }
            received += n;
        } else {
            std::this_thread::yield();
        }
    }
    producer.join();
    AVB_CHECK(ring.AvailableToRead() == 0);
    std::cout << "[PASS] LockFreeRingBuffer (100k SPSC stress)\n";
}

void TestVadGate() {
    avb::VadGateConfig cfg{};
    cfg.open_threshold_dbfs = -40.0f;
    cfg.close_threshold_dbfs = -46.0f;
    cfg.hangover_ms = 60;
    cfg.release_ms = 20.0f;
    avb::VadGate vad(cfg, 48000);

    std::vector<float> silence(960, 0.0f);
    std::vector<float> voice(960, 0.1f); // -20 dBFS
    float g = -1.0f;

    AVB_CHECK(!vad.ProcessFrame(silence.data(), silence.size(), g));
    AVB_CHECK(g == 0.0f);

    AVB_CHECK(vad.ProcessFrame(voice.data(), voice.size(), g));
    AVB_CHECK(g == 1.0f);

    // Within 60 ms hangover (20 ms silence) stays open
    AVB_CHECK(vad.ProcessFrame(silence.data(), silence.size(), g));
    AVB_CHECK(g == 1.0f);

    // After prolonged silence (25 * 20 ms = 500 ms), gate closes completely
    bool active = true;
    for (int i = 0; i < 25; ++i) {
        active = vad.ProcessFrame(silence.data(), silence.size(), g);
    }
    AVB_CHECK(!active && g == 0.0f);
    std::cout << "[PASS] VadGate\n";
}

void TestAnimePitchMapper() {
    avb::AnimeVoiceTuning tuning{};
    tuning.pitch_shift_semitones = 12.0f;
    tuning.f0_variance_scale = 1.2f;
    tuning.f0_min_hz = 75.0f;
    tuning.f0_max_hz = 1300.0f;

    avb::AnimePitchMapper mapper(tuning);
    const float in_f0[4] = {0.0f, 200.0f, 250.0f, 900.0f};
    float out_f0[4]{};
    mapper.TransformF0(in_f0, out_f0, 4);

    AVB_CHECK(out_f0[0] == 0.0f);
    AVB_CHECK(std::fabs(out_f0[1] - 400.0f) < 1.0f);
    AVB_CHECK(out_f0[2] > 500.0f);
    AVB_CHECK(out_f0[3] == 1300.0f);
    std::cout << "[PASS] AnimePitchMapper\n";
}

void TestSolaCrossfader() {
    const size_t hop = 960;
    const size_t overlap = 240;
    const size_t search = 192;
    avb::SolaCrossfader sola(overlap, search);

    const float freq = 440.0f;
    const float sr = 48000.0f;
    std::vector<float> chunk1(hop + overlap + search);
    for (size_t i = 0; i < chunk1.size(); ++i) {
        chunk1[i] = 0.5f * std::sin(2.0f * kPi * freq * static_cast<float>(i) / sr);
    }
    std::vector<float> out1(hop);
    AVB_CHECK(sola.StitchHop(chunk1.data(), chunk1.size(), hop, out1.data()));

    const size_t injected_shift = 37;
    std::vector<float> chunk2(hop + overlap + search);
    for (size_t i = 0; i < chunk2.size(); ++i) {
        const float sample_idx = static_cast<float>(hop + i) - static_cast<float>(injected_shift);
        chunk2[i] = 0.5f * std::sin(2.0f * kPi * freq * sample_idx / sr);
    }
    std::vector<float> out2(hop);
    AVB_CHECK(sola.StitchHop(chunk2.data(), chunk2.size(), hop, out2.data()));

    const size_t lag = sola.LastBestLag();
    const size_t period = static_cast<size_t>(std::round(sr / freq));
    const bool lag_ok = (std::abs(static_cast<int>(lag) - static_cast<int>(injected_shift)) <= 2) ||
                        (std::abs(static_cast<int>(lag) - static_cast<int>(injected_shift + period)) <= 2);
    AVB_CHECK(lag_ok);

    const float seam_jump = std::fabs(out2[0] - out1[hop - 1]);
    AVB_CHECK(seam_jump < 0.05f);
    std::cout << "[PASS] SolaCrossfader (best_lag=" << lag << ", seam_jump=" << seam_jump << ")\n";
}

void TestDecimatorAndStreamingProcessor() {
    avb::Decimator48To16 dec;
    std::vector<float> in48(960);
    for (size_t i = 0; i < in48.size(); ++i) {
        in48[i] = 0.5f * std::sin(2.0f * kPi * 1000.0f * static_cast<float>(i) / 48000.0f);
    }
    std::vector<float> out16(320, 0.0f);
    AVB_CHECK(dec.Process(in48.data(), in48.size(), out16.data()) == 320);
    float peak = 0.0f;
    for (float v : out16) {
        AVB_CHECK(std::isfinite(v));
        peak = std::max(peak, std::fabs(v));
    }
    AVB_CHECK(peak > 0.4f && peak < 0.6f);

    avb::VoiceProfileConfig cfg;
    std::string err;
    AVB_CHECK(avb::LoadProfileConfigFromFile(RepoConfigPath("voicebridge_mac.json").string(), cfg, err));
    avb::StreamingVoiceProcessor proc(cfg, std::make_unique<avb::PassthroughVoiceEngine>());
    AVB_CHECK(proc.Initialize(err));

    std::vector<float> hop_signal(cfg.streaming.hop_samples, 0.0f);
    for (size_t i = 0; i < hop_signal.size(); ++i) {
        hop_signal[i] = 0.35f * std::sin(2.0f * kPi * 220.0f * static_cast<float>(i) / 48000.0f);
    }
    std::vector<float> out_hop(cfg.streaming.hop_samples, 0.0f);
    std::vector<float> silence(cfg.streaming.hop_samples, 0.0f);
    AVB_CHECK(proc.ProcessHop(silence.data(), out_hop.data(), err));
    AVB_CHECK(proc.Stats().vad_skipped_frames == 1);

    for (int k = 0; k < 10; ++k) {
        AVB_CHECK(proc.ProcessHop(hop_signal.data(), out_hop.data(), err));
        for (float v : out_hop) {
            AVB_CHECK(std::isfinite(v));
            AVB_CHECK(std::fabs(v) <= cfg.tuning.limiter_ceiling + 1e-4f);
        }
    }
    AVB_CHECK(proc.Stats().frames_processed == 11);
    std::cout << "[PASS] Decimator48To16 + StreamingVoiceProcessor\n";
}

void TestSpectralNoiseSuppressor() {
    // 1. Strength 0.0f must be exact unity passthrough
    avb::SpectralNoiseSuppressor off_dns(0.0f);
    std::vector<float> orig(512);
    for (size_t i = 0; i < orig.size(); ++i) {
        orig[i] = 0.25f * std::sin(2.0f * kPi * 440.0f * static_cast<float>(i) / 48000.0f);
    }
    std::vector<float> copy = orig;
    off_dns.ProcessInPlace(copy.data(), copy.size());
    for (size_t i = 0; i < orig.size(); ++i) {
        AVB_CHECK(copy[i] == orig[i]);
    }

    // 2. Stationary room/fan noise must be attenuated by >= 10 dB while vocal sine survives cleanly
    avb::SpectralNoiseSuppressor dns(0.85f);
    uint32_t rng = 0x12345678u;
    const auto next_noise = [&]() -> float {
        rng = rng * 1664525u + 1013904223u;
        return ((static_cast<float>(rng >> 8) / 8388608.0f) - 1.0f) * 0.04f;
    };

    std::vector<float> noise_blk(480);
    float raw_db = -120.0f;
    float clean_db = -120.0f;
    for (int f = 0; f < 30; ++f) {
        for (float& s : noise_blk) {
            s = next_noise();
        }
        raw_db = avb::ComputeRmsDbfs(noise_blk.data(), noise_blk.size());
        dns.ProcessInPlace(noise_blk.data(), noise_blk.size());
        clean_db = avb::ComputeRmsDbfs(noise_blk.data(), noise_blk.size());
    }
    const float drop_db = raw_db - clean_db;
    AVB_CHECK(drop_db >= 10.0f);

    // Feed a clear 440 Hz vocal tone + noise and verify speech survives
    std::vector<float> speech_blk(480);
    float speech_db = -120.0f;
    for (int f = 0; f < 10; ++f) {
        for (size_t i = 0; i < speech_blk.size(); ++i) {
            const float phase = 2.0f * kPi * 440.0f * static_cast<float>(f * 480 + i) / 48000.0f;
            speech_blk[i] = 0.25f * std::sin(phase) + next_noise();
        }
        dns.ProcessInPlace(speech_blk.data(), speech_blk.size());
        for (float v : speech_blk) {
            AVB_CHECK(std::isfinite(v));
        }
        speech_db = avb::ComputeRmsDbfs(speech_blk.data(), speech_blk.size());
    }
    AVB_CHECK(speech_db > clean_db + 12.0f);

    dns.Reset();

    // 3. Cold-start directly on loud speech (zero leading silence) must NOT poison noise floor
    avb::SpectralNoiseSuppressor cold_dns(0.70f);
    std::vector<float> cold_speech(480);
    float cold_db = -120.0f;
    for (int f = 0; f < 6; ++f) {
        for (size_t i = 0; i < cold_speech.size(); ++i) {
            const float phase = 2.0f * kPi * 300.0f * static_cast<float>(f * 480 + i) / 48000.0f;
            cold_speech[i] = 0.30f * std::sin(phase);
        }
        cold_dns.ProcessInPlace(cold_speech.data(), cold_speech.size());
        cold_db = avb::ComputeRmsDbfs(cold_speech.data(), cold_speech.size());
    }
    AVB_CHECK(cold_db > -18.0f);

    std::cout << "[PASS] SpectralNoiseSuppressor (noise_drop=" << drop_db
              << " dB, speech_db=" << speech_db << ", cold_speech_db=" << cold_db << ")\n";
}

void TestFeatureIndexAndVtlp() {
    // 1. Verify CepstralVtlpWarper16k bypass (alpha=1.0) & warp (alpha=1.14) stay finite and preserve energy
    avb::CepstralVtlpWarper16k vtlp;
    std::vector<float> in16(2048, 0.0f);
    std::vector<float> out16(2048, 0.0f);
    for (size_t i = 0; i < in16.size(); ++i) {
        in16[i] = 0.25f * std::sin(2.0f * kPi * 300.0f * static_cast<float>(i) / 16000.0f);
    }
    vtlp.ProcessWindow(in16.data(), out16.data(), in16.size(), 1.0f);
    for (size_t i = 0; i < in16.size(); ++i) {
        AVB_CHECK(std::fabs(out16[i] - in16[i]) < 1e-6f);
    }
    vtlp.ProcessWindow(in16.data(), out16.data(), in16.size(), 1.14f);
    const float rms_in = avb::ComputeRmsDbfs(in16.data(), in16.size());
    const float rms_out = avb::ComputeRmsDbfs(out16.data(), out16.size());
    AVB_CHECK(std::isfinite(rms_out) && std::fabs(rms_out - rms_in) < 6.0f);

    // 2. Verify FeatureIndex binary VBI1 load + kNN pull + protect_voiceless preservation
    const auto tmp_idx = std::filesystem::temp_directory_path() / "avb_test_index.vbidx";
    constexpr uint32_t kN = 16;
    constexpr uint32_t kD = 768;
    std::vector<float> vecs(kN * kD, 0.0f);
    std::vector<float> norms(kN, 0.0f);
    for (uint32_t j = 0; j < kN; ++j) {
        const float val = static_cast<float>(j + 1);
        vecs[j * kD] = val;
        norms[j] = val * val;
    }
    {
        std::ofstream out(tmp_idx, std::ios::binary);
        const char magic[4] = {'V', 'B', 'I', '1'};
        out.write(magic, 4);
        out.write(reinterpret_cast<const char*>(&kN), sizeof(uint32_t));
        out.write(reinterpret_cast<const char*>(&kD), sizeof(uint32_t));
        out.write(reinterpret_cast<const char*>(vecs.data()), static_cast<std::streamsize>(vecs.size() * sizeof(float)));
        out.write(reinterpret_cast<const char*>(norms.data()), static_cast<std::streamsize>(norms.size() * sizeof(float)));
    }
    avb::FeatureIndex idx;
    std::string err;
    AVB_CHECK(idx.Load(tmp_idx.string(), err) && idx.IsLoaded() && idx.NumVectors() == kN);

    // Frame 0-1 (voiced -> pulled strongly toward target vector 10.0), Frame 2-3 (unvoiced -> protected!)
    std::vector<float> feats(4 * kD, 0.0f);
    feats[0 * kD] = 10.02f;
    feats[1 * kD] = 10.02f;
    feats[2 * kD] = 10.50f;
    feats[3 * kD] = 10.50f;
    const float f0[4] = {220.0f, 220.0f, 0.0f, 0.0f};
    idx.ApplyInPlace(feats.data(), f0, 4, kD, 1.0f, 0.20f);
    // Voiced frame 0 pulled very close to nearest centroid 10.0
    AVB_CHECK(std::fabs(feats[0 * kD] - 10.0f) < 0.05f);
    // Unvoiced frame 2 retains ~80% of original 10.50 (protected from aggressive timbre pull)
    AVB_CHECK(feats[2 * kD] > 10.30f);

    std::error_code ec;
    std::filesystem::remove(tmp_idx, ec);
    std::cout << "[PASS] FeatureIndex + CepstralVtlpWarper16k\n";
}

} // namespace

int main() {
    TestConfigLoader();
    TestLockFreeRing();
    TestVadGate();
    TestAnimePitchMapper();
    TestSolaCrossfader();
    TestDecimatorAndStreamingProcessor();
    TestSpectralNoiseSuppressor();
    TestFeatureIndexAndVtlp();
    std::cout << "ALL_CPP_TESTS_PASSED\n";
    return 0;
}
