#include "avb/anime_dsp_engine.hpp"
#include "avb/audio_bridge.hpp"
#include "avb/config_loader.hpp"
#include "avb/lock_free_ring.hpp"
#include "avb/onnx_voice_engine.hpp"
#include "avb/streaming_processor.hpp"
#include "avb/trt_voice_engine.hpp"
#include "avb/voice_engine.hpp"
#include "avb/wav_io.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <optional>
#include <queue>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#include <conio.h>
#else
#include <fcntl.h>
#include <termios.h>
#include <unistd.h>
#endif

namespace {

std::atomic<bool> g_stop_requested{false};

void OnSignal(int) {
    g_stop_requested.store(true, std::memory_order_release);
}

// Cross-platform non-blocking single-key reader with RAII terminal restoration.
class ScopedLiveKeyboard {
public:
    ScopedLiveKeyboard() {
#if !defined(_WIN32)
        if (isatty(STDIN_FILENO) != 0 && tcgetattr(STDIN_FILENO, &orig_termios_) == 0) {
            termios raw = orig_termios_;
            raw.c_lflag &= static_cast<tcflag_t>(~(ICANON | ECHO));
            raw.c_cc[VMIN] = 0;
            raw.c_cc[VTIME] = 0;
            if (tcsetattr(STDIN_FILENO, TCSANOW, &raw) == 0) {
                orig_flags_ = fcntl(STDIN_FILENO, F_GETFL, 0);
                if (orig_flags_ >= 0) {
                    fcntl(STDIN_FILENO, F_SETFL, orig_flags_ | O_NONBLOCK);
                }
                active_ = true;
            }
        }
#else
        active_ = true;
#endif
    }

    ~ScopedLiveKeyboard() {
#if !defined(_WIN32)
        if (active_) {
            if (orig_flags_ >= 0) {
                fcntl(STDIN_FILENO, F_SETFL, orig_flags_);
            }
            tcsetattr(STDIN_FILENO, TCSANOW, &orig_termios_);
        }
#endif
    }

    bool PollKey(char& out_key) noexcept {
        if (!active_) {
            return false;
        }
#if defined(_WIN32)
        if (_kbhit() != 0) {
            out_key = static_cast<char>(_getch());
            return true;
        }
        return false;
#else
        unsigned char ch = 0;
        const ssize_t n = read(STDIN_FILENO, &ch, 1);
        if (n == 1) {
            out_key = static_cast<char>(ch);
            return true;
        }
        return false;
#endif
    }

private:
    bool active_ = false;
#if !defined(_WIN32)
    termios orig_termios_{};
    int orig_flags_ = -1;
#endif
};

enum class BackendKind {
    kAuto,
    kPassthrough,
    kAnimeDsp,
    kOnnx,
    kTensorRt
};

std::string DefaultConfigPath() {
#if defined(__APPLE__)
    return "configs/voicebridge_mac.json";
#else
    return "configs/voicebridge_windows.json";
#endif
}

void PrintUsage() {
    std::cout
        << "VoiceBridge Studio (macOS CoreAudio + Windows WASAPI/Broadcast Out-of-the-Box Host)\n"
        << "Audio Platform Backend: " << avb::AudioBridge::PlatformBackendName() << "\n"
        << "Usage:\n"
        << "  avb_host --list-devices [--json]\n"
        << "  avb_host [--config <path>] [--dsp-anime | --onnx | --tensorrt | --passthrough]\n"
        << "           [--pitch <st>] [--formant <st>] [--input-device <name>] [--output-device <name>] [--ipc]\n"
        << "  avb_host [--config <path>] [--dsp-anime | --onnx | --tensorrt] --in-wav in.wav --out-wav out.wav\n"
        << "  avb_host [--config <path>] [--dsp-anime | --onnx | --tensorrt] --benchmark [hops]\n"
        << "  avb_host [--input-device <name>] --record-wav out.wav [--record-sec 5.0]\n";
}

std::string EscapeJson(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default: out.push_back(c); break;
        }
    }
    return out;
}

std::unique_ptr<avb::IVoiceEngine> CreateBackend(BackendKind kind) {
    switch (kind) {
        case BackendKind::kPassthrough:
            return std::make_unique<avb::PassthroughVoiceEngine>();
        case BackendKind::kAnimeDsp:
            return std::make_unique<avb::AnimeDspVoiceEngine>();
        case BackendKind::kOnnx:
            return std::make_unique<avb::OnnxVoiceEngine>();
        case BackendKind::kTensorRt:
            return std::make_unique<avb::TensorRtVoiceEngine>();
        case BackendKind::kAuto:
#if defined(AVB_ENABLE_TENSORRT)
            return std::make_unique<avb::TensorRtVoiceEngine>();
#else
            return std::make_unique<avb::AnimeDspVoiceEngine>();
#endif
    }
    return std::make_unique<avb::AnimeDspVoiceEngine>();
}

int RunBenchmarkMode(
    avb::StreamingVoiceProcessor& processor,
    const std::string& backend_name,
    size_t num_hops) {
    const size_t hop = processor.Config().streaming.hop_samples;
    const float sr = static_cast<float>(processor.Config().streaming.sample_rate);
    const double hop_ms = (static_cast<double>(hop) * 1000.0) / static_cast<double>(sr);
    constexpr float kTwoPi = 6.28318530717958647692f;

    std::vector<float> in_hop(hop, 0.0f);
    std::vector<float> out_hop(hop, 0.0f);
    std::vector<double> hop_times_ms;
    hop_times_ms.reserve(num_hops);

    std::string err;
    uint64_t sample_idx = 0;
    for (size_t h = 0; h < num_hops; ++h) {
        // Multi-harmonic synthetic voice signal (210 Hz fundamental + 3 harmonics)
        for (size_t i = 0; i < hop; ++i) {
            const float t = static_cast<float>(sample_idx++) / sr;
            in_hop[i] = 0.25f * std::sin(kTwoPi * 210.0f * t) +
                        0.12f * std::sin(kTwoPi * 420.0f * t) +
                        0.06f * std::sin(kTwoPi * 630.0f * t);
        }
        const auto t0 = std::chrono::steady_clock::now();
        if (!processor.ProcessHop(in_hop.data(), out_hop.data(), err)) {
            std::cerr << "[ERROR] Benchmark ProcessHop failed: " << err << "\n";
            return 1;
        }
        const auto t1 = std::chrono::steady_clock::now();
        // Skip first 5 warmup hops from tail stats
        if (h >= 5) {
            hop_times_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
    }

    if (hop_times_ms.empty()) {
        std::cerr << "[ERROR] Benchmark requires > 5 hops\n";
        return 1;
    }
    std::sort(hop_times_ms.begin(), hop_times_ms.end());
    double sum = 0.0;
    for (double v : hop_times_ms) {
        sum += v;
    }
    const double avg_ms = sum / static_cast<double>(hop_times_ms.size());
    const double p95_ms = hop_times_ms[static_cast<size_t>(0.95 * static_cast<double>(hop_times_ms.size() - 1))];
    const double max_ms = hop_times_ms.back();
    const double rtf = avg_ms / hop_ms;
    const bool rt_ok = (p95_ms < hop_ms * 0.85) && (max_ms < hop_ms);

    std::cout << "[BENCH] backend=" << backend_name
              << " hops=" << num_hops
              << " hop_budget_ms=" << hop_ms
              << " avg_hop_ms=" << avg_ms
              << " p95_hop_ms=" << p95_ms
              << " max_hop_ms=" << max_ms
              << " rtf=" << rtf
              << " realtime_verdict=" << (rt_ok ? "PASS" : "OVER_BUDGET") << "\n";
    return rt_ok ? 0 : 1;
}

int RunWavFileMode(
    avb::StreamingVoiceProcessor& processor,
    const std::string& backend_name,
    const std::string& in_wav,
    const std::string& out_wav) {
    std::vector<float> input;
    uint32_t sr = 0;
    std::string err;
    if (!avb::ReadWavMonoFloat(in_wav, input, sr, err)) {
        std::cerr << "[ERROR] " << err << "\n";
        return 1;
    }
    if (sr != processor.Config().streaming.sample_rate) {
        std::cerr << "[ERROR] Input WAV sample rate is " << sr << " Hz, expected "
                  << processor.Config().streaming.sample_rate
                  << " Hz (convert via: ffmpeg -i in.wav -ar 48000 -ac 1 in_48k.wav)\n";
        return 1;
    }

    const size_t hop = processor.Config().streaming.hop_samples;
    const size_t padded_size = ((input.size() + hop - 1) / hop) * hop;
    input.resize(padded_size, 0.0f);

    std::vector<float> output(padded_size, 0.0f);
    const auto t_start = std::chrono::steady_clock::now();

    for (size_t offset = 0; offset < padded_size; offset += hop) {
        if (!processor.ProcessHop(input.data() + offset, output.data() + offset, err)) {
            std::cerr << "[ERROR] ProcessHop failed at sample " << offset << ": " << err << "\n";
            return 1;
        }
    }

    const auto t_end = std::chrono::steady_clock::now();
    const double wall_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    const double audio_ms = (static_cast<double>(padded_size) * 1000.0) / static_cast<double>(sr);
    const double rtf = (audio_ms > 0.0) ? (wall_ms / audio_ms) : 0.0;

    if (!avb::WriteWavMonoPcm16(out_wav, output, sr, err)) {
        std::cerr << "[ERROR] " << err << "\n";
        return 1;
    }

    const auto st = processor.Stats();
    std::cout << "[WAV_DONE] backend=" << backend_name
              << " audio_ms=" << audio_ms
              << " wall_ms=" << wall_ms
              << " rtf=" << rtf
              << " hops=" << st.frames_processed
              << " vad_skipped=" << st.vad_skipped_frames
              << " avg_hop_ms=" << st.avg_infer_ms
              << " max_hop_ms=" << st.max_infer_ms
              << " out='" << out_wav << "'\n";
    return 0;
}

int RunRecordWavMode(
    const avb::AudioRoutingConfig& routing,
    uint32_t sample_rate,
    const std::string& out_wav,
    float duration_sec) {
    duration_sec = std::clamp(duration_sec, 1.5f, 65.0f);
    const size_t target_samples = static_cast<size_t>(std::round(duration_sec * static_cast<float>(sample_rate)));

    avb::LockFreeRingBuffer capture_ring(32768);
    avb::LockFreeRingBuffer render_ring(8192);
    std::atomic<uint64_t> overruns{0};
    std::atomic<uint64_t> underruns{0};

    avb::AudioBridge bridge;
    std::string err;
    if (!bridge.Start(routing, sample_rate, &capture_ring, &render_ring, &overruns, &underruns, err)) {
        std::cerr << "[ERROR] Audio capture start failed: " << err << "\n";
        return 1;
    }

    std::vector<float> recorded;
    recorded.reserve(target_samples);
    std::vector<float> chunk(480, 0.0f);
    const auto deadline = std::chrono::steady_clock::now() +
                          std::chrono::milliseconds(static_cast<int>(duration_sec * 1000.0f) + 3500);

    while (recorded.size() < target_samples && std::chrono::steady_clock::now() < deadline) {
        if (capture_ring.PopExact(chunk.data(), chunk.size())) {
            const size_t take = std::min(chunk.size(), target_samples - recorded.size());
            recorded.insert(recorded.end(), chunk.begin(), chunk.begin() + static_cast<ptrdiff_t>(take));
        } else {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
    }
    bridge.Stop();

    if (recorded.size() < sample_rate / 2) {
        std::cerr << "[ERROR] Captured too few audio samples (" << recorded.size()
                  << "). Check microphone permission and input device.\n";
        return 1;
    }

    // Gentle 80 Hz HPF removes desk rumble before voiceprint profiling
    avb::HighPassFilter80Hz hpf(sample_rate);
    hpf.ProcessInPlace(recorded.data(), recorded.size());

    double sum_sq = 0.0;
    float peak = 0.0f;
    for (float s : recorded) {
        sum_sq += static_cast<double>(s) * static_cast<double>(s);
        peak = std::max(peak, std::abs(s));
    }
    const double rms = std::sqrt(sum_sq / static_cast<double>(recorded.size()));
    const double rms_dbfs = 20.0 * std::log10(std::max(rms, 1e-7));

    if (!avb::WriteWavMonoPcm16(out_wav, recorded, sample_rate, err)) {
        std::cerr << "[ERROR] " << err << "\n";
        return 1;
    }

    std::cout << std::fixed << std::setprecision(2)
              << "[RECORD_DONE] duration_sec=" << (static_cast<double>(recorded.size()) / static_cast<double>(sample_rate))
              << " rms_dbfs=" << rms_dbfs
              << " peak=" << peak
              << " out='" << out_wav << "'\n";
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    bool list_devices = false;
    bool json_output = false;
    bool ipc_mode = false;
    bool run_benchmark = false;
    size_t benchmark_hops = 120;
    BackendKind backend_kind = BackendKind::kAuto;
    std::string config_path = DefaultConfigPath();
    std::string in_wav;
    std::string out_wav;
    std::string record_wav;
    float record_sec = 5.0f;
    std::optional<float> pitch_override;
    std::optional<float> formant_override;
    std::optional<float> dry_wet_override;
    std::optional<float> gain_override;
    std::optional<float> denoise_override;
    std::optional<std::string> input_dev_override;
    std::optional<std::string> output_dev_override;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--list-devices") {
            list_devices = true;
        } else if (arg == "--json") {
            json_output = true;
        } else if (arg == "--ipc") {
            ipc_mode = true;
        } else if (arg == "--benchmark") {
            run_benchmark = true;
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                benchmark_hops = static_cast<size_t>(std::max(10L, std::strtol(argv[++i], nullptr, 10)));
            }
        } else if (arg == "--passthrough") {
            backend_kind = BackendKind::kPassthrough;
        } else if (arg == "--dsp-anime") {
            backend_kind = BackendKind::kAnimeDsp;
        } else if (arg == "--onnx") {
            backend_kind = BackendKind::kOnnx;
        } else if (arg == "--tensorrt") {
            backend_kind = BackendKind::kTensorRt;
        } else if (arg == "--config" && i + 1 < argc) {
            config_path = argv[++i];
        } else if (arg == "--in-wav" && i + 1 < argc) {
            in_wav = argv[++i];
        } else if (arg == "--out-wav" && i + 1 < argc) {
            out_wav = argv[++i];
        } else if (arg == "--record-wav" && i + 1 < argc) {
            record_wav = argv[++i];
        } else if (arg == "--record-sec" && i + 1 < argc) {
            record_sec = std::strtof(argv[++i], nullptr);
        } else if (arg == "--pitch" && i + 1 < argc) {
            pitch_override = std::strtof(argv[++i], nullptr);
        } else if (arg == "--formant" && i + 1 < argc) {
            formant_override = std::strtof(argv[++i], nullptr);
        } else if (arg == "--dry-wet" && i + 1 < argc) {
            dry_wet_override = std::strtof(argv[++i], nullptr);
        } else if (arg == "--gain" && i + 1 < argc) {
            gain_override = std::strtof(argv[++i], nullptr);
        } else if (arg == "--denoise" && i + 1 < argc) {
            denoise_override = std::strtof(argv[++i], nullptr);
        } else if (arg == "--input-device" && i + 1 < argc) {
            input_dev_override = argv[++i];
        } else if (arg == "--output-device" && i + 1 < argc) {
            output_dev_override = argv[++i];
        } else if (arg == "--help" || arg == "-h") {
            PrintUsage();
            return 0;
        } else {
            std::cerr << "Unknown argument: " << arg << "\n";
            PrintUsage();
            return 2;
        }
    }

    if (list_devices) {
        std::string err;
        auto devices = avb::AudioBridge::ListDevices(err);
        if (!err.empty()) {
            std::cerr << "[ERROR] " << err << "\n";
            return 1;
        }
        if (json_output) {
            std::cout << "{\"platform\":\"" << EscapeJson(avb::AudioBridge::PlatformBackendName())
                      << "\",\"devices\":[";
            for (size_t i = 0; i < devices.size(); ++i) {
                const auto& d = devices[i];
                if (i > 0) std::cout << ",";
                std::cout << "{\"id\":\"" << EscapeJson(d.id)
                          << "\",\"name\":\"" << EscapeJson(d.friendly_name)
                          << "\",\"is_capture\":" << (d.is_capture ? "true" : "false")
                          << ",\"sample_rate\":" << d.default_sample_rate
                          << ",\"channels\":" << d.channels << "}";
            }
            std::cout << "]}\n";
            return 0;
        }
        std::cout << "Active " << avb::AudioBridge::PlatformBackendName() << " endpoints:\n";
        for (const auto& d : devices) {
            std::cout << "  [" << (d.is_capture ? "CAPTURE" : "RENDER ") << "] "
                      << d.friendly_name << " (" << d.default_sample_rate << " Hz, "
                      << d.channels << " ch)\n";
        }
        return 0;
    }

    if (!record_wav.empty()) {
        avb::AudioRoutingConfig routing{};
        routing.input_device_match = input_dev_override.value_or("default");
        routing.output_device_match = output_dev_override.value_or("default");
        return RunRecordWavMode(routing, avb::kBroadcastSampleRate, record_wav, record_sec);
    }

    avb::VoiceProfileConfig cfg;
    std::string err;
    if (!avb::LoadProfileConfigFromFile(config_path, cfg, err)) {
        std::cerr << "[ERROR] Config load failed: " << err << "\n";
        return 1;
    }

    if (pitch_override.has_value()) {
        cfg.tuning.pitch_shift_semitones = std::clamp(*pitch_override, -24.0f, 24.0f);
    }
    if (formant_override.has_value()) {
        cfg.tuning.formant_shift_semitones = std::clamp(*formant_override, -12.0f, 12.0f);
    }
    if (dry_wet_override.has_value()) {
        cfg.tuning.dry_wet_mix = std::clamp(*dry_wet_override, 0.0f, 1.0f);
    }
    if (gain_override.has_value()) {
        cfg.tuning.output_gain_db = std::clamp(*gain_override, -24.0f, 18.0f);
    }
    if (denoise_override.has_value()) {
        cfg.tuning.denoise_strength = std::clamp(*denoise_override, 0.0f, 1.0f);
    }
    if (input_dev_override.has_value()) {
        cfg.routing.input_device_match = *input_dev_override;
    }
    if (output_dev_override.has_value()) {
        cfg.routing.output_device_match = *output_dev_override;
    }

    auto engine = CreateBackend(backend_kind);
    const std::string backend_name = engine->BackendName();
    avb::StreamingVoiceProcessor processor(cfg, std::move(engine));
    if (!processor.Initialize(err)) {
        std::cerr << "[ERROR] Processor init failed (" << backend_name << "): " << err << "\n";
        return 1;
    }

    if (run_benchmark) {
        return RunBenchmarkMode(processor, backend_name, benchmark_hops);
    }

    if (!in_wav.empty() || !out_wav.empty()) {
        if (in_wav.empty() || out_wav.empty()) {
            std::cerr << "[ERROR] Both --in-wav and --out-wav must be specified together.\n";
            return 2;
        }
        return RunWavFileMode(processor, backend_name, in_wav, out_wav);
    }

    // Real-time live audio bridge mode (CoreAudio on macOS, WASAPI on Windows)
    avb::LockFreeRingBuffer capture_ring(16384);
    avb::LockFreeRingBuffer render_ring(16384);
    std::atomic<uint64_t> overruns{0};
    std::atomic<uint64_t> underruns{0};

    avb::AudioBridge bridge;
    if (!bridge.Start(
            cfg.routing,
            cfg.streaming.sample_rate,
            &capture_ring,
            &render_ring,
            &overruns,
            &underruns,
            err)) {
        std::cerr << "[ERROR] Audio bridge start failed: " << err << "\n";
        return 1;
    }

    std::signal(SIGINT, OnSignal);
    std::signal(SIGTERM, OnSignal);

    auto live_tuning = cfg.tuning;

    // Optional background stdin IPC reader when launched by Studio GUI (--ipc)
    std::mutex ipc_mu;
    std::queue<std::string> ipc_cmds;
    std::thread ipc_thread;
    std::unique_ptr<ScopedLiveKeyboard> keyboard;

    if (ipc_mode) {
        std::cout << "{\"type\":\"started\",\"platform\":\""
                  << EscapeJson(avb::AudioBridge::PlatformBackendName())
                  << "\",\"backend\":\"" << EscapeJson(backend_name)
                  << "\",\"input\":\"" << EscapeJson(cfg.routing.input_device_match)
                  << "\",\"output\":\"" << EscapeJson(cfg.routing.output_device_match)
                  << "\"}" << std::endl;
        ipc_thread = std::thread([&]() {
            std::string line;
            while (std::getline(std::cin, line)) {
                {
                    std::lock_guard<std::mutex> lk(ipc_mu);
                    ipc_cmds.push(line);
                }
                if (line == "QUIT") {
                    g_stop_requested.store(true, std::memory_order_release);
                    break;
                }
            }
            g_stop_requested.store(true, std::memory_order_release);
        });
    } else {
        keyboard = std::make_unique<ScopedLiveKeyboard>();
        std::cout << "[INFO] Platform=" << avb::AudioBridge::PlatformBackendName()
                  << " profile='" << cfg.profile_name << "' backend='" << backend_name << "'\n"
                  << "[INFO] Routing: '" << cfg.routing.input_device_match
                  << "' -> '" << cfg.routing.output_device_match << "'"
                  << " | pitch=" << live_tuning.pitch_shift_semitones << " st"
                  << " formant=" << live_tuning.formant_shift_semitones << " st\n"
                  << "[KEYS] [+/-] pitch ±0.5 | [[/]] formant ±0.25 | [1] Sweet Anime [2] Cute Loli [3] Boy | [b] bypass | [r] reset | [q] quit\n";
    }

    std::vector<float> in_hop(cfg.streaming.hop_samples, 0.0f);
    std::vector<float> out_hop(cfg.streaming.hop_samples, 0.0f);
    auto last_report = std::chrono::steady_clock::now();
    const double hop_budget_ms =
        (static_cast<double>(cfg.streaming.hop_samples) * 1000.0) /
        static_cast<double>(cfg.streaming.sample_rate);

    while (!g_stop_requested.load(std::memory_order_acquire)) {
        if (ipc_mode) {
            std::queue<std::string> local_cmds;
            {
                std::lock_guard<std::mutex> lk(ipc_mu);
                std::swap(local_cmds, ipc_cmds);
            }
            while (!local_cmds.empty()) {
                std::istringstream iss(local_cmds.front());
                local_cmds.pop();
                std::string cmd;
                iss >> cmd;
                if (cmd == "SET_PITCH") {
                    float v = 0.0f;
                    if (iss >> v) {
                        live_tuning.pitch_shift_semitones = std::clamp(v, -24.0f, 24.0f);
                        processor.UpdateTuning(live_tuning);
                    }
                } else if (cmd == "SET_FORMANT") {
                    float v = 0.0f;
                    if (iss >> v) {
                        live_tuning.formant_shift_semitones = std::clamp(v, -12.0f, 12.0f);
                        processor.UpdateTuning(live_tuning);
                    }
                } else if (cmd == "SET_DRYWET") {
                    float v = 1.0f;
                    if (iss >> v) {
                        live_tuning.dry_wet_mix = std::clamp(v, 0.0f, 1.0f);
                        processor.UpdateTuning(live_tuning);
                    }
                } else if (cmd == "SET_GAIN") {
                    float v = 0.0f;
                    if (iss >> v) {
                        live_tuning.output_gain_db = std::clamp(v, -24.0f, 18.0f);
                        processor.UpdateTuning(live_tuning);
                    }
                } else if (cmd == "SET_DENOISE") {
                    float v = 0.70f;
                    if (iss >> v) {
                        live_tuning.denoise_strength = std::clamp(v, 0.0f, 1.0f);
                        processor.UpdateTuning(live_tuning);
                    }
                } else if (cmd == "SET_BYPASS") {
                    int b = 0;
                    if (iss >> b) {
                        processor.SetBypass(b != 0);
                    }
                } else if (cmd == "RESET") {
                    processor.Reset();
                } else if (cmd == "QUIT") {
                    g_stop_requested.store(true, std::memory_order_release);
                }
            }
        } else if (keyboard) {
            char key = 0;
            while (keyboard->PollKey(key)) {
                if (key == 'q' || key == 'Q') {
                    g_stop_requested.store(true, std::memory_order_release);
                    break;
                } else if (key == '+' || key == '=') {
                    live_tuning.pitch_shift_semitones = std::min(24.0f, live_tuning.pitch_shift_semitones + 0.5f);
                    processor.UpdateTuning(live_tuning);
                    std::cout << "[TUNE] pitch=" << live_tuning.pitch_shift_semitones << " st\n";
                } else if (key == '-' || key == '_') {
                    live_tuning.pitch_shift_semitones = std::max(-24.0f, live_tuning.pitch_shift_semitones - 0.5f);
                    processor.UpdateTuning(live_tuning);
                    std::cout << "[TUNE] pitch=" << live_tuning.pitch_shift_semitones << " st\n";
                } else if (key == ']') {
                    live_tuning.formant_shift_semitones = std::min(12.0f, live_tuning.formant_shift_semitones + 0.25f);
                    processor.UpdateTuning(live_tuning);
                    std::cout << "[TUNE] formant=" << live_tuning.formant_shift_semitones << " st\n";
                } else if (key == '[') {
                    live_tuning.formant_shift_semitones = std::max(-12.0f, live_tuning.formant_shift_semitones - 0.25f);
                    processor.UpdateTuning(live_tuning);
                    std::cout << "[TUNE] formant=" << live_tuning.formant_shift_semitones << " st\n";
                } else if (key == '1') {
                    live_tuning.pitch_shift_semitones = 9.5f;
                    live_tuning.formant_shift_semitones = 2.5f;
                    processor.UpdateTuning(live_tuning);
                    std::cout << "[PRESET 1] Sweet Anime Girl (pitch=9.5 st, formant=2.5 st)\n";
                } else if (key == '2') {
                    live_tuning.pitch_shift_semitones = 12.0f;
                    live_tuning.formant_shift_semitones = 3.5f;
                    processor.UpdateTuning(live_tuning);
                    std::cout << "[PRESET 2] Cute Cartoon Loli (pitch=12.0 st, formant=3.5 st)\n";
                } else if (key == '3') {
                    live_tuning.pitch_shift_semitones = 5.0f;
                    live_tuning.formant_shift_semitones = 1.0f;
                    processor.UpdateTuning(live_tuning);
                    std::cout << "[PRESET 3] Energetic Anime Boy (pitch=5.0 st, formant=1.0 st)\n";
                } else if (key == 'b' || key == 'B') {
                    processor.SetBypass(!processor.IsBypassed());
                    std::cout << "[BYPASS] " << (processor.IsBypassed() ? "ON (Dry Mic)" : "OFF (Anime VC Active)") << "\n";
                } else if (key == 'r' || key == 'R') {
                    processor.Reset();
                    std::cout << "[RESET] Flushed temporal streaming state.\n";
                }
            }
        }

        if (!capture_ring.PopExact(in_hop.data(), in_hop.size())) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            continue;
        }
        if (!processor.ProcessHop(in_hop.data(), out_hop.data(), err)) {
            std::cerr << "[ERROR] ProcessHop failed: " << err << "\n";
            break;
        }
        if (render_ring.Push(out_hop.data(), out_hop.size()) < out_hop.size()) {
            overruns.fetch_add(1, std::memory_order_relaxed);
        }

        const auto now = std::chrono::steady_clock::now();
        const auto report_interval = ipc_mode
                                         ? std::chrono::milliseconds(50)
                                         : std::chrono::seconds(5);
        if (now - last_report >= report_interval) {
            const auto st = processor.Stats();
            if (ipc_mode) {
                const double rtf = (hop_budget_ms > 0.0) ? (st.avg_infer_ms / hop_budget_ms) : 0.0;
                std::cout << std::fixed << std::setprecision(3)
                          << "{\"type\":\"telemetry\""
                          << ",\"hops\":" << st.frames_processed
                          << ",\"vad_skipped\":" << st.vad_skipped_frames
                          << ",\"vad_active\":" << (st.last_vad_active ? "true" : "false")
                          << ",\"in_dbfs\":" << st.last_input_dbfs
                          << ",\"out_dbfs\":" << st.last_output_dbfs
                          << ",\"avg_hop_ms\":" << st.avg_infer_ms
                          << ",\"max_hop_ms\":" << st.max_infer_ms
                          << ",\"rtf\":" << rtf
                          << ",\"overruns\":" << overruns.load()
                          << ",\"underruns\":" << underruns.load()
                          << ",\"pitch\":" << live_tuning.pitch_shift_semitones
                          << ",\"formant\":" << live_tuning.formant_shift_semitones
                          << ",\"dry_wet\":" << live_tuning.dry_wet_mix
                          << ",\"gain_db\":" << live_tuning.output_gain_db
                          << ",\"bypass\":" << (processor.IsBypassed() ? "true" : "false")
                          << "}" << std::endl;
            } else {
                std::cout << "[STATS] hops=" << st.frames_processed
                          << " vad_skipped=" << st.vad_skipped_frames
                          << " avg_hop_ms=" << st.avg_infer_ms
                          << " max_hop_ms=" << st.max_infer_ms
                          << " overruns=" << overruns.load()
                          << " underruns=" << underruns.load() << "\n";
            }
            last_report = now;
        }
    }

    bridge.Stop();
    if (ipc_thread.joinable()) {
        ipc_thread.detach();
    }
    if (!ipc_mode) {
        std::cout << "[INFO] Stopped cleanly.\n";
    } else {
        std::cout << "{\"type\":\"stopped\"}" << std::endl;
    }
    return 0;
}
