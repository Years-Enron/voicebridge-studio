#include "avb/onnx_voice_engine.hpp"
#include "avb/config_loader.hpp"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <future>
#include <iostream>
#include <thread>
#include <vector>

#if defined(AVB_ENABLE_ONNXRUNTIME)
#include <onnxruntime_cxx_api.h>
#if defined(__APPLE__) && defined(__has_include)
#if __has_include(<coreml_provider_factory.h>)
#include <coreml_provider_factory.h>
#define AVB_HAS_COREML_HEADER 1
#endif
#endif
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
#endif

namespace avb {

#if defined(AVB_ENABLE_ONNXRUNTIME)

namespace {

#if defined(_WIN32)
std::wstring ToOrtPath(const std::string& utf8) {
    if (utf8.empty()) {
        return {};
    }
    const int needed = MultiByteToWideChar(CP_UTF8, 0, utf8.c_str(), -1, nullptr, 0);
    if (needed <= 1) {
        return {};
    }
    std::wstring out(static_cast<size_t>(needed - 1), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, utf8.c_str(), -1, out.data(), needed);
    return out;
}
#else
const std::string& ToOrtPath(const std::string& utf8) {
    return utf8;
}
#endif

} // namespace

struct OnnxVoiceEngine::Impl {
    Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "VoiceBridgeStudio"};
    Ort::SessionOptions opts;
    std::unique_ptr<Ort::Session> content_session;
    std::unique_ptr<Ort::Session> f0_session;
    std::unique_ptr<Ort::Session> vocoder_session;

    VoiceProfileConfig cfg{};
    AnimePitchMapper pitch_mapper{AnimeVoiceTuning{}};
    std::string active_provider = "CPU";
    bool loaded = false;

    // Pre-allocated staging buffers (zero runtime heap allocations in RunWindow)
    std::vector<float> audio_16k_staging;
    std::vector<float> f0_mapped_staging;
};

OnnxVoiceEngine::OnnxVoiceEngine() : impl_(std::make_unique<Impl>()) {}
OnnxVoiceEngine::~OnnxVoiceEngine() = default;

bool OnnxVoiceEngine::Load(const VoiceProfileConfig& config, std::string& out_error) {
    auto valid = ValidateConfig(config);
    if (!valid.ok) {
        out_error = valid.error;
        return false;
    }
    if (!config.models.content_encoder_engine.has_value() ||
        !config.models.f0_extractor_engine.has_value() ||
        !config.models.vocoder_generator_engine.has_value()) {
        out_error =
            "ONNX model paths are unset in profile config. Run python/sota/export_rvc_v2_onnx.py "
            "or use --dsp-anime for zero-dependency real-time auditioning.";
        return false;
    }

    const auto create_one = [&](const std::string& path, bool prefer_coreml, int threads, std::string& used_ep, std::string& err)
        -> std::unique_ptr<Ort::Session> {
        const auto ort_path = ToOrtPath(path);
#if defined(__APPLE__) && defined(AVB_HAS_COREML_HEADER)
        if (prefer_coreml) {
            try {
                Ort::SessionOptions coreml_opts;
                coreml_opts.SetIntraOpNumThreads(4);
                coreml_opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
                OrtStatus* st = OrtSessionOptionsAppendExecutionProvider_CoreML(coreml_opts, 0);
                if (st == nullptr) {
                    auto sess = std::make_unique<Ort::Session>(impl_->env, ort_path.c_str(), coreml_opts);
                    used_ep = "CoreML";
                    return sess;
                }
                Ort::GetApi().ReleaseStatus(st);
            } catch (const std::exception& ex) {
                std::cerr << "[WARN] CoreML EP load failed for " << path << " (" << ex.what()
                          << "); falling back to Apple Silicon CPU.\n";
            }
        }
#else
        (void)prefer_coreml;
#endif
        try {
            Ort::SessionOptions cpu_opts;
            cpu_opts.SetIntraOpNumThreads(threads);
            cpu_opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
            auto sess = std::make_unique<Ort::Session>(impl_->env, ort_path.c_str(), cpu_opts);
            used_ep = "CPU-" + std::to_string(threads) + "t";
            return sess;
        } catch (const std::exception& ex) {
            err = ex.what();
            return nullptr;
        }
    };

    const unsigned hw_threads = std::thread::hardware_concurrency();
    const int voc_threads = std::clamp<int>(hw_threads > 0 ? static_cast<int>(hw_threads) : 4, 4, 8);
    // ContentVec and RMVPE execute concurrently, so split threads cleanly to avoid oversubscription.
    const int front_threads = std::max(2, voc_threads / 2);

    const auto file_size_bytes = [](const std::string& p) -> uint64_t {
        std::error_code ec;
        const auto sz = std::filesystem::file_size(p, ec);
        return ec ? 0ULL : static_cast<uint64_t>(sz);
    };

    // On Apple Silicon, compact self-trained models (<= 45 MB) benefit from CoreML, whereas
    // full SOTA RVC v2 graphs (> 45 MB: ContentVec-768, full RMVPE, 48 kHz HiFi-GAN) either
    // fragment into 40-97 slow partitions or suffer CoreML FP16 numerical underflow in RMVPE.
    // Running > 45 MB models on multi-threaded FP32 Apple Silicon CPU is both bit-exact and faster.
    constexpr uint64_t kCoremlPartitionThresholdBytes = 45ULL * 1024ULL * 1024ULL;
    const bool content_coreml = file_size_bytes(*config.models.content_encoder_engine) <= kCoremlPartitionThresholdBytes;
    const bool f0_coreml = file_size_bytes(*config.models.f0_extractor_engine) <= kCoremlPartitionThresholdBytes;
    const bool vocoder_coreml = file_size_bytes(*config.models.vocoder_generator_engine) <= kCoremlPartitionThresholdBytes;

    std::string ep_content, ep_f0, ep_voc, load_err;
    impl_->content_session = create_one(*config.models.content_encoder_engine, content_coreml, front_threads, ep_content, load_err);
    if (!impl_->content_session) {
        out_error = "ONNX Runtime failed to load content_encoder: " + load_err;
        return false;
    }
    impl_->f0_session = create_one(*config.models.f0_extractor_engine, f0_coreml, front_threads, ep_f0, load_err);
    if (!impl_->f0_session) {
        impl_->content_session.reset();
        out_error = "ONNX Runtime failed to load f0_extractor: " + load_err;
        return false;
    }
    impl_->vocoder_session = create_one(*config.models.vocoder_generator_engine, vocoder_coreml, voc_threads, ep_voc, load_err);
    if (!impl_->vocoder_session) {
        impl_->content_session.reset();
        impl_->f0_session.reset();
        out_error = "ONNX Runtime failed to load vocoder: " + load_err;
        return false;
    }

    impl_->active_provider = "content=" + ep_content + ",f0=" + ep_f0 + ",voc=" + ep_voc;

    const size_t total_window_16k =
        (static_cast<size_t>(config.streaming.context_samples) +
         static_cast<size_t>(config.streaming.hop_samples) +
         static_cast<size_t>(config.streaming.lookahead_samples)) / 3;
    impl_->audio_16k_staging.assign(total_window_16k, 0.0f);
    impl_->f0_mapped_staging.assign(1024, 0.0f);

    impl_->cfg = config;
    impl_->pitch_mapper = AnimePitchMapper(config.tuning);
    impl_->loaded = true;
    return true;
}

bool OnnxVoiceEngine::RunWindow(
    const float* /*input_window_48k*/,
    size_t /*input_window_len*/,
    const float* input_window_16k,
    size_t input_window_16k_len,
    float* out_candidate_48k,
    size_t out_candidate_len,
    std::string& out_error) {
    if (!impl_->loaded) {
        out_error = "OnnxVoiceEngine::RunWindow called before Load()";
        return false;
    }

    try {
        if (impl_->audio_16k_staging.size() != input_window_16k_len) {
            impl_->audio_16k_staging.resize(input_window_16k_len);
        }
        std::memcpy(
            impl_->audio_16k_staging.data(),
            input_window_16k,
            input_window_16k_len * sizeof(float));

        Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        const int64_t audio_shape[2] = {1, static_cast<int64_t>(input_window_16k_len)};
        Ort::Value audio_tensor = Ort::Value::CreateTensor<float>(
            mem, impl_->audio_16k_staging.data(), impl_->audio_16k_staging.size(), audio_shape, 2);

        const char* in_audio_names[] = {"audio_16k"};
        const char* out_feat_names[] = {"feats"};
        const char* out_f0_names[] = {"f0_hz"};

        // Run RMVPE (CoreML/ANE) and ContentVec (CPU/NEON) concurrently on the same read-only 16 kHz tensor.
        auto f0_future = std::async(std::launch::async, [&]() {
            Ort::Value f0_audio_tensor = Ort::Value::CreateTensor<float>(
                mem, impl_->audio_16k_staging.data(), impl_->audio_16k_staging.size(), audio_shape, 2);
            return impl_->f0_session->Run(
                Ort::RunOptions{nullptr}, in_audio_names, &f0_audio_tensor, 1, out_f0_names, 1);
        });
        auto feat_outs = impl_->content_session->Run(
            Ort::RunOptions{nullptr}, in_audio_names, &audio_tensor, 1, out_feat_names, 1);
        auto f0_outs = f0_future.get();

        const size_t f0_len = f0_outs[0].GetTensorTypeAndShapeInfo().GetElementCount();
        if (impl_->f0_mapped_staging.size() < f0_len) {
            impl_->f0_mapped_staging.resize(f0_len, 0.0f);
        }
        const float* f0_raw = f0_outs[0].GetTensorData<float>();
        impl_->pitch_mapper.TransformF0(f0_raw, impl_->f0_mapped_staging.data(), f0_len);

        // Apply RVC v2 voiceless consonant protection (protect_voiceless in [0.0, 0.5]):
        // Dampens synthetic feature drift on unvoiced frames (f0 == 0: s/sh/t/k/breaths)
        // so breathing and crisp consonants stay natural instead of robotic.
        const float protect = impl_->cfg.tuning.protect_voiceless;
        if (protect < 0.5f && feat_outs[0].IsTensor()) {
            auto feat_shape = feat_outs[0].GetTensorTypeAndShapeInfo().GetShape();
            if (feat_shape.size() == 3 && static_cast<size_t>(feat_shape[1]) == f0_len) {
                const size_t feat_dim = static_cast<size_t>(feat_shape[2]);
                float* feat_data = feat_outs[0].GetTensorMutableData<float>();
                const float uv_scale = 0.5f + protect; // 0.33 -> 0.83 retention on unvoiced consonants
                for (size_t t = 0; t < f0_len; ++t) {
                    if (impl_->f0_mapped_staging[t] <= 0.0f) {
                        float* row = feat_data + t * feat_dim;
                        for (size_t c = 0; c < feat_dim; ++c) {
                            row[c] *= uv_scale;
                        }
                    }
                }
            }
        }

        const int64_t f0_shape[2] = {1, static_cast<int64_t>(f0_len)};
        Ort::Value f0_tensor = Ort::Value::CreateTensor<float>(
            mem, impl_->f0_mapped_staging.data(), f0_len, f0_shape, 2);

        float formant = impl_->cfg.tuning.formant_shift_semitones;
        const int64_t formant_shape[1] = {1};
        Ort::Value formant_tensor = Ort::Value::CreateTensor<float>(
            mem, &formant, 1, formant_shape, 1);

        const char* voc_in_names[] = {"feats", "f0_hz", "formant_shift"};
        const char* voc_out_names[] = {"audio_48k"};
        Ort::Value voc_inputs[3] = {
            std::move(feat_outs[0]),
            std::move(f0_tensor),
            std::move(formant_tensor)};

        auto voc_outs = impl_->vocoder_session->Run(
            Ort::RunOptions{nullptr}, voc_in_names, voc_inputs, 3, voc_out_names, 1);

        const size_t total_out = voc_outs[0].GetTensorTypeAndShapeInfo().GetElementCount();
        if (total_out < out_candidate_len) {
            out_error = "ONNX vocoder output shorter than SOLA candidate length";
            return false;
        }
        const float* out_ptr = voc_outs[0].GetTensorData<float>();
        // Extract SOLA candidate BEFORE the right-hand lookahead tail to avoid neural boundary artifacts.
        const size_t lookahead = impl_->cfg.streaming.lookahead_samples;
        const size_t offset = (total_out >= out_candidate_len + lookahead)
                                  ? (total_out - lookahead - out_candidate_len)
                                  : (total_out - out_candidate_len);
        std::memcpy(
            out_candidate_48k,
            out_ptr + offset,
            out_candidate_len * sizeof(float));
        return true;
    } catch (const std::exception& ex) {
        out_error = std::string("ONNX Runtime inference error: ") + ex.what();
        return false;
    }
}

void OnnxVoiceEngine::UpdateTuning(const AnimeVoiceTuning& tuning) {
    impl_->cfg.tuning = tuning;
    impl_->pitch_mapper.UpdateTuning(tuning);
}

void OnnxVoiceEngine::Reset() {
    impl_->pitch_mapper.Reset();
}

#else

struct OnnxVoiceEngine::Impl {};

OnnxVoiceEngine::OnnxVoiceEngine() : impl_(std::make_unique<Impl>()) {}
OnnxVoiceEngine::~OnnxVoiceEngine() = default;

bool OnnxVoiceEngine::Load(const VoiceProfileConfig&, std::string& out_error) {
    out_error =
        "This binary was compiled without ONNX Runtime (-DAVB_ENABLE_ONNXRUNTIME=OFF). "
        "Run scripts/setup_mac.sh or scripts/setup_windows.ps1 to enable ONNX Runtime, "
        "or use --dsp-anime for zero-dependency real-time auditioning.";
    return false;
}

bool OnnxVoiceEngine::RunWindow(
    const float*, size_t, const float*, size_t, float*, size_t, std::string& out_error) {
    out_error = "ONNX Runtime backend is disabled in this build.";
    return false;
}

void OnnxVoiceEngine::UpdateTuning(const AnimeVoiceTuning&) {}
void OnnxVoiceEngine::Reset() {}

#endif

} // namespace avb
