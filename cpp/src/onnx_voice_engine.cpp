#include "avb/onnx_voice_engine.hpp"
#include "avb/config_loader.hpp"
#include "avb/feature_index.hpp"

#include <algorithm>
#include <cstdlib>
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
#include <dxgi.h>
#endif
#endif

namespace avb {

#if defined(AVB_ENABLE_ONNXRUNTIME)

namespace {

[[maybe_unused]] int ReadEnvInt(const char* name, int default_val) {
#if defined(_WIN32)
    char* buf = nullptr;
    size_t len = 0;
    if (_dupenv_s(&buf, &len, name) == 0 && buf != nullptr) {
        const int val = std::atoi(buf);
        std::free(buf);
        return val;
    }
    return default_val;
#else
    if (const char* v = std::getenv(name); v != nullptr && v[0] != '\0') {
        return std::atoi(v);
    }
    return default_val;
#endif
}

[[maybe_unused]] bool HasEnvVar(const char* name) {
#if defined(_WIN32)
    char* buf = nullptr;
    size_t len = 0;
    if (_dupenv_s(&buf, &len, name) == 0 && buf != nullptr) {
        const bool non_empty = buf[0] != '\0';
        std::free(buf);
        return non_empty;
    }
    return false;
#else
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0';
#endif
}

[[maybe_unused]] bool ReadEnvFlag(const char* name) {
    return ReadEnvInt(name, 0) != 0;
}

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

std::string WideToUtf8(const wchar_t* wide) {
    if (wide == nullptr || wide[0] == L'\0') {
        return {};
    }
    const int needed = WideCharToMultiByte(CP_UTF8, 0, wide, -1, nullptr, 0, nullptr, nullptr);
    if (needed <= 1) {
        return {};
    }
    std::string out(static_cast<size_t>(needed - 1), '\0');
    WideCharToMultiByte(CP_UTF8, 0, wide, -1, out.data(), needed, nullptr, nullptr);
    return out;
}

struct SelectedWindowsGpu {
    int adapter_index = -1;
    std::string adapter_name;
};

// Enumerates DXGI hardware adapters (skipping Microsoft Basic Render Driver / WARP) and
// selects the discrete GPU with the largest dedicated VRAM on hybrid laptops unless
// AVB_GPU_DEVICE_ID was explicitly specified by the user.
SelectedWindowsGpu PickBestWindowsHardwareGpu(int requested_id, bool explicit_id) {
    SelectedWindowsGpu best{};
    IDXGIFactory1* factory = nullptr;
    if (FAILED(CreateDXGIFactory1(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(&factory))) || factory == nullptr) {
        best.adapter_index = requested_id;
        return best;
    }

    uint64_t best_vram = 0;
    UINT idx = 0;
    IDXGIAdapter1* adapter = nullptr;
    while (factory->EnumAdapters1(idx, &adapter) != DXGI_ERROR_NOT_FOUND) {
        DXGI_ADAPTER_DESC1 desc{};
        if (SUCCEEDED(adapter->GetDesc1(&desc))) {
            const bool is_software = (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0;
            if (explicit_id && static_cast<int>(idx) == requested_id) {
                if (!is_software) {
                    best.adapter_index = static_cast<int>(idx);
                    best.adapter_name = WideToUtf8(desc.Description);
                }
                adapter->Release();
                break;
            }
            if (!explicit_id && !is_software) {
                const uint64_t vram = static_cast<uint64_t>(desc.DedicatedVideoMemory);
                if (best.adapter_index < 0 || vram > best_vram) {
                    best.adapter_index = static_cast<int>(idx);
                    best.adapter_name = WideToUtf8(desc.Description);
                    best_vram = vram;
                }
            }
        }
        adapter->Release();
        ++idx;
    }
    factory->Release();
    return best;
}

using AppendDmlFn = OrtStatus*(ORT_API_CALL*)(OrtSessionOptions*, int);

bool TryAppendCudaViaApi(Ort::SessionOptions& opts, int device_id, std::string& out_ep_name) {
    OrtCUDAProviderOptions cuda_opts{};
    cuda_opts.device_id = device_id;
    OrtStatus* st = Ort::GetApi().SessionOptionsAppendExecutionProvider_CUDA(opts, &cuda_opts);
    if (st == nullptr) {
        out_ep_name = "CUDA(gpu" + std::to_string(device_id) + ")";
        return true;
    }
    Ort::GetApi().ReleaseStatus(st);
    return false;
}

bool TryAppendOpenVinoGpuViaApi(Ort::SessionOptions& opts, std::string& out_ep_name) {
    OrtOpenVINOProviderOptions ov_opts{};
    ov_opts.device_type = "GPU_FP32";
    OrtStatus* st = Ort::GetApi().SessionOptionsAppendExecutionProvider_OpenVINO(opts, &ov_opts);
    if (st == nullptr) {
        out_ep_name = "OpenVINO(GPU_FP32)";
        return true;
    }
    Ort::GetApi().ReleaseStatus(st);
    return false;
}

bool TryAppendWindowsGpuEp(Ort::SessionOptions& opts, int device_id, bool explicit_id, std::string& out_ep_name, bool& out_is_dml) {
    out_is_dml = false;
    if (ReadEnvFlag("AVB_FORCE_CPU")) {
        return false;
    }

    // Optional NVIDIA CUDA EP when explicitly preferred and CUDA runtime DLLs are installed.
    if (ReadEnvFlag("AVB_ONNX_PREFER_CUDA") && TryAppendCudaViaApi(opts, device_id, out_ep_name)) {
        return true;
    }

    // Default universal Windows GPU EP: DirectML accelerates ALL AMD Radeon (RX 5000/6000/7000/9000 + Ryzen iGPU),
    // NVIDIA (GTX 16xx / RTX 20/30/40/50), Intel (Arc A/B + Core Ultra / Iris Xe / UHD), and Qualcomm Adreno GPUs
    // via Direct3D 12 with zero SDK installs. Skip software WARP adapters and auto-pick the discrete GPU on laptops.
    const SelectedWindowsGpu picked = PickBestWindowsHardwareGpu(device_id, explicit_id);
    if (picked.adapter_index >= 0) {
        HMODULE ort_mod = GetModuleHandleA("onnxruntime.dll");
        if (ort_mod == nullptr) {
            ort_mod = LoadLibraryA("onnxruntime.dll");
        }
        if (ort_mod != nullptr) {
            auto append_dml = reinterpret_cast<AppendDmlFn>(
                GetProcAddress(ort_mod, "OrtSessionOptionsAppendExecutionProvider_DML"));
            if (append_dml != nullptr) {
                opts.DisableMemPattern();
                opts.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
                OrtStatus* st = append_dml(opts, picked.adapter_index);
                if (st == nullptr) {
                    out_ep_name = "DirectML(gpu" + std::to_string(picked.adapter_index);
                    if (!picked.adapter_name.empty()) {
                        out_ep_name += ":" + picked.adapter_name;
                    }
                    out_ep_name += ")";
                    out_is_dml = true;
                    return true;
                }
                Ort::GetApi().ReleaseStatus(st);
            }
        }
    }

    // Fallbacks when DirectML is unavailable (e.g. CUDA-only or OpenVINO-only onnxruntime builds).
    if (TryAppendCudaViaApi(opts, device_id, out_ep_name)) {
        return true;
    }
    return TryAppendOpenVinoGpuViaApi(opts, out_ep_name);
}
#else
const std::string& ToOrtPath(const std::string& utf8) {
    return utf8;
}
#endif

#if defined(__linux__)
bool TryAppendLinuxGpuEp(Ort::SessionOptions& opts, int device_id, std::string& out_ep_name) {
    if (ReadEnvFlag("AVB_FORCE_CPU")) {
        return false;
    }
    const OrtApi& api = Ort::GetApi();
    // 1. NVIDIA CUDA EP (loads libonnxruntime_providers_cuda.so when installed)
    {
        OrtCUDAProviderOptions cuda_opts{};
        cuda_opts.device_id = device_id;
        OrtStatus* st = api.SessionOptionsAppendExecutionProvider_CUDA(opts, &cuda_opts);
        if (st == nullptr) {
            out_ep_name = "CUDA(gpu" + std::to_string(device_id) + ")";
            return true;
        }
        api.ReleaseStatus(st);
    }
    // 2. AMD ROCm / HIP EP (loads libonnxruntime_providers_rocm.so when installed)
    {
        OrtROCMProviderOptions rocm_opts{};
        rocm_opts.device_id = device_id;
        OrtStatus* st = api.SessionOptionsAppendExecutionProvider_ROCM(opts, &rocm_opts);
        if (st == nullptr) {
            out_ep_name = "ROCm(gpu" + std::to_string(device_id) + ")";
            return true;
        }
        api.ReleaseStatus(st);
    }
    // 3. AMD MIGraphX EP (loads libonnxruntime_providers_migraphx.so when installed)
    {
        OrtMIGraphXProviderOptions mgx_opts{};
        mgx_opts.device_id = device_id;
        OrtStatus* st = api.SessionOptionsAppendExecutionProvider_MIGraphX(opts, &mgx_opts);
        if (st == nullptr) {
            out_ep_name = "MIGraphX(gpu" + std::to_string(device_id) + ")";
            return true;
        }
        api.ReleaseStatus(st);
    }
    // 4. Intel OpenVINO GPU EP (Intel Arc A/B, Core Ultra Arc iGPU, Iris Xe / UHD on Linux)
    {
        OrtOpenVINOProviderOptions ov_opts{};
        ov_opts.device_type = "GPU_FP32";
        OrtStatus* st = api.SessionOptionsAppendExecutionProvider_OpenVINO(opts, &ov_opts);
        if (st == nullptr) {
            out_ep_name = "OpenVINO(GPU_FP32)";
            return true;
        }
        api.ReleaseStatus(st);
    }
    return false;
}
#endif

} // namespace

struct OnnxVoiceEngine::Impl {
    Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "VoiceBridgeStudio"};
    std::unique_ptr<Ort::Session> content_session;
    std::unique_ptr<Ort::Session> f0_session;
    std::unique_ptr<Ort::Session> vocoder_session;

    VoiceProfileConfig cfg{};
    AnimePitchMapper pitch_mapper{AnimeVoiceTuning{}};
    std::string active_provider = "CPU";
    bool serialize_front_sessions = false;
    bool loaded = false;

    // Pre-allocated staging buffers (zero runtime heap allocations in RunWindow)
    std::vector<float> audio_16k_staging;
    std::vector<float> audio_16k_vtlp_staging;
    std::vector<float> f0_mapped_staging;
    CepstralVtlpWarper16k vtlp_warper;
    FeatureIndex feature_index;
    size_t vocoder_expected_frames = 0;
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

    const bool explicit_gpu_id = HasEnvVar("AVB_GPU_DEVICE_ID");
    const int gpu_device_id = std::max(0, ReadEnvInt("AVB_GPU_DEVICE_ID", 0));
    bool any_dml = false;

    const auto create_one = [&](const std::string& path, bool prefer_coreml, int threads, std::string& used_ep, std::string& err)
        -> std::unique_ptr<Ort::Session> {
        const auto ort_path = ToOrtPath(path);
#if defined(_WIN32)
        (void)prefer_coreml;
        try {
            Ort::SessionOptions gpu_opts;
            gpu_opts.SetIntraOpNumThreads(threads);
            gpu_opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
            std::string ep_label;
            bool is_dml = false;
            if (TryAppendWindowsGpuEp(gpu_opts, gpu_device_id, explicit_gpu_id, ep_label, is_dml)) {
                auto sess = std::make_unique<Ort::Session>(impl_->env, ort_path.c_str(), gpu_opts);
                used_ep = ep_label;
                if (is_dml) {
                    any_dml = true;
                }
                return sess;
            }
        } catch (const std::exception& ex) {
            std::cerr << "[WARN] Windows GPU EP load failed for " << path << " (" << ex.what()
                      << "); falling back to FP32 CPU.\n";
        }
#elif defined(__linux__)
        (void)prefer_coreml;
        (void)explicit_gpu_id;
        try {
            Ort::SessionOptions gpu_opts;
            gpu_opts.SetIntraOpNumThreads(threads);
            gpu_opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
            std::string ep_label;
            if (TryAppendLinuxGpuEp(gpu_opts, gpu_device_id, ep_label)) {
                auto sess = std::make_unique<Ort::Session>(impl_->env, ort_path.c_str(), gpu_opts);
                used_ep = ep_label;
                return sess;
            }
        } catch (const std::exception& ex) {
            std::cerr << "[WARN] Linux GPU EP load failed for " << path << " (" << ex.what()
                      << "); falling back to FP32 CPU.\n";
        }
#elif defined(__APPLE__) && defined(AVB_HAS_COREML_HEADER)
        (void)gpu_device_id;
        (void)explicit_gpu_id;
        if (prefer_coreml && !ReadEnvFlag("AVB_FORCE_CPU")) {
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
        (void)gpu_device_id;
        (void)explicit_gpu_id;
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
    // ContentVec and RMVPE execute concurrently on CPU, so split threads cleanly to avoid oversubscription.
    const int front_threads = std::max(2, voc_threads / 2);

    const auto file_size_bytes = [](const std::string& p) -> uint64_t {
        std::error_code ec;
        const auto sz = std::filesystem::file_size(p, ec);
        return ec ? 0ULL : static_cast<uint64_t>(sz);
    };

    // On Apple Silicon, compact self-trained models (<= 45 MB) benefit from CoreML, whereas
    // full SOTA RVC v2 graphs (> 45 MB) suffer CoreML FP16 underflow in RMVPE and partition overhead.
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

    // DirectML uses a single D3D12 command queue per device; serialize ContentVec + RMVPE on DML
    // to prevent driver-level queue contention on AMD Radeon & NVIDIA WDDM drivers.
    impl_->serialize_front_sessions = any_dml;
    impl_->active_provider = "content=" + ep_content + ",f0=" + ep_f0 + ",voc=" + ep_voc;

    const size_t total_window_16k =
        (static_cast<size_t>(config.streaming.context_samples) +
         static_cast<size_t>(config.streaming.hop_samples) +
         static_cast<size_t>(config.streaming.lookahead_samples)) / 3;
    impl_->audio_16k_staging.assign(total_window_16k, 0.0f);
    impl_->audio_16k_vtlp_staging.assign(total_window_16k, 0.0f);
    impl_->f0_mapped_staging.assign(1024, 0.0f);

    // Auto-discover optional sibling target-speaker feature index (`feature_index.vbidx`)
    impl_->feature_index.Clear();
    {
        std::error_code ec;
        const auto voc_path = std::filesystem::path(*config.models.vocoder_generator_engine);
        const auto idx_path = voc_path.parent_path() / "feature_index.vbidx";
        if (std::filesystem::exists(idx_path, ec)) {
            std::string idx_err;
            if (!impl_->feature_index.Load(idx_path.string(), idx_err)) {
                std::cerr << "[WARN] Failed to load feature index (" << idx_err << "); continuing without kNN index.\n";
            }
        }
    }

    impl_->vocoder_expected_frames = 0;
    try {
        auto voc_in0 = impl_->vocoder_session->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
        if (voc_in0.size() >= 2 && voc_in0[1] > 0) {
            impl_->vocoder_expected_frames = static_cast<size_t>(voc_in0[1]);
        }
    } catch (...) {
        impl_->vocoder_expected_frames = 0;
    }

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
            impl_->audio_16k_vtlp_staging.resize(input_window_16k_len);
        }
        std::memcpy(
            impl_->audio_16k_staging.data(),
            input_window_16k,
            input_window_16k_len * sizeof(float));

        // Pre-ContentVec cepstral VTLP vocal-tract formant pre-alignment for cross-gender conversion
        // (RMVPE still receives unmodified audio_16k_staging so F0 extraction stays 100% pure).
        const float vtlp_alpha =
            std::clamp(1.0f + 0.014f * impl_->cfg.tuning.pitch_shift_semitones, 0.86f, 1.18f);
        impl_->vtlp_warper.ProcessWindow(
            impl_->audio_16k_staging.data(),
            impl_->audio_16k_vtlp_staging.data(),
            input_window_16k_len,
            vtlp_alpha);

        Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        const int64_t audio_shape[2] = {1, static_cast<int64_t>(input_window_16k_len)};
        Ort::Value content_audio_tensor = Ort::Value::CreateTensor<float>(
            mem, impl_->audio_16k_vtlp_staging.data(), impl_->audio_16k_vtlp_staging.size(), audio_shape, 2);
        Ort::Value f0_audio_tensor = Ort::Value::CreateTensor<float>(
            mem, impl_->audio_16k_staging.data(), impl_->audio_16k_staging.size(), audio_shape, 2);

        const char* in_audio_names[] = {"audio_16k"};
        const char* out_feat_names[] = {"feats"};
        const char* out_f0_names[] = {"f0_hz"};

        std::vector<Ort::Value> feat_outs;
        std::vector<Ort::Value> f0_outs;
        if (impl_->serialize_front_sessions) {
            feat_outs = impl_->content_session->Run(
                Ort::RunOptions{nullptr}, in_audio_names, &content_audio_tensor, 1, out_feat_names, 1);
            f0_outs = impl_->f0_session->Run(
                Ort::RunOptions{nullptr}, in_audio_names, &f0_audio_tensor, 1, out_f0_names, 1);
        } else {
            auto f0_future = std::async(std::launch::async, [&]() {
                return impl_->f0_session->Run(
                    Ort::RunOptions{nullptr}, in_audio_names, &f0_audio_tensor, 1, out_f0_names, 1);
            });
            feat_outs = impl_->content_session->Run(
                Ort::RunOptions{nullptr}, in_audio_names, &content_audio_tensor, 1, out_feat_names, 1);
            f0_outs = f0_future.get();
        }

        const size_t f0_len = f0_outs[0].GetTensorTypeAndShapeInfo().GetElementCount();
        if (impl_->f0_mapped_staging.size() < f0_len) {
            impl_->f0_mapped_staging.resize(f0_len, 0.0f);
        }
        const float* f0_raw = f0_outs[0].GetTensorData<float>();
        impl_->pitch_mapper.TransformF0(f0_raw, impl_->f0_mapped_staging.data(), f0_len);

        const auto feat_shape = feat_outs[0].GetTensorTypeAndShapeInfo().GetShape();
        const size_t feat_frames = (feat_shape.size() >= 2 && feat_shape[1] > 0)
                                       ? static_cast<size_t>(feat_shape[1])
                                       : f0_len;
        const size_t feat_dim = (feat_shape.size() >= 3 && feat_shape[2] > 0)
                                    ? static_cast<size_t>(feat_shape[2])
                                    : 768;
        const size_t avail_frames = std::min(feat_frames, f0_len);
        const size_t voc_frames = (impl_->vocoder_expected_frames > 0 && impl_->vocoder_expected_frames <= avail_frames)
                                      ? impl_->vocoder_expected_frames
                                      : avail_frames;
        const size_t start_frame = avail_frames - voc_frames;

        float* feat_data = feat_outs[0].GetTensorMutableData<float>();
        if (impl_->feature_index.IsLoaded() && impl_->cfg.tuning.index_blend_rate > 1e-4f) {
            impl_->feature_index.ApplyInPlace(
                feat_data + start_frame * feat_dim,
                impl_->f0_mapped_staging.data() + start_frame,
                voc_frames,
                feat_dim,
                impl_->cfg.tuning.index_blend_rate,
                impl_->cfg.tuning.protect_voiceless);
        }
        const int64_t voc_feat_shape[3] = {1, static_cast<int64_t>(voc_frames), static_cast<int64_t>(feat_dim)};
        Ort::Value feat_slice_tensor = Ort::Value::CreateTensor<float>(
            mem, feat_data + start_frame * feat_dim, voc_frames * feat_dim, voc_feat_shape, 3);

        const int64_t f0_shape[2] = {1, static_cast<int64_t>(voc_frames)};
        Ort::Value f0_mapped_tensor = Ort::Value::CreateTensor<float>(
            mem, impl_->f0_mapped_staging.data() + start_frame, voc_frames, f0_shape, 2);

        float formant_val = impl_->cfg.tuning.formant_shift_semitones;
        const int64_t formant_shape[1] = {1};
        Ort::Value formant_tensor = Ort::Value::CreateTensor<float>(
            mem, &formant_val, 1, formant_shape, 1);

        const char* voc_in_names[] = {"feats", "f0_hz", "formant_shift"};
        const char* voc_out_names[] = {"audio_48k"};
        std::vector<Ort::Value> voc_inputs;
        voc_inputs.reserve(3);
        voc_inputs.push_back(std::move(feat_slice_tensor));
        voc_inputs.push_back(std::move(f0_mapped_tensor));
        voc_inputs.push_back(std::move(formant_tensor));

        auto voc_outs = impl_->vocoder_session->Run(
            Ort::RunOptions{nullptr}, voc_in_names, voc_inputs.data(), voc_inputs.size(), voc_out_names, 1);

        const size_t total_out = voc_outs[0].GetTensorTypeAndShapeInfo().GetElementCount();
        if (total_out < out_candidate_len) {
            out_error = "ONNX vocoder output smaller than SOLA candidate length";
            return false;
        }
        const float* voc_ptr = voc_outs[0].GetTensorData<float>();
        const size_t lookahead = impl_->cfg.streaming.lookahead_samples;
        const size_t start = (total_out >= out_candidate_len + lookahead)
                                 ? (total_out - lookahead - out_candidate_len)
                                 : (total_out - out_candidate_len);
        std::memcpy(out_candidate_48k, voc_ptr + start, out_candidate_len * sizeof(float));
        return true;
    } catch (const Ort::Exception& ex) {
        out_error = std::string("ONNX Runtime inference error: ") + ex.what();
        return false;
    } catch (const std::exception& ex) {
        out_error = std::string("ONNX engine exception: ") + ex.what();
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

std::string OnnxVoiceEngine::BackendName() const {
    return "ONNXRuntime[" + impl_->active_provider + "]";
}

#else

struct OnnxVoiceEngine::Impl {};
OnnxVoiceEngine::OnnxVoiceEngine() : impl_(std::make_unique<Impl>()) {}
OnnxVoiceEngine::~OnnxVoiceEngine() = default;

bool OnnxVoiceEngine::Load(const VoiceProfileConfig& /*config*/, std::string& out_error) {
    out_error =
        "avb_host was built without ONNX Runtime (AVB_ENABLE_ONNXRUNTIME=OFF). "
        "Run ./scripts/setup_mac.sh or scripts\\setup_windows.ps1 to enable ONNX Runtime (DirectML/CUDA/ROCm/CoreML).";
    return false;
}

bool OnnxVoiceEngine::RunWindow(
    const float* /*input_window_48k*/,
    size_t /*input_window_len*/,
    const float* /*input_window_16k*/,
    size_t /*input_window_16k_len*/,
    float* /*out_candidate_48k*/,
    size_t /*out_candidate_len*/,
    std::string& out_error) {
    out_error = "ONNX Runtime backend not compiled into this binary";
    return false;
}

void OnnxVoiceEngine::UpdateTuning(const AnimeVoiceTuning& /*tuning*/) {}
void OnnxVoiceEngine::Reset() {}

std::string OnnxVoiceEngine::BackendName() const {
    return "ONNXRuntime-Disabled";
}

#endif

} // namespace avb
