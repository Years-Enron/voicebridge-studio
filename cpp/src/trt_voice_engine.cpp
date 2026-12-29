#include "avb/trt_voice_engine.hpp"
#include "avb/config_loader.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <vector>

#if defined(AVB_ENABLE_TENSORRT)
#include <NvInfer.h>
#include <cuda_runtime_api.h>
#endif

namespace avb {

#if defined(AVB_ENABLE_TENSORRT)

namespace {

class TrtLogger final : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kWARNING && msg != nullptr) {
            last_warning_ = msg;
        }
    }
    const std::string& LastWarning() const noexcept { return last_warning_; }

private:
    std::string last_warning_;
};

struct EngineSlot {
    std::unique_ptr<nvinfer1::ICudaEngine> engine;
    std::unique_ptr<nvinfer1::IExecutionContext> context;
    void* d_in0 = nullptr;
    void* d_in1 = nullptr;
    void* d_in2 = nullptr;
    void* d_out0 = nullptr;
    size_t in0_bytes = 0;
    size_t in1_bytes = 0;
    size_t in2_bytes = 0;
    size_t out0_bytes = 0;

    void Release() noexcept {
        if (d_in0) { cudaFree(d_in0); d_in0 = nullptr; }
        if (d_in1) { cudaFree(d_in1); d_in1 = nullptr; }
        if (d_in2) { cudaFree(d_in2); d_in2 = nullptr; }
        if (d_out0) { cudaFree(d_out0); d_out0 = nullptr; }
        context.reset();
        engine.reset();
    }
    ~EngineSlot() { Release(); }
};

bool LoadBinaryFile(const std::string& path, std::vector<char>& out_bytes, std::string& out_error) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        out_error = "Failed to open TensorRT engine file: " + path;
        return false;
    }
    const std::streamsize sz = ifs.tellg();
    if (sz <= 0) {
        out_error = "TensorRT engine file is empty: " + path;
        return false;
    }
    out_bytes.resize(static_cast<size_t>(sz));
    ifs.seekg(0, std::ios::beg);
    if (!ifs.read(out_bytes.data(), sz)) {
        out_error = "Failed to read TensorRT engine file: " + path;
        return false;
    }
    return true;
}

bool DeserializeSlot(
    nvinfer1::IRuntime& runtime,
    const std::string& path,
    EngineSlot& slot,
    std::string& out_error) {
    std::vector<char> plan;
    if (!LoadBinaryFile(path, plan, out_error)) {
        return false;
    }
    slot.engine.reset(runtime.deserializeCudaEngine(plan.data(), plan.size()));
    if (!slot.engine) {
        out_error = "TensorRT failed to deserialize engine (check TensorRT version and GPU SM): " + path;
        return false;
    }
    slot.context.reset(slot.engine->createExecutionContext());
    if (!slot.context) {
        out_error = "TensorRT failed to create execution context for: " + path;
        return false;
    }
    return true;
}

size_t TensorVolumeBytes(const nvinfer1::Dims& dims, nvinfer1::DataType dtype) noexcept {
    size_t vol = 1;
    for (int i = 0; i < dims.nbDims; ++i) {
        if (dims.d[i] <= 0) {
            return 0;
        }
        vol *= static_cast<size_t>(dims.d[i]);
    }
    size_t elem_size = 4;
    switch (dtype) {
        case nvinfer1::DataType::kFLOAT: elem_size = 4; break;
        case nvinfer1::DataType::kHALF: elem_size = 2; break;
        case nvinfer1::DataType::kINT32: elem_size = 4; break;
        case nvinfer1::DataType::kINT64: elem_size = 8; break;
        default: elem_size = 4; break;
    }
    return vol * elem_size;
}

} // namespace

struct TensorRtVoiceEngine::Impl {
    TrtLogger logger;
    std::unique_ptr<nvinfer1::IRuntime> runtime;
    cudaStream_t stream = nullptr;

    EngineSlot content_slot;
    EngineSlot f0_slot;
    EngineSlot vocoder_slot;

    // Pinned host staging buffers allocated once during Load().
    float* h_in_16k = nullptr;
    float* h_f0_raw = nullptr;
    float* h_f0_mapped = nullptr;
    float* h_formant_shift = nullptr;
    float* h_out_48k = nullptr;
    size_t f0_frames = 0;
    size_t out_48k_samples = 0;

    VoiceProfileConfig cfg{};
    AnimePitchMapper pitch_mapper{AnimeVoiceTuning{}};
    bool loaded = false;

    void Release() noexcept {
        if (stream) {
            cudaStreamSynchronize(stream);
        }
        content_slot.Release();
        f0_slot.Release();
        vocoder_slot.Release();
        if (h_in_16k) { cudaFreeHost(h_in_16k); h_in_16k = nullptr; }
        if (h_f0_raw) { cudaFreeHost(h_f0_raw); h_f0_raw = nullptr; }
        if (h_f0_mapped) { cudaFreeHost(h_f0_mapped); h_f0_mapped = nullptr; }
        if (h_formant_shift) { cudaFreeHost(h_formant_shift); h_formant_shift = nullptr; }
        if (h_out_48k) { cudaFreeHost(h_out_48k); h_out_48k = nullptr; }
        if (stream) {
            cudaStreamDestroy(stream);
            stream = nullptr;
        }
        runtime.reset();
        loaded = false;
    }

    ~Impl() { Release(); }
};

TensorRtVoiceEngine::TensorRtVoiceEngine() : impl_(std::make_unique<Impl>()) {}
TensorRtVoiceEngine::~TensorRtVoiceEngine() = default;

bool TensorRtVoiceEngine::Load(const VoiceProfileConfig& config, std::string& out_error) {
    impl_->Release();

    auto valid = ValidateConfig(config);
    if (!valid.ok) {
        out_error = valid.error;
        return false;
    }
    if (!config.models.content_encoder_engine.has_value() ||
        !config.models.f0_extractor_engine.has_value() ||
        !config.models.vocoder_generator_engine.has_value()) {
        out_error =
            "Model engine paths are unset in profile config. Export ONNX with python/sota/export_rvc_v2_onnx.py and "
            "build TensorRT engines with python/03_export_trt_sm120.py first, or use --dsp-anime / --passthrough.";
        return false;
    }

    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count <= 0) {
        out_error = "No CUDA GPU detected.";
        return false;
    }

    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) {
        out_error = "Failed to query CUDA device properties.";
        return false;
    }
    const std::string actual_sm =
        "sm_" + std::to_string(prop.major) + std::to_string(prop.minor);
    if (!config.models.expected_gpu_sm.empty() && actual_sm != config.models.expected_gpu_sm) {
        out_error = "GPU compute capability mismatch: detected " + actual_sm +
                    " (" + std::string(prop.name) + "), config expects " +
                    config.models.expected_gpu_sm +
                    ". Rebuild .engine files on this GPU with python/03_export_trt_sm120.py.";
        return false;
    }

    if (cudaStreamCreateWithFlags(&impl_->stream, cudaStreamNonBlocking) != cudaSuccess) {
        out_error = "Failed to create non-blocking CUDA stream.";
        return false;
    }

    impl_->runtime.reset(nvinfer1::createInferRuntime(impl_->logger));
    if (!impl_->runtime) {
        out_error = "Failed to create TensorRT IRuntime.";
        impl_->Release();
        return false;
    }

    if (!DeserializeSlot(*impl_->runtime, *config.models.content_encoder_engine, impl_->content_slot, out_error) ||
        !DeserializeSlot(*impl_->runtime, *config.models.f0_extractor_engine, impl_->f0_slot, out_error) ||
        !DeserializeSlot(*impl_->runtime, *config.models.vocoder_generator_engine, impl_->vocoder_slot, out_error)) {
        impl_->Release();
        return false;
    }

    // Bind fixed tensor contracts exported by python/03_export_trt_sm120.py:
    // ContentVec: input "audio_16k" [1, T16] -> output "feats" [1, F, C]
    // RMVPE:      input "audio_16k" [1, T16] -> output "f0_hz" [1, F]
    // Vocoder:    inputs "feats" [1, F, C], "f0_hz" [1, F], "formant_shift" [1] -> output "audio_48k" [1, T48]
    const auto alloc_tensor = [&](EngineSlot& slot, const char* name, void*& ptr, size_t& bytes) -> bool {
        const auto dims = slot.engine->getTensorShape(name);
        const auto dtype = slot.engine->getTensorDataType(name);
        bytes = TensorVolumeBytes(dims, dtype);
        if (bytes == 0) {
            out_error = std::string("Dynamic or missing tensor shape for '") + name +
                        "'. Export fixed-shape streaming ONNX/TensorRT engines.";
            return false;
        }
        if (cudaMalloc(&ptr, bytes) != cudaSuccess) {
            out_error = std::string("cudaMalloc failed for tensor '") + name + "'";
            return false;
        }
        if (!slot.context->setTensorAddress(name, ptr)) {
            out_error = std::string("setTensorAddress failed for tensor '") + name + "'";
            return false;
        }
        return true;
    };

    if (!alloc_tensor(impl_->content_slot, "audio_16k", impl_->content_slot.d_in0, impl_->content_slot.in0_bytes) ||
        !alloc_tensor(impl_->content_slot, "feats", impl_->content_slot.d_out0, impl_->content_slot.out0_bytes) ||
        !alloc_tensor(impl_->f0_slot, "audio_16k", impl_->f0_slot.d_in0, impl_->f0_slot.in0_bytes) ||
        !alloc_tensor(impl_->f0_slot, "f0_hz", impl_->f0_slot.d_out0, impl_->f0_slot.out0_bytes) ||
        !alloc_tensor(impl_->vocoder_slot, "feats", impl_->vocoder_slot.d_in0, impl_->vocoder_slot.in0_bytes) ||
        !alloc_tensor(impl_->vocoder_slot, "f0_hz", impl_->vocoder_slot.d_in1, impl_->vocoder_slot.in1_bytes) ||
        !alloc_tensor(impl_->vocoder_slot, "formant_shift", impl_->vocoder_slot.d_in2, impl_->vocoder_slot.in2_bytes) ||
        !alloc_tensor(impl_->vocoder_slot, "audio_48k", impl_->vocoder_slot.d_out0, impl_->vocoder_slot.out0_bytes)) {
        impl_->Release();
        return false;
    }

    if (impl_->content_slot.out0_bytes < impl_->vocoder_slot.in0_bytes ||
        impl_->f0_slot.out0_bytes < impl_->vocoder_slot.in1_bytes) {
        out_error = "Frontend ContentVec/RMVPE output smaller than Vocoder input tensor.";
        impl_->Release();
        return false;
    }

    impl_->f0_frames = impl_->f0_slot.out0_bytes / sizeof(float);
    impl_->out_48k_samples = impl_->vocoder_slot.out0_bytes / sizeof(float);

    if (cudaMallocHost(&impl_->h_in_16k, impl_->content_slot.in0_bytes) != cudaSuccess ||
        cudaMallocHost(&impl_->h_f0_raw, impl_->f0_slot.out0_bytes) != cudaSuccess ||
        cudaMallocHost(&impl_->h_f0_mapped, impl_->f0_slot.out0_bytes) != cudaSuccess ||
        cudaMallocHost(&impl_->h_formant_shift, sizeof(float)) != cudaSuccess ||
        cudaMallocHost(&impl_->h_out_48k, impl_->vocoder_slot.out0_bytes) != cudaSuccess) {
        out_error = "Failed to allocate pinned host staging memory.";
        impl_->Release();
        return false;
    }

    impl_->cfg = config;
    impl_->pitch_mapper = AnimePitchMapper(config.tuning);
    impl_->loaded = true;
    return true;
}

bool TensorRtVoiceEngine::RunWindow(
    const float* /*input_window_48k*/,
    size_t /*input_window_len*/,
    const float* input_window_16k,
    size_t input_window_16k_len,
    float* out_candidate_48k,
    size_t out_candidate_len,
    std::string& out_error) {
    if (!impl_->loaded) {
        out_error = "TensorRtVoiceEngine::RunWindow called before Load()";
        return false;
    }
    const size_t expected_16k = impl_->content_slot.in0_bytes / sizeof(float);
    if (input_window_16k_len != expected_16k) {
        out_error = "16 kHz input window length (" + std::to_string(input_window_16k_len) +
                    ") does not match TensorRT engine input (" + std::to_string(expected_16k) + ")";
        return false;
    }
    if (impl_->out_48k_samples < out_candidate_len) {
        out_error = "Vocoder output tensor shorter than required SOLA candidate window.";
        return false;
    }

    std::memcpy(impl_->h_in_16k, input_window_16k, impl_->content_slot.in0_bytes);

    // 1. Copy 16 kHz window to GPU and launch ContentVec + RMVPE
    if (cudaMemcpyAsync(impl_->content_slot.d_in0, impl_->h_in_16k, impl_->content_slot.in0_bytes,
                        cudaMemcpyHostToDevice, impl_->stream) != cudaSuccess ||
        cudaMemcpyAsync(impl_->f0_slot.d_in0, impl_->h_in_16k, impl_->f0_slot.in0_bytes,
                        cudaMemcpyHostToDevice, impl_->stream) != cudaSuccess) {
        out_error = "cudaMemcpyAsync H2D failed for audio_16k.";
        return false;
    }

    if (!impl_->content_slot.context->enqueueV3(impl_->stream) ||
        !impl_->f0_slot.context->enqueueV3(impl_->stream)) {
        out_error = "TensorRT enqueueV3 failed on ContentVec or RMVPE.";
        return false;
    }

    // 2. Pull tiny F0 contour (~12-20 floats) to host for anime pitch/variance shaping
    if (cudaMemcpyAsync(impl_->h_f0_raw, impl_->f0_slot.d_out0, impl_->f0_slot.out0_bytes,
                        cudaMemcpyDeviceToHost, impl_->stream) != cudaSuccess ||
        cudaStreamSynchronize(impl_->stream) != cudaSuccess) {
        out_error = "CUDA sync/copy failed after RMVPE.";
        return false;
    }

    impl_->pitch_mapper.TransformF0(impl_->h_f0_raw, impl_->h_f0_mapped, impl_->f0_frames);

    // 3. Feed trailing slice of device-resident ContentVec features + mapped F0 + formant shift to 48 kHz vocoder
    *impl_->h_formant_shift = impl_->cfg.tuning.formant_shift_semitones;
    const size_t feat_byte_offset = impl_->content_slot.out0_bytes - impl_->vocoder_slot.in0_bytes;
    const size_t voc_f0_frames = impl_->vocoder_slot.in1_bytes / sizeof(float);
    const size_t f0_frame_offset = impl_->f0_frames - voc_f0_frames;
    const auto* feat_src = static_cast<const uint8_t*>(impl_->content_slot.d_out0) + feat_byte_offset;
    if (cudaMemcpyAsync(impl_->vocoder_slot.d_in0, feat_src,
                        impl_->vocoder_slot.in0_bytes, cudaMemcpyDeviceToDevice, impl_->stream) != cudaSuccess ||
        cudaMemcpyAsync(impl_->vocoder_slot.d_in1, impl_->h_f0_mapped + f0_frame_offset,
                        impl_->vocoder_slot.in1_bytes, cudaMemcpyHostToDevice, impl_->stream) != cudaSuccess ||
        cudaMemcpyAsync(impl_->vocoder_slot.d_in2, impl_->h_formant_shift, sizeof(float),
                        cudaMemcpyHostToDevice, impl_->stream) != cudaSuccess) {
        out_error = "cudaMemcpyAsync failed for Vocoder inputs.";
        return false;
    }

    if (!impl_->vocoder_slot.context->enqueueV3(impl_->stream)) {
        out_error = "TensorRT enqueueV3 failed on 48 kHz Vocoder.";
        return false;
    }

    if (cudaMemcpyAsync(impl_->h_out_48k, impl_->vocoder_slot.d_out0,
                        impl_->vocoder_slot.out0_bytes, cudaMemcpyDeviceToHost, impl_->stream) != cudaSuccess ||
        cudaStreamSynchronize(impl_->stream) != cudaSuccess) {
        out_error = "CUDA sync/copy failed after 48 kHz Vocoder.";
        return false;
    }

    // Emit candidate region BEFORE the right-hand lookahead tail to avoid neural boundary artifacts.
    const size_t lookahead = impl_->cfg.streaming.lookahead_samples;
    const size_t offset = (impl_->out_48k_samples >= out_candidate_len + lookahead)
                              ? (impl_->out_48k_samples - lookahead - out_candidate_len)
                              : (impl_->out_48k_samples - out_candidate_len);
    std::memcpy(out_candidate_48k, impl_->h_out_48k + offset, out_candidate_len * sizeof(float));
    return true;
}

void TensorRtVoiceEngine::UpdateTuning(const AnimeVoiceTuning& tuning) {
    impl_->cfg.tuning = tuning;
    impl_->pitch_mapper.UpdateTuning(tuning);
}

void TensorRtVoiceEngine::Reset() {
    impl_->pitch_mapper.Reset();
}

#else

struct TensorRtVoiceEngine::Impl {};

TensorRtVoiceEngine::TensorRtVoiceEngine() : impl_(std::make_unique<Impl>()) {}
TensorRtVoiceEngine::~TensorRtVoiceEngine() = default;

bool TensorRtVoiceEngine::Load(const VoiceProfileConfig& /*config*/, std::string& out_error) {
    out_error =
        "This binary was compiled without TensorRT support (-DAVB_ENABLE_TENSORRT=OFF). "
        "Build on Windows 11 x64 with CUDA 12.8+ and TensorRT 10.8+ to enable GPU inference.";
    return false;
}

bool TensorRtVoiceEngine::RunWindow(
    const float*, size_t, const float*, size_t, float*, size_t, std::string& out_error) {
    out_error = "TensorRT backend is disabled in this build.";
    return false;
}

void TensorRtVoiceEngine::UpdateTuning(const AnimeVoiceTuning&) {}
void TensorRtVoiceEngine::Reset() {}

#endif

} // namespace avb
