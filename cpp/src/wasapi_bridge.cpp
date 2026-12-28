#include "avb/audio_bridge.hpp"

#if defined(_WIN32)

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <initguid.h>
#include <audioclient.h>
#include <avrt.h>
#include <mmdeviceapi.h>
#include <propsys.h>
#include <functiondiscoverykeys_devpkey.h>
#include <wrl/client.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <future>
#include <sstream>
#include <thread>

using Microsoft::WRL::ComPtr;

namespace avb {

namespace {

std::string WideToUtf8(const wchar_t* wstr) {
    if (wstr == nullptr || *wstr == L'\0') {
        return {};
    }
    const int needed = WideCharToMultiByte(CP_UTF8, 0, wstr, -1, nullptr, 0, nullptr, nullptr);
    if (needed <= 1) {
        return {};
    }
    std::string out(static_cast<size_t>(needed - 1), '\0');
    WideCharToMultiByte(CP_UTF8, 0, wstr, -1, out.data(), needed, nullptr, nullptr);
    return out;
}

std::string FormatHr(const char* stage, HRESULT hr) {
    std::ostringstream oss;
    oss << stage << " (HRESULT=0x" << std::hex << static_cast<unsigned long>(hr) << ")";
    return oss.str();
}

struct ScopedComInit {
    HRESULT hr = E_FAIL;
    ScopedComInit() { hr = CoInitializeEx(nullptr, COINIT_MULTITHREADED); }
    ~ScopedComInit() {
        if (SUCCEEDED(hr)) {
            CoUninitialize();
        }
    }
};

struct ScopedCoTaskMem {
    void* ptr = nullptr;
    ~ScopedCoTaskMem() {
        if (ptr != nullptr) {
            CoTaskMemFree(ptr);
        }
    }
};

struct ScopedHandle {
    HANDLE h = nullptr;
    ~ScopedHandle() {
        if (h != nullptr) {
            CloseHandle(h);
        }
    }
};

struct ScopedMmcss {
    HANDLE handle = nullptr;
    explicit ScopedMmcss(const wchar_t* task_name) {
        DWORD task_index = 0;
        handle = AvSetMmThreadCharacteristicsW(task_name, &task_index);
    }
    ~ScopedMmcss() {
        if (handle != nullptr) {
            AvRevertMmThreadCharacteristics(handle);
        }
    }
};

WAVEFORMATEX MakeMonoFloatFormat(uint32_t sample_rate) {
    WAVEFORMATEX wf{};
    wf.wFormatTag = WAVE_FORMAT_IEEE_FLOAT;
    wf.nChannels = 1;
    wf.nSamplesPerSec = sample_rate;
    wf.wBitsPerSample = 32;
    wf.nBlockAlign = static_cast<WORD>(wf.nChannels * (wf.wBitsPerSample / 8));
    wf.nAvgBytesPerSec = wf.nSamplesPerSec * wf.nBlockAlign;
    wf.cbSize = 0;
    return wf;
}

bool FindDeviceBySubstring(
    IMMDeviceEnumerator* enumerator,
    EDataFlow flow,
    const std::string& match_sub,
    ComPtr<IMMDevice>& out_device,
    std::string& out_error) {
    if (match_sub.empty() || match_sub == "default") {
        HRESULT hr = enumerator->GetDefaultAudioEndpoint(flow, eCommunications, &out_device);
        if (FAILED(hr)) {
            hr = enumerator->GetDefaultAudioEndpoint(flow, eConsole, &out_device);
        }
        if (SUCCEEDED(hr) && out_device) {
            return true;
        }
        out_error = FormatHr("GetDefaultAudioEndpoint failed", hr);
        return false;
    }

    ComPtr<IMMDeviceCollection> collection;
    HRESULT hr = enumerator->EnumAudioEndpoints(flow, DEVICE_STATE_ACTIVE, &collection);
    if (FAILED(hr)) {
        out_error = FormatHr("EnumAudioEndpoints failed", hr);
        return false;
    }

    UINT count = 0;
    collection->GetCount(&count);
    for (UINT i = 0; i < count; ++i) {
        ComPtr<IMMDevice> dev;
        if (FAILED(collection->Item(i, &dev))) {
            continue;
        }
        ComPtr<IPropertyStore> store;
        if (FAILED(dev->OpenPropertyStore(STGM_READ, &store))) {
            continue;
        }
        PROPVARIANT var;
        PropVariantInit(&var);
        if (SUCCEEDED(store->GetValue(PKEY_Device_FriendlyName, &var)) && var.vt == VT_LPWSTR) {
            const std::string name = WideToUtf8(var.pwszVal);
            PropVariantClear(&var);
            if (name.find(match_sub) != std::string::npos) {
                out_device = dev;
                return true;
            }
        } else {
            PropVariantClear(&var);
        }
    }
    out_error = "No active WASAPI audio device matching '" + match_sub +
                "'. Run 'avb_host --list-devices' to inspect available endpoints.";
    return false;
}

} // namespace

struct AudioBridge::Impl {
    std::atomic<bool> running{false};
    std::thread capture_thread;
    std::thread render_thread;
};

AudioBridge::AudioBridge() : impl_(std::make_unique<Impl>()) {}
AudioBridge::~AudioBridge() { Stop(); }

std::string AudioBridge::PlatformBackendName() { return "Windows-WASAPI-MMCSS"; }

std::vector<AudioDeviceInfo> AudioBridge::ListDevices(std::string& out_error) {
    std::vector<AudioDeviceInfo> list;
    ScopedComInit com;
    ComPtr<IMMDeviceEnumerator> enumerator;
    HRESULT hr = CoCreateInstance(
        __uuidof(MMDeviceEnumerator), nullptr, CLSCTX_ALL, IID_PPV_ARGS(&enumerator));
    if (FAILED(hr)) {
        out_error = FormatHr("Failed to create MMDeviceEnumerator", hr);
        return list;
    }

    for (EDataFlow flow : {eCapture, eRender}) {
        ComPtr<IMMDeviceCollection> collection;
        if (FAILED(enumerator->EnumAudioEndpoints(flow, DEVICE_STATE_ACTIVE, &collection))) {
            continue;
        }
        UINT count = 0;
        collection->GetCount(&count);
        for (UINT i = 0; i < count; ++i) {
            ComPtr<IMMDevice> dev;
            if (FAILED(collection->Item(i, &dev))) {
                continue;
            }
            ScopedCoTaskMem dev_id;
            LPWSTR raw_id = nullptr;
            dev->GetId(&raw_id);
            dev_id.ptr = raw_id;

            ComPtr<IPropertyStore> store;
            std::string name;
            if (SUCCEEDED(dev->OpenPropertyStore(STGM_READ, &store))) {
                PROPVARIANT var;
                PropVariantInit(&var);
                if (SUCCEEDED(store->GetValue(PKEY_Device_FriendlyName, &var)) && var.vt == VT_LPWSTR) {
                    name = WideToUtf8(var.pwszVal);
                }
                PropVariantClear(&var);
            }

            uint32_t rate = 48000;
            uint32_t ch = 1;
            ComPtr<IAudioClient> client;
            if (SUCCEEDED(dev->Activate(__uuidof(IAudioClient), CLSCTX_ALL, nullptr,
                                        reinterpret_cast<void**>(client.GetAddressOf())))) {
                WAVEFORMATEX* mix = nullptr;
                if (SUCCEEDED(client->GetMixFormat(&mix)) && mix != nullptr) {
                    rate = mix->nSamplesPerSec;
                    ch = mix->nChannels;
                    CoTaskMemFree(mix);
                }
            }
            list.push_back({WideToUtf8(raw_id), name, flow == eCapture, rate, ch});
        }
    }
    return list;
}

bool AudioBridge::Start(
    const AudioRoutingConfig& routing,
    uint32_t sample_rate,
    LockFreeRingBuffer* capture_ring,
    LockFreeRingBuffer* render_ring,
    std::atomic<uint64_t>* overrun_counter,
    std::atomic<uint64_t>* underrun_counter,
    std::string& out_error) {
    Stop();
    if (capture_ring == nullptr || render_ring == nullptr) {
        out_error = "Null ring buffer passed to AudioBridge::Start";
        return false;
    }

    impl_->running.store(true, std::memory_order_release);

    std::promise<std::string> cap_ready;
    std::promise<std::string> ren_ready;
    auto cap_future = cap_ready.get_future();
    auto ren_future = ren_ready.get_future();

    const DWORD stream_flags =
        AUDCLNT_STREAMFLAGS_EVENTCALLBACK |
        AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM |
        AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY;

    impl_->capture_thread = std::thread([=, this, ready = std::move(cap_ready)]() mutable {
        ScopedComInit com;
        ScopedMmcss mmcss(L"Pro Audio");

        ComPtr<IMMDeviceEnumerator> enumerator;
        HRESULT hr = CoCreateInstance(
            __uuidof(MMDeviceEnumerator), nullptr, CLSCTX_ALL, IID_PPV_ARGS(&enumerator));
        if (FAILED(hr)) {
            ready.set_value(FormatHr("Capture CoCreateInstance(MMDeviceEnumerator) failed", hr));
            return;
        }
        ComPtr<IMMDevice> dev;
        std::string err;
        if (!FindDeviceBySubstring(enumerator.Get(), eCapture, routing.input_device_match, dev, err)) {
            ready.set_value(err);
            return;
        }
        ComPtr<IAudioClient> client;
        hr = dev->Activate(__uuidof(IAudioClient), CLSCTX_ALL, nullptr,
                           reinterpret_cast<void**>(client.GetAddressOf()));
        if (FAILED(hr)) {
            ready.set_value(FormatHr("Capture device Activate failed", hr));
            return;
        }

        // Request 48 kHz Mono Float32 with Windows AUTOCONVERTPCM so 44.1 kHz / stereo mics work out-of-the-box.
        WAVEFORMATEX fmt = MakeMonoFloatFormat(sample_rate);
        ScopedHandle evt{CreateEventW(nullptr, FALSE, FALSE, nullptr)};
        if (!evt.h) {
            ready.set_value("Capture CreateEventW failed");
            return;
        }
        const REFERENCE_TIME buffer_duration = 200000; // 20 ms
        hr = client->Initialize(AUDCLNT_SHAREMODE_SHARED, stream_flags, buffer_duration, 0, &fmt, nullptr);
        if (FAILED(hr)) {
            ready.set_value(FormatHr("Capture IAudioClient::Initialize failed", hr));
            return;
        }
        hr = client->SetEventHandle(evt.h);
        if (FAILED(hr)) {
            ready.set_value(FormatHr("Capture SetEventHandle failed", hr));
            return;
        }
        ComPtr<IAudioCaptureClient> capture;
        hr = client->GetService(IID_PPV_ARGS(&capture));
        if (FAILED(hr)) {
            ready.set_value(FormatHr("Capture GetService(IAudioCaptureClient) failed", hr));
            return;
        }
        hr = client->Start();
        if (FAILED(hr)) {
            ready.set_value(FormatHr("Capture IAudioClient::Start failed", hr));
            return;
        }

        ready.set_value(""); // Success handshake
        std::vector<float> mono_scratch(4096, 0.0f);

        while (impl_->running.load(std::memory_order_acquire)) {
            if (WaitForSingleObject(evt.h, 50) != WAIT_OBJECT_0) {
                continue;
            }
            UINT32 packet_frames = 0;
            while (SUCCEEDED(capture->GetNextPacketSize(&packet_frames)) && packet_frames > 0) {
                BYTE* data = nullptr;
                UINT32 frames = 0;
                DWORD flags = 0;
                if (FAILED(capture->GetBuffer(&data, &frames, &flags, nullptr, nullptr))) {
                    break;
                }
                const UINT32 copy_frames = std::min<UINT32>(frames, static_cast<UINT32>(mono_scratch.size()));
                if ((flags & AUDCLNT_BUFFERFLAGS_SILENT) != 0 || data == nullptr) {
                    std::fill(mono_scratch.begin(), mono_scratch.begin() + copy_frames, 0.0f);
                } else {
                    std::memcpy(mono_scratch.data(), data, copy_frames * sizeof(float));
                }
                const size_t written = capture_ring->Push(mono_scratch.data(), copy_frames);
                if (written < copy_frames && overrun_counter != nullptr) {
                    overrun_counter->fetch_add(1, std::memory_order_relaxed);
                }
                capture->ReleaseBuffer(frames);
            }
        }
        client->Stop();
    });

    impl_->render_thread = std::thread([=, this, ready = std::move(ren_ready)]() mutable {
        ScopedComInit com;
        ScopedMmcss mmcss(L"Pro Audio");

        ComPtr<IMMDeviceEnumerator> enumerator;
        HRESULT hr = CoCreateInstance(
            __uuidof(MMDeviceEnumerator), nullptr, CLSCTX_ALL, IID_PPV_ARGS(&enumerator));
        if (FAILED(hr)) {
            ready.set_value(FormatHr("Render CoCreateInstance(MMDeviceEnumerator) failed", hr));
            return;
        }
        ComPtr<IMMDevice> dev;
        std::string err;
        if (!FindDeviceBySubstring(enumerator.Get(), eRender, routing.output_device_match, dev, err)) {
            ready.set_value(err);
            return;
        }
        ComPtr<IAudioClient> client;
        hr = dev->Activate(__uuidof(IAudioClient), CLSCTX_ALL, nullptr,
                           reinterpret_cast<void**>(client.GetAddressOf()));
        if (FAILED(hr)) {
            ready.set_value(FormatHr("Render device Activate failed", hr));
            return;
        }

        WAVEFORMATEX fmt = MakeMonoFloatFormat(sample_rate);
        ScopedHandle evt{CreateEventW(nullptr, FALSE, FALSE, nullptr)};
        if (!evt.h) {
            ready.set_value("Render CreateEventW failed");
            return;
        }
        const REFERENCE_TIME buffer_duration = 200000; // 20 ms
        hr = client->Initialize(AUDCLNT_SHAREMODE_SHARED, stream_flags, buffer_duration, 0, &fmt, nullptr);
        if (FAILED(hr)) {
            ready.set_value(FormatHr("Render IAudioClient::Initialize failed", hr));
            return;
        }
        hr = client->SetEventHandle(evt.h);
        if (FAILED(hr)) {
            ready.set_value(FormatHr("Render SetEventHandle failed", hr));
            return;
        }
        UINT32 buffer_frames = 0;
        client->GetBufferSize(&buffer_frames);

        ComPtr<IAudioRenderClient> render;
        hr = client->GetService(IID_PPV_ARGS(&render));
        if (FAILED(hr)) {
            ready.set_value(FormatHr("Render GetService(IAudioRenderClient) failed", hr));
            return;
        }
        hr = client->Start();
        if (FAILED(hr)) {
            ready.set_value(FormatHr("Render IAudioClient::Start failed", hr));
            return;
        }

        ready.set_value(""); // Success handshake
        std::vector<float> mono_scratch(std::max<UINT32>(buffer_frames, 4096), 0.0f);

        while (impl_->running.load(std::memory_order_acquire)) {
            if (WaitForSingleObject(evt.h, 50) != WAIT_OBJECT_0) {
                continue;
            }
            UINT32 padding = 0;
            if (FAILED(client->GetCurrentPadding(&padding)) || padding >= buffer_frames) {
                continue;
            }
            const UINT32 to_write = buffer_frames - padding;
            BYTE* out_bytes = nullptr;
            if (FAILED(render->GetBuffer(to_write, &out_bytes)) || out_bytes == nullptr) {
                continue;
            }
            auto* out_f = reinterpret_cast<float*>(out_bytes);
            if (render_ring->PopExact(mono_scratch.data(), to_write)) {
                std::memcpy(out_f, mono_scratch.data(), static_cast<size_t>(to_write) * sizeof(float));
            } else {
                std::memset(out_f, 0, static_cast<size_t>(to_write) * sizeof(float));
                if (underrun_counter != nullptr) {
                    underrun_counter->fetch_add(1, std::memory_order_relaxed);
                }
            }
            render->ReleaseBuffer(to_write, 0);
        }
        client->Stop();
    });

    // Synchronous publish barrier: only report success if BOTH endpoints started cleanly.
    const std::string cap_err = cap_future.get();
    const std::string ren_err = ren_future.get();
    if (!cap_err.empty() || !ren_err.empty()) {
        out_error = !cap_err.empty() ? cap_err : ren_err;
        Stop();
        return false;
    }
    return true;
}

void AudioBridge::Stop() noexcept {
    impl_->running.store(false, std::memory_order_release);
    if (impl_->capture_thread.joinable()) {
        impl_->capture_thread.join();
    }
    if (impl_->render_thread.joinable()) {
        impl_->render_thread.join();
    }
}

bool AudioBridge::IsRunning() const noexcept {
    return impl_->running.load(std::memory_order_acquire);
}

} // namespace avb

#elif !defined(__APPLE__) && !defined(__linux__)

namespace avb {

struct AudioBridge::Impl {};

AudioBridge::AudioBridge() : impl_(std::make_unique<Impl>()) {}
AudioBridge::~AudioBridge() = default;

std::string AudioBridge::PlatformBackendName() { return "UnsupportedPlatform"; }

std::vector<AudioDeviceInfo> AudioBridge::ListDevices(std::string& out_error) {
    out_error = "Real-time audio bridge is supported on Windows (WASAPI) and macOS (CoreAudio).";
    return {};
}

bool AudioBridge::Start(
    const AudioRoutingConfig&,
    uint32_t,
    LockFreeRingBuffer*,
    LockFreeRingBuffer*,
    std::atomic<uint64_t>*,
    std::atomic<uint64_t>*,
    std::string& out_error) {
    out_error = "Real-time audio bridge is supported on Windows (WASAPI) and macOS (CoreAudio).";
    return false;
}

void AudioBridge::Stop() noexcept {}
bool AudioBridge::IsRunning() const noexcept { return false; }

} // namespace avb

#endif
