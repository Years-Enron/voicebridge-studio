#include "avb/audio_bridge.hpp"

#if defined(__APPLE__)

#include <AudioToolbox/AudioToolbox.h>
#include <CoreAudio/CoreAudio.h>
#include <CoreFoundation/CoreFoundation.h>

#include <algorithm>
#include <cstring>
#include <vector>

namespace avb {

namespace {

std::string CfStringToUtf8(CFStringRef cf_str) {
    if (cf_str == nullptr) {
        return {};
    }
    const CFIndex len = CFStringGetLength(cf_str);
    const CFIndex max_size = CFStringGetMaximumSizeForEncoding(len, kCFStringEncodingUTF8) + 1;
    std::string out(static_cast<size_t>(max_size), '\0');
    if (CFStringGetCString(cf_str, out.data(), max_size, kCFStringEncodingUTF8)) {
        out.resize(std::strlen(out.c_str()));
        return out;
    }
    return {};
}

uint32_t QueryChannelCount(AudioDeviceID dev_id, AudioObjectPropertyScope scope) {
    AudioObjectPropertyAddress addr{
        kAudioDevicePropertyStreamConfiguration,
        scope,
        kAudioObjectPropertyElementMain};
    UInt32 data_size = 0;
    if (AudioObjectGetPropertyDataSize(dev_id, &addr, 0, nullptr, &data_size) != noErr || data_size == 0) {
        return 0;
    }
    std::vector<uint8_t> raw(data_size);
    auto* list = reinterpret_cast<AudioBufferList*>(raw.data());
    if (AudioObjectGetPropertyData(dev_id, &addr, 0, nullptr, &data_size, list) != noErr) {
        return 0;
    }
    uint32_t total = 0;
    for (UInt32 i = 0; i < list->mNumberBuffers; ++i) {
        total += list->mBuffers[i].mNumberChannels;
    }
    return total;
}

uint32_t QueryNominalSampleRate(AudioDeviceID dev_id) {
    AudioObjectPropertyAddress addr{
        kAudioDevicePropertyNominalSampleRate,
        kAudioObjectPropertyScopeGlobal,
        kAudioObjectPropertyElementMain};
    Float64 rate = 0.0;
    UInt32 sz = sizeof(rate);
    if (AudioObjectGetPropertyData(dev_id, &addr, 0, nullptr, &sz, &rate) == noErr && rate > 0.0) {
        return static_cast<uint32_t>(rate + 0.5);
    }
    return 0;
}

void TrySetLowLatencyBufferFrames(AudioDeviceID dev_id, UInt32 desired_frames) {
    AudioObjectPropertyAddress addr{
        kAudioDevicePropertyBufferFrameSize,
        kAudioObjectPropertyScopeGlobal,
        kAudioObjectPropertyElementMain};
    UInt32 frames = desired_frames;
    AudioObjectSetPropertyData(dev_id, &addr, 0, nullptr, sizeof(frames), &frames);
}

std::string QueryDeviceName(AudioDeviceID dev_id) {
    AudioObjectPropertyAddress addr{
        kAudioObjectPropertyName,
        kAudioObjectPropertyScopeGlobal,
        kAudioObjectPropertyElementMain};
    CFStringRef name_ref = nullptr;
    UInt32 sz = sizeof(name_ref);
    if (AudioObjectGetPropertyData(dev_id, &addr, 0, nullptr, &sz, &name_ref) != noErr || name_ref == nullptr) {
        return {};
    }
    std::string result = CfStringToUtf8(name_ref);
    CFRelease(name_ref);
    return result;
}

bool FindDeviceId(
    const std::string& match_sub,
    bool is_capture,
    AudioDeviceID& out_dev_id,
    std::string& out_error) {
    AudioObjectPropertyAddress addr{
        kAudioHardwarePropertyDevices,
        kAudioObjectPropertyScopeGlobal,
        kAudioObjectPropertyElementMain};
    UInt32 data_size = 0;
    if (AudioObjectGetPropertyDataSize(kAudioObjectSystemObject, &addr, 0, nullptr, &data_size) != noErr ||
        data_size == 0) {
        out_error = "CoreAudio returned no audio devices";
        return false;
    }
    const size_t count = data_size / sizeof(AudioDeviceID);
    std::vector<AudioDeviceID> ids(count);
    if (AudioObjectGetPropertyData(kAudioObjectSystemObject, &addr, 0, nullptr, &data_size, ids.data()) != noErr) {
        out_error = "Failed to enumerate CoreAudio devices";
        return false;
    }

    const AudioObjectPropertyScope scope =
        is_capture ? kAudioDevicePropertyScopeInput : kAudioDevicePropertyScopeOutput;

    if (match_sub == "default" || match_sub.empty()) {
        AudioObjectPropertyAddress def_addr{
            is_capture ? kAudioHardwarePropertyDefaultInputDevice : kAudioHardwarePropertyDefaultOutputDevice,
            kAudioObjectPropertyScopeGlobal,
            kAudioObjectPropertyElementMain};
        UInt32 sz = sizeof(AudioDeviceID);
        if (AudioObjectGetPropertyData(kAudioObjectSystemObject, &def_addr, 0, nullptr, &sz, &out_dev_id) == noErr &&
            out_dev_id != kAudioObjectUnknown) {
            return true;
        }
    }

    for (AudioDeviceID id : ids) {
        if (QueryChannelCount(id, scope) == 0) {
            continue;
        }
        const std::string name = QueryDeviceName(id);
        if (name.find(match_sub) != std::string::npos) {
            out_dev_id = id;
            return true;
        }
    }
    out_error = std::string("No active CoreAudio ") + (is_capture ? "input" : "output") +
                " device matching '" + match_sub + "'";
    return false;
}

AudioStreamBasicDescription MakeInterleavedFloatAsbd(uint32_t sample_rate, uint32_t channels) {
    AudioStreamBasicDescription fmt{};
    fmt.mSampleRate = static_cast<Float64>(sample_rate);
    fmt.mFormatID = kAudioFormatLinearPCM;
    fmt.mFormatFlags = kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked;
    fmt.mChannelsPerFrame = channels;
    fmt.mBitsPerChannel = 32;
    fmt.mFramesPerPacket = 1;
    fmt.mBytesPerFrame = sizeof(float) * channels;
    fmt.mBytesPerPacket = fmt.mBytesPerFrame;
    return fmt;
}

} // namespace

struct AudioBridge::Impl {
    AudioUnit input_unit = nullptr;
    AudioUnit output_unit = nullptr;
    uint32_t input_channels = 1;
    uint32_t output_channels = 2;
    LockFreeRingBuffer* capture_ring = nullptr;
    LockFreeRingBuffer* render_ring = nullptr;
    std::atomic<uint64_t>* overrun_counter = nullptr;
    std::atomic<uint64_t>* underrun_counter = nullptr;
    std::atomic<bool> running{false};
    std::vector<float> capture_interleaved_scratch;
    std::vector<float> capture_mono_scratch;
    std::vector<float> render_mono_scratch;

    static OSStatus OnInputCallback(
        void* ref_con,
        AudioUnitRenderActionFlags* flags,
        const AudioTimeStamp* timestamp,
        UInt32 bus_number,
        UInt32 num_frames,
        AudioBufferList* /*io_data*/) {
        auto* self = static_cast<Impl*>(ref_con);
        if (!self->running.load(std::memory_order_acquire) || self->capture_ring == nullptr) {
            return noErr;
        }
        const size_t needed = static_cast<size_t>(num_frames) * self->input_channels;
        if (num_frames > self->capture_mono_scratch.size() ||
            needed > self->capture_interleaved_scratch.size()) {
            return noErr;
        }

        AudioBufferList abl{};
        abl.mNumberBuffers = 1;
        abl.mBuffers[0].mNumberChannels = self->input_channels;
        abl.mBuffers[0].mDataByteSize = static_cast<UInt32>(needed * sizeof(float));
        abl.mBuffers[0].mData = self->capture_interleaved_scratch.data();

        const OSStatus st = AudioUnitRender(
            self->input_unit, flags, timestamp, bus_number, num_frames, &abl);
        if (st != noErr) {
            return st;
        }

        const float* src = self->capture_interleaved_scratch.data();
        if (self->input_channels == 1) {
            const size_t pushed = self->capture_ring->Push(src, num_frames);
            if (pushed < num_frames && self->overrun_counter != nullptr) {
                self->overrun_counter->fetch_add(1, std::memory_order_relaxed);
            }
        } else {
            const float inv = 1.0f / static_cast<float>(self->input_channels);
            for (UInt32 i = 0; i < num_frames; ++i) {
                float acc = 0.0f;
                for (uint32_t c = 0; c < self->input_channels; ++c) {
                    acc += src[i * self->input_channels + c];
                }
                self->capture_mono_scratch[i] = acc * inv;
            }
            const size_t pushed = self->capture_ring->Push(self->capture_mono_scratch.data(), num_frames);
            if (pushed < num_frames && self->overrun_counter != nullptr) {
                self->overrun_counter->fetch_add(1, std::memory_order_relaxed);
            }
        }
        return noErr;
    }

    static OSStatus OnOutputCallback(
        void* ref_con,
        AudioUnitRenderActionFlags* /*flags*/,
        const AudioTimeStamp* /*timestamp*/,
        UInt32 /*bus_number*/,
        UInt32 num_frames,
        AudioBufferList* io_data) {
        auto* self = static_cast<Impl*>(ref_con);
        if (io_data == nullptr || io_data->mNumberBuffers == 0) {
            return noErr;
        }

        const bool active = self->running.load(std::memory_order_acquire) &&
                            self->render_ring != nullptr &&
                            num_frames <= self->render_mono_scratch.size();
        bool have_audio = false;
        if (active) {
            have_audio = self->render_ring->PopExact(self->render_mono_scratch.data(), num_frames);
            if (!have_audio && self->underrun_counter != nullptr) {
                self->underrun_counter->fetch_add(1, std::memory_order_relaxed);
            }
        }

        for (UInt32 b = 0; b < io_data->mNumberBuffers; ++b) {
            auto* out_ptr = static_cast<float*>(io_data->mBuffers[b].mData);
            const UInt32 ch = std::max<UInt32>(1, io_data->mBuffers[b].mNumberChannels);
            if (!have_audio) {
                std::memset(out_ptr, 0, static_cast<size_t>(num_frames) * ch * sizeof(float));
            } else if (ch == 1) {
                std::memcpy(out_ptr, self->render_mono_scratch.data(), num_frames * sizeof(float));
            } else {
                for (UInt32 i = 0; i < num_frames; ++i) {
                    const float s = self->render_mono_scratch[i];
                    for (UInt32 c = 0; c < ch; ++c) {
                        out_ptr[i * ch + c] = s;
                    }
                }
            }
        }
        return noErr;
    }

    void CloseUnits() noexcept {
        running.store(false, std::memory_order_release);
        if (input_unit != nullptr) {
            AudioOutputUnitStop(input_unit);
            AudioUnitUninitialize(input_unit);
            AudioComponentInstanceDispose(input_unit);
            input_unit = nullptr;
        }
        if (output_unit != nullptr) {
            AudioOutputUnitStop(output_unit);
            AudioUnitUninitialize(output_unit);
            AudioComponentInstanceDispose(output_unit);
            output_unit = nullptr;
        }
    }

    ~Impl() { CloseUnits(); }
};

AudioBridge::AudioBridge() : impl_(std::make_unique<Impl>()) {}
AudioBridge::~AudioBridge() { Stop(); }

std::string AudioBridge::PlatformBackendName() { return "macOS-CoreAudio-AUHAL"; }

std::vector<AudioDeviceInfo> AudioBridge::ListDevices(std::string& out_error) {
    std::vector<AudioDeviceInfo> list;
    AudioObjectPropertyAddress addr{
        kAudioHardwarePropertyDevices,
        kAudioObjectPropertyScopeGlobal,
        kAudioObjectPropertyElementMain};
    UInt32 data_size = 0;
    if (AudioObjectGetPropertyDataSize(kAudioObjectSystemObject, &addr, 0, nullptr, &data_size) != noErr ||
        data_size == 0) {
        out_error = "CoreAudio failed to query device list size";
        return list;
    }
    const size_t count = data_size / sizeof(AudioDeviceID);
    std::vector<AudioDeviceID> ids(count);
    if (AudioObjectGetPropertyData(kAudioObjectSystemObject, &addr, 0, nullptr, &data_size, ids.data()) != noErr) {
        out_error = "CoreAudio failed to read device list";
        return list;
    }

    for (AudioDeviceID id : ids) {
        const std::string name = QueryDeviceName(id);
        const uint32_t rate = QueryNominalSampleRate(id);
        const uint32_t in_ch = QueryChannelCount(id, kAudioDevicePropertyScopeInput);
        const uint32_t out_ch = QueryChannelCount(id, kAudioDevicePropertyScopeOutput);
        if (in_ch > 0) {
            list.push_back({std::to_string(id), name, true, rate, in_ch});
        }
        if (out_ch > 0) {
            list.push_back({std::to_string(id), name, false, rate, out_ch});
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
        out_error = "Null ring buffer passed to CoreAudio AudioBridge::Start";
        return false;
    }

    AudioDeviceID in_dev = kAudioObjectUnknown;
    AudioDeviceID out_dev = kAudioObjectUnknown;
    if (!FindDeviceId(routing.input_device_match, true, in_dev, out_error) ||
        !FindDeviceId(routing.output_device_match, false, out_dev, out_error)) {
        return false;
    }

    // Request low-latency hardware buffer cadence (256 frames ~= 5.3 ms @ 48 kHz)
    TrySetLowLatencyBufferFrames(in_dev, 256);
    TrySetLowLatencyBufferFrames(out_dev, 256);

    const uint32_t in_hw_ch = std::clamp<uint32_t>(QueryChannelCount(in_dev, kAudioDevicePropertyScopeInput), 1, 2);
    const uint32_t out_hw_ch = std::clamp<uint32_t>(QueryChannelCount(out_dev, kAudioDevicePropertyScopeOutput), 1, 2);

    AudioComponentDescription desc{};
    desc.componentType = kAudioUnitType_Output;
    desc.componentSubType = kAudioUnitSubType_HALOutput;
    desc.componentManufacturer = kAudioUnitManufacturer_Apple;
    AudioComponent comp = AudioComponentFindNext(nullptr, &desc);
    if (comp == nullptr) {
        out_error = "Failed to locate Apple HALOutput AudioComponent";
        return false;
    }

    impl_->input_channels = in_hw_ch;
    impl_->output_channels = out_hw_ch;
    impl_->capture_ring = capture_ring;
    impl_->render_ring = render_ring;
    impl_->overrun_counter = overrun_counter;
    impl_->underrun_counter = underrun_counter;
    impl_->capture_interleaved_scratch.assign(4096 * in_hw_ch, 0.0f);
    impl_->capture_mono_scratch.assign(4096, 0.0f);
    impl_->render_mono_scratch.assign(4096, 0.0f);

    const AudioStreamBasicDescription in_fmt = MakeInterleavedFloatAsbd(sample_rate, in_hw_ch);
    const AudioStreamBasicDescription out_fmt = MakeInterleavedFloatAsbd(sample_rate, out_hw_ch);
    const UInt32 enable_io = 1;
    const UInt32 disable_io = 0;
    const UInt32 max_frames = 4096;

    // --- Input AUHAL ---
    if (AudioComponentInstanceNew(comp, &impl_->input_unit) != noErr) {
        out_error = "Failed to instantiate input AUHAL";
        impl_->CloseUnits();
        return false;
    }
    if (AudioUnitSetProperty(impl_->input_unit, kAudioOutputUnitProperty_EnableIO,
                             kAudioUnitScope_Input, 1, &enable_io, sizeof(enable_io)) != noErr ||
        AudioUnitSetProperty(impl_->input_unit, kAudioOutputUnitProperty_EnableIO,
                             kAudioUnitScope_Output, 0, &disable_io, sizeof(disable_io)) != noErr ||
        AudioUnitSetProperty(impl_->input_unit, kAudioOutputUnitProperty_CurrentDevice,
                             kAudioUnitScope_Global, 0, &in_dev, sizeof(in_dev)) != noErr ||
        AudioUnitSetProperty(impl_->input_unit, kAudioUnitProperty_MaximumFramesPerSlice,
                             kAudioUnitScope_Global, 0, &max_frames, sizeof(max_frames)) != noErr ||
        AudioUnitSetProperty(impl_->input_unit, kAudioUnitProperty_StreamFormat,
                             kAudioUnitScope_Output, 1, &in_fmt, sizeof(in_fmt)) != noErr) {
        out_error = "Failed to configure CoreAudio input AUHAL (check Audio MIDI Setup: 48000 Hz)";
        impl_->CloseUnits();
        return false;
    }
    AURenderCallbackStruct in_cb{};
    in_cb.inputProc = &Impl::OnInputCallback;
    in_cb.inputProcRefCon = impl_.get();
    if (AudioUnitSetProperty(impl_->input_unit, kAudioOutputUnitProperty_SetInputCallback,
                             kAudioUnitScope_Global, 0, &in_cb, sizeof(in_cb)) != noErr ||
        AudioUnitInitialize(impl_->input_unit) != noErr) {
        out_error = "Failed to initialize CoreAudio input AUHAL (grant Microphone permission in System Settings)";
        impl_->CloseUnits();
        return false;
    }

    // --- Output AUHAL ---
    if (AudioComponentInstanceNew(comp, &impl_->output_unit) != noErr) {
        out_error = "Failed to instantiate output AUHAL";
        impl_->CloseUnits();
        return false;
    }
    if (AudioUnitSetProperty(impl_->output_unit, kAudioOutputUnitProperty_EnableIO,
                             kAudioUnitScope_Output, 0, &enable_io, sizeof(enable_io)) != noErr ||
        AudioUnitSetProperty(impl_->output_unit, kAudioOutputUnitProperty_EnableIO,
                             kAudioUnitScope_Input, 1, &disable_io, sizeof(disable_io)) != noErr ||
        AudioUnitSetProperty(impl_->output_unit, kAudioOutputUnitProperty_CurrentDevice,
                             kAudioUnitScope_Global, 0, &out_dev, sizeof(out_dev)) != noErr ||
        AudioUnitSetProperty(impl_->output_unit, kAudioUnitProperty_MaximumFramesPerSlice,
                             kAudioUnitScope_Global, 0, &max_frames, sizeof(max_frames)) != noErr ||
        AudioUnitSetProperty(impl_->output_unit, kAudioUnitProperty_StreamFormat,
                             kAudioUnitScope_Input, 0, &out_fmt, sizeof(out_fmt)) != noErr) {
        out_error = "Failed to configure CoreAudio output AUHAL (check Audio MIDI Setup: 48000 Hz)";
        impl_->CloseUnits();
        return false;
    }
    AURenderCallbackStruct out_cb{};
    out_cb.inputProc = &Impl::OnOutputCallback;
    out_cb.inputProcRefCon = impl_.get();
    if (AudioUnitSetProperty(impl_->output_unit, kAudioUnitProperty_SetRenderCallback,
                             kAudioUnitScope_Input, 0, &out_cb, sizeof(out_cb)) != noErr ||
        AudioUnitInitialize(impl_->output_unit) != noErr) {
        out_error = "Failed to initialize CoreAudio output AUHAL";
        impl_->CloseUnits();
        return false;
    }

    impl_->running.store(true, std::memory_order_release);
    if (AudioOutputUnitStart(impl_->input_unit) != noErr ||
        AudioOutputUnitStart(impl_->output_unit) != noErr) {
        out_error = "Failed to start CoreAudio input/output AUHAL streams";
        impl_->CloseUnits();
        return false;
    }
    return true;
}

void AudioBridge::Stop() noexcept {
    impl_->CloseUnits();
}

bool AudioBridge::IsRunning() const noexcept {
    return impl_->running.load(std::memory_order_acquire);
}

} // namespace avb

#endif
