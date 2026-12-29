cmake_minimum_required(VERSION 3.22)
project(VoiceBridgeStudio LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(AVB_ENABLE_TENSORRT "Enable NVIDIA TensorRT 10.8+ & CUDA 12.8+ inference backend (Windows/Linux RTX)" OFF)
option(AVB_ENABLE_ONNXRUNTIME "Enable ONNX Runtime backend (macOS CoreML / Windows / Linux)" OFF)
option(AVB_BUILD_TESTS "Build cross-platform C++20 unit tests (CTest)" ON)
set(TENSORRT_ROOT "" CACHE PATH "Path to TensorRT SDK root containing include/ and lib/")
set(ONNXRUNTIME_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime" CACHE PATH "Path to ONNX Runtime root containing include/ and lib/")

set(AVB_CORE_SOURCES
    cpp/src/config_loader.cpp
    cpp/src/dsp_pipeline.cpp
    cpp/src/feature_index.cpp
    cpp/src/voice_engine.cpp
    cpp/src/anime_dsp_engine.cpp
    cpp/src/streaming_processor.cpp
    cpp/src/onnx_voice_engine.cpp
    cpp/src/trt_voice_engine.cpp
    cpp/src/wav_io.cpp
    cpp/src/wasapi_bridge.cpp
)

if (APPLE)
    list(APPEND AVB_CORE_SOURCES cpp/src/coreaudio_bridge.cpp)
elseif (UNIX)
    list(APPEND AVB_CORE_SOURCES cpp/src/linux_audio_bridge.cpp)
endif()

add_library(avb_core STATIC ${AVB_CORE_SOURCES})

target_include_directories(avb_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/cpp/include
)

if (MSVC)
    target_compile_options(avb_core PRIVATE /W4 /permissive- /utf-8)
else()
    target_compile_options(avb_core PRIVATE -Wall -Wextra -Wpedantic -Werror)
endif()

if (WIN32)
    target_link_libraries(avb_core PUBLIC ole32 avrt uuid dxgi)
elseif (APPLE)
    find_library(COREAUDIO_FRAMEWORK CoreAudio REQUIRED)
    find_library(AUDIOTOOLBOX_FRAMEWORK AudioToolbox REQUIRED)
    find_library(COREFOUNDATION_FRAMEWORK CoreFoundation REQUIRED)
    find_library(ACCELERATE_FRAMEWORK Accelerate REQUIRED)
    target_link_libraries(avb_core PUBLIC
        ${COREAUDIO_FRAMEWORK}
        ${AUDIOTOOLBOX_FRAMEWORK}
        ${COREFOUNDATION_FRAMEWORK}
        ${ACCELERATE_FRAMEWORK}
    )
elseif (UNIX)
    target_link_libraries(avb_core PUBLIC ${CMAKE_DL_LIBS})
endif()

set(AVB_RUNTIME_LIBS_TO_COPY "")

if (AVB_ENABLE_ONNXRUNTIME)
    find_path(ORT_INCLUDE_DIR onnxruntime_cxx_api.h
        HINTS
            "${ONNXRUNTIME_ROOT}/include"
            "/opt/homebrew/include/onnxruntime"
            "/usr/local/include/onnxruntime"
        PATH_SUFFIXES onnxruntime core/session
        REQUIRED)
    find_library(ORT_LIB NAMES onnxruntime
        HINTS
            "${ONNXRUNTIME_ROOT}/lib"
            "/opt/homebrew/lib"
            "/usr/local/lib"
        REQUIRED)
    target_compile_definitions(avb_core PUBLIC AVB_ENABLE_ONNXRUNTIME=1)
    target_include_directories(avb_core PUBLIC "${ORT_INCLUDE_DIR}")
    target_link_libraries(avb_core PUBLIC "${ORT_LIB}")

    get_filename_component(ORT_LIB_DIR "${ORT_LIB}" DIRECTORY)
    if (WIN32)
        if (EXISTS "${ORT_LIB_DIR}/onnxruntime.dll")
            list(APPEND AVB_RUNTIME_LIBS_TO_COPY "${ORT_LIB_DIR}/onnxruntime.dll")
        endif()
        if (EXISTS "${ORT_LIB_DIR}/DirectML.dll")
            list(APPEND AVB_RUNTIME_LIBS_TO_COPY "${ORT_LIB_DIR}/DirectML.dll")
        endif()
        if (EXISTS "${ORT_LIB_DIR}/onnxruntime_providers_shared.dll")
            list(APPEND AVB_RUNTIME_LIBS_TO_COPY "${ORT_LIB_DIR}/onnxruntime_providers_shared.dll")
        endif()
    endif()
endif()

if (AVB_ENABLE_TENSORRT)
    find_package(CUDAToolkit 12.0 REQUIRED)
    if (NOT TENSORRT_ROOT)
        message(FATAL_ERROR "Set -DTENSORRT_ROOT=<path-to-TensorRT-10.8+> when AVB_ENABLE_TENSORRT=ON")
    endif()
    find_library(NVINFER_LIB NAMES nvinfer_10 nvinfer HINTS "${TENSORRT_ROOT}/lib" REQUIRED)
    target_compile_definitions(avb_core PUBLIC AVB_ENABLE_TENSORRT=1)
    target_include_directories(avb_core PUBLIC "${TENSORRT_ROOT}/include")
    target_link_libraries(avb_core PUBLIC CUDA::cudart "${NVINFER_LIB}")
endif()

add_executable(avb_host cpp/src/main.cpp)
target_link_libraries(avb_host PRIVATE avb_core)

if (MSVC)
    target_compile_options(avb_host PRIVATE /W4 /permissive- /utf-8)
else()
    target_compile_options(avb_host PRIVATE -Wall -Wextra -Wpedantic -Werror)
endif()

if (APPLE AND AVB_ENABLE_ONNXRUNTIME)
    get_filename_component(ORT_LIB_DIR "${ORT_LIB}" DIRECTORY)
    # Supports: bundled Tauri .app (Contents/Frameworks), sibling layout, and local dev tree.
    set_target_properties(avb_host PROPERTIES
        BUILD_RPATH "@executable_path/../Frameworks;@executable_path;${ORT_LIB_DIR}"
        INSTALL_RPATH "@executable_path/../Frameworks;@executable_path"
    )
elseif (UNIX AND NOT APPLE AND AVB_ENABLE_ONNXRUNTIME)
    get_filename_component(ORT_LIB_DIR "${ORT_LIB}" DIRECTORY)
    set_target_properties(avb_host PROPERTIES
        BUILD_RPATH "\$ORIGIN;\$ORIGIN/../lib;${ORT_LIB_DIR}"
        INSTALL_RPATH "\$ORIGIN;\$ORIGIN/../lib"
    )
endif()

if (WIN32 AND AVB_RUNTIME_LIBS_TO_COPY)
    foreach(DLL_FILE IN LISTS AVB_RUNTIME_LIBS_TO_COPY)
        add_custom_command(TARGET avb_host POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different "${DLL_FILE}" "$<TARGET_FILE_DIR:avb_host>"
            COMMENT "Copying runtime DLL ${DLL_FILE} next to avb_host.exe"
        )
    endforeach()
endif()

if (AVB_BUILD_TESTS)
    enable_testing()
    add_executable(test_avb_core cpp/tests/test_avb_core.cpp)
    target_link_libraries(test_avb_core PRIVATE avb_core)
    target_compile_definitions(test_avb_core PRIVATE AVB_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}")
    if (MSVC)
        target_compile_options(test_avb_core PRIVATE /W4 /permissive- /utf-8)
    else()
        target_compile_options(test_avb_core PRIVATE -Wall -Wextra -Wpedantic -Werror)
    endif()
    if (APPLE AND AVB_ENABLE_ONNXRUNTIME)
        set_target_properties(test_avb_core PROPERTIES BUILD_RPATH "${ORT_LIB_DIR}")
    endif()
    if (WIN32 AND AVB_RUNTIME_LIBS_TO_COPY)
        foreach(DLL_FILE IN LISTS AVB_RUNTIME_LIBS_TO_COPY)
            add_custom_command(TARGET test_avb_core POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different "${DLL_FILE}" "$<TARGET_FILE_DIR:test_avb_core>"
            )
        endforeach()
    endif()
    add_test(NAME avb_core_unit_tests COMMAND test_avb_core)
endif()
