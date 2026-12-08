# SPDX-License-Identifier: Apache-2.0
add_library(din_tts_qwen3 STATIC qwen3_tts.cpp)
target_include_directories(din_tts_qwen3 PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(din_tts_qwen3 PUBLIC din_common_ort din_common_io nlohmann_json::nlohmann_json)
set_target_properties(din_tts_qwen3 PROPERTIES POSITION_INDEPENDENT_CODE ON)

find_package(CUDAToolkit QUIET)
if(CUDAToolkit_FOUND)
    target_link_libraries(din_tts_qwen3 PRIVATE CUDA::cudart)
    target_compile_definitions(din_tts_qwen3 PRIVATE DIN_QWEN3_TTS_CUDA=1)
endif()

add_din_executable(din_tts_qwen3_cli main.cpp)
target_link_libraries(din_tts_qwen3_cli PRIVATE din_tts_qwen3 argparse)

if(DIN_BUILD_TESTING AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/CMakeLists.txt")
    add_subdirectory(tests)
endif()
