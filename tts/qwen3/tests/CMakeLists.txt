# SPDX-License-Identifier: Apache-2.0
add_executable(din_tts_qwen3_unit_test qwen3_tts_unit_test.cpp)
set_target_properties(din_tts_qwen3_unit_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${DIN_RUNTIME_DIR}")
target_include_directories(din_tts_qwen3_unit_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/..")
target_link_libraries(din_tts_qwen3_unit_test PRIVATE din_common_io)

add_test(NAME din_tts_qwen3_unit_test COMMAND din_tts_qwen3_unit_test)
set_tests_properties(din_tts_qwen3_unit_test PROPERTIES LABELS "unit")
