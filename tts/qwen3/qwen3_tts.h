// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "audio.h"

namespace din::tts::qwen3
{
struct Qwen3TtsConfig
{
    std::string provider = "trt-rtx";
    std::filesystem::path model_dir = "artifacts/qwen3_tts/0.6b-customvoice-onnx-bf16";
    std::filesystem::path ep_cache_dir = "artifacts/qwen3_tts/rt_cache";
    std::filesystem::path ep_context_dir = "artifacts/qwen3_tts/ep_context";
    int vocoder_chunk_frames = 300;  // Static TRT-RTX window (300 frames = 24 s at 12.5 Hz).
    int vocoder_left_context = 25;   // Overlap context for utterances exceeding vocoder_chunk_frames.
    bool enable_cuda_graph = true;
};

struct SamplingConfig
{
    float temperature = 0.9f;
    int top_k = 50;
    float top_p = 1.0f;
    float repetition_penalty = 1.05f;
    float cp_temperature = 0.9f;
    int cp_top_k = 50;
    float cp_top_p = 1.0f;
    bool greedy = false;
    bool cp_greedy = false;
    uint64_t seed = 42;
};

struct SynthesisRequest
{
    std::string text;
    std::string instruct;  // Optional style/emotion instruction (supported by 1.7B CustomVoice / VoiceDesign).
    std::string speaker = "ryan";
    std::string language = "english";
    int max_new_tokens = 2048;       // 12.5 Hz frames (2048 = 163.84 s), clamped by cache_capacity.
    bool non_streaming_mode = true;  // true = matches upstream generate_custom_voice() default.
    SamplingConfig sampling{};
};

struct SynthesisResult
{
    din::io::Audio audio;  // 24 kHz mono float32.
    size_t prefill_tokens = 0;
    size_t frames_generated = 0;
    bool reached_eos = false;
    float audio_seconds = 0.0f;
    float prefill_seconds = 0.0f;
    float talker_decode_seconds = 0.0f;
    float code_predictor_seconds = 0.0f;
    float vocoder_seconds = 0.0f;
    float total_seconds = 0.0f;
};

// One synchronous synthesis per instance. Reuse the instance across utterances.
class Qwen3TtsPipeline
{
public:
    explicit Qwen3TtsPipeline(Qwen3TtsConfig config);
    ~Qwen3TtsPipeline();
    Qwen3TtsPipeline(const Qwen3TtsPipeline&) = delete;
    Qwen3TtsPipeline& operator=(const Qwen3TtsPipeline&) = delete;

    SynthesisResult Synthesize(const SynthesisRequest& request);
    SynthesisResult SynthesizeToFile(const SynthesisRequest& request, const std::filesystem::path& wav_path);

    [[nodiscard]] std::string ModelType() const;
    [[nodiscard]] std::string ModelSize() const;
    [[nodiscard]] bool SupportsInstruct() const;
    [[nodiscard]] std::vector<std::string> SupportedSpeakers() const;
    [[nodiscard]] std::vector<std::string> SupportedLanguages() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace din::tts::qwen3
