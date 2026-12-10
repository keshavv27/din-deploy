// SPDX-License-Identifier: Apache-2.0
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>

#include "qwen3_tts.h"
#include <argparse/argparse.hpp>
#include <nlohmann/json.hpp>

int main(int argc, char** argv)
{
    using namespace din::tts::qwen3;
    try
    {
        Qwen3TtsConfig config;
        SynthesisRequest req;
        argparse::ArgumentParser parser("din_tts_qwen3_cli");
        parser.add_description("Qwen3-TTS (12Hz CustomVoice) text-to-speech CLI.");
        parser.add_argument("--text").default_value(std::string{}).help("Text to synthesize");
        parser.add_argument("--text-file").default_value(std::string{}).help("UTF-8 text file to synthesize");
        parser.add_argument("--instruct")
            .default_value(std::string{})
            .help("Optional natural-language style/emotion instruction (1.7B CustomVoice)");
        parser.add_argument("--speaker").default_value(req.speaker).help("Preset CustomVoice speaker name");
        parser.add_argument("--lang-id")
            .default_value(req.language)
            .help("Language name (e.g. english, chinese, japanese) or auto");
        parser.add_argument("--provider").default_value(config.provider).choices("cpu", "trt-rtx");
        parser.add_argument("--model-dir").default_value(config.model_dir.string());
        parser.add_argument("--ep-cache").default_value(config.ep_cache_dir.string());
        parser.add_argument("--ep-context-dir").default_value(config.ep_context_dir.string());
        parser.add_argument("--output", "-o").default_value(std::string{"output.wav"}).help("Output 24 kHz WAV path");
        parser.add_argument("--max-new-tokens").default_value(req.max_new_tokens).scan<'i', int>();
        parser.add_argument("--seed").default_value(req.sampling.seed).scan<'u', uint64_t>();
        parser.add_argument("--temperature").default_value(req.sampling.temperature).scan<'g', float>();
        parser.add_argument("--top-k").default_value(req.sampling.top_k).scan<'i', int>();
        parser.add_argument("--top-p").default_value(req.sampling.top_p).scan<'g', float>();
        parser.add_argument("--repetition-penalty").default_value(req.sampling.repetition_penalty).scan<'g', float>();
        parser.add_argument("--cp-temperature").default_value(req.sampling.cp_temperature).scan<'g', float>();
        parser.add_argument("--cp-top-k").default_value(req.sampling.cp_top_k).scan<'i', int>();
        parser.add_argument("--cp-top-p").default_value(req.sampling.cp_top_p).scan<'g', float>();
        parser.add_argument("--greedy").flag().help("Use greedy decoding for Talker and Code Predictor");
        parser.add_argument("--cp-greedy").flag().help("Use greedy decoding for Code Predictor only");
        parser.add_argument("--streaming-prompt")
            .flag()
            .help("Use dual-track streaming prompt layout (default: non-streaming, matching upstream generate_custom_voice)");
        parser.add_argument("--non-streaming")
            .flag()
            .help("Use non-streaming prompt layout (default; kept for compatibility)");
        parser.add_argument("--vocoder-chunk-frames").default_value(config.vocoder_chunk_frames).scan<'i', int>();
        parser.add_argument("--vocoder-left-context").default_value(config.vocoder_left_context).scan<'i', int>();
        parser.add_argument("--no-cuda-graph").flag().help("Disable CUDA graph capture on TRT-RTX");
        parser.add_argument("--repeat").default_value(1).scan<'i', int>().help("Run N times to measure steady-state");
        parser.parse_args(argc, argv);

        req.text = parser.get<std::string>("--text");
        const auto text_file = parser.get<std::string>("--text-file");
        if (!text_file.empty())
        {
            if (!req.text.empty())
                throw std::invalid_argument("Specify either --text or --text-file, not both");
            std::ifstream file(text_file, std::ios::binary);
            if (!file)
                throw std::runtime_error("Cannot read text file: " + text_file);
            req.text.assign(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
            if (req.text.starts_with("\xef\xbb\xbf"))
                req.text.erase(0, 3);
        }
        if (req.text.empty())
            throw std::invalid_argument("Provide --text or --text-file");

        config.provider = parser.get<std::string>("--provider");
        config.model_dir = parser.get<std::string>("--model-dir");
        config.ep_cache_dir = parser.get<std::string>("--ep-cache");
        config.ep_context_dir = parser.get<std::string>("--ep-context-dir");
        config.vocoder_chunk_frames = parser.get<int>("--vocoder-chunk-frames");
        config.vocoder_left_context = parser.get<int>("--vocoder-left-context");
        config.enable_cuda_graph = !parser.get<bool>("--no-cuda-graph");

        req.instruct = parser.get<std::string>("--instruct");
        req.speaker = parser.get<std::string>("--speaker");
        req.language = parser.get<std::string>("--lang-id");
        req.max_new_tokens = parser.get<int>("--max-new-tokens");
        if (parser.get<bool>("--streaming-prompt") && parser.get<bool>("--non-streaming"))
            throw std::invalid_argument("Specify at most one of --streaming-prompt or --non-streaming");
        req.non_streaming_mode = !parser.get<bool>("--streaming-prompt");
        req.sampling.seed = parser.get<uint64_t>("--seed");
        req.sampling.temperature = parser.get<float>("--temperature");
        req.sampling.top_k = parser.get<int>("--top-k");
        req.sampling.top_p = parser.get<float>("--top-p");
        req.sampling.repetition_penalty = parser.get<float>("--repetition-penalty");
        req.sampling.cp_temperature = parser.get<float>("--cp-temperature");
        req.sampling.cp_top_k = parser.get<int>("--cp-top-k");
        req.sampling.cp_top_p = parser.get<float>("--cp-top-p");
        req.sampling.greedy = parser.get<bool>("--greedy");
        req.sampling.cp_greedy = parser.get<bool>("--cp-greedy");

        const auto output_path = parser.get<std::string>("--output");
        const int repeat = parser.get<int>("--repeat");
        if (repeat < 1)
            throw std::invalid_argument("--repeat must be positive");

        Qwen3TtsPipeline pipeline(std::move(config));
        SynthesisResult result;
        for (int i = 0; i < repeat; ++i)
        {
            result = (i + 1 == repeat) ? pipeline.SynthesizeToFile(req, output_path) : pipeline.Synthesize(req);
            if (repeat > 1)
            {
                std::cerr << "Run " << (i + 1) << ": " << result.total_seconds << " s ("
                          << (result.frames_generated > 0 ? result.total_seconds * 1000.0f / result.frames_generated
                                                          : 0.0f)
                          << " ms/frame, RTF " << (result.audio_seconds > 0 ? result.total_seconds / result.audio_seconds
                                                                            : 0.0f)
                          << ")\n";
            }
        }

        const float rtf = result.audio_seconds > 0.0f ? result.total_seconds / result.audio_seconds : 0.0f;
        const float ms_per_frame =
            result.frames_generated > 0 ? result.total_seconds * 1000.0f / static_cast<float>(result.frames_generated)
                                        : 0.0f;
        nlohmann::json output{
            {"output", output_path},
            {"model_type", pipeline.ModelType()},
            {"model_size", pipeline.ModelSize()},
            {"speaker", req.speaker},
            {"language", req.language},
            {"instruct", req.instruct},
            {"sample_rate", result.audio.sample_rate},
            {"samples", result.audio.samples.size()},
            {"prefill_tokens", result.prefill_tokens},
            {"frames_generated", result.frames_generated},
            {"reached_eos", result.reached_eos},
            {"audio_seconds", result.audio_seconds},
            {"prefill_seconds", result.prefill_seconds},
            {"talker_decode_seconds", result.talker_decode_seconds},
            {"code_predictor_seconds", result.code_predictor_seconds},
            {"vocoder_seconds", result.vocoder_seconds},
            {"total_seconds", result.total_seconds},
            {"ms_per_frame", ms_per_frame},
            {"rtf", rtf},
            {"realtime_x", rtf > 0.0f ? 1.0f / rtf : 0.0f},
        };
        std::cout << output.dump(2) << '\n';
        return result.reached_eos ? 0 : 1;
    }
    catch (const std::exception& error)
    {
        std::cerr << "Qwen3-TTS: " << error.what() << '\n';
        return 1;
    }
}
