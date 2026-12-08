// SPDX-License-Identifier: Apache-2.0
#include <cmath>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "audio.h"
#include "sampling.h"

namespace
{
void Check(bool condition, const char* msg)
{
    if (!condition)
        throw std::runtime_error(msg);
}

void TestSuppressionAndPenalty()
{
    using namespace din::tts::qwen3::detail;
    std::vector<float> logits(3072, 1.0f);
    logits[2150] = 2.0f;  // codec_eos
    logits[2500] = 5.0f;  // control token
    ApplyTalkerSuppression(logits, 2150, /*suppress_eos=*/false);
    Check(std::isinf(logits[2500]) && logits[2500] < 0.0f, "Control token should be masked");
    Check(logits[2150] == 2.0f, "EOS should remain unmasked when suppress_eos=false");
    ApplyTalkerSuppression(logits, 2150, /*suppress_eos=*/true);
    Check(std::isinf(logits[2150]) && logits[2150] < 0.0f, "EOS should be masked when suppress_eos=true");

    std::vector<float> rep_logits{4.0f, -2.0f, 3.0f};
    std::vector<int64_t> history{0, 0, 1};  // Duplicate token 0 must be penalized only once.
    std::vector<uint8_t> seen;
    ApplyRepetitionPenalty(rep_logits, history, 2.0f, seen);
    Check(std::abs(rep_logits[0] - 2.0f) < 1e-6f, "Positive logit must be divided once");
    Check(std::abs(rep_logits[1] - (-4.0f)) < 1e-6f, "Negative logit must be multiplied once");
    Check(std::abs(rep_logits[2] - 3.0f) < 1e-6f, "Unseen logit must stay unchanged");
}

void TestSamplingDeterminism()
{
    using namespace din::tts::qwen3::detail;
    std::vector<float> logits(2048, -10.0f);
    logits[100] = 3.0f;
    logits[200] = 2.5f;
    logits[300] = 2.0f;

    SamplingScratch scratch;
    SamplerRng rng_a(12345), rng_b(12345);
    Check(SampleToken(logits, rng_a, 0.9f, 50, 1.0f, true, scratch) == 100, "Greedy must pick argmax");
    for (int i = 0; i < 20; ++i)
    {
        const auto a = SampleToken(logits, rng_a, 0.9f, 3, 0.95f, false, scratch);
        const auto b = SampleToken(logits, rng_b, 0.9f, 3, 0.95f, false, scratch);
        Check(a == b, "Same seed must produce identical sampled tokens");
        Check(a == 100 || a == 200 || a == 300, "Top-k=3 must restrict draw to top 3 logits");
    }
}

void TestSaveLoadAudioRoundTrip()
{
    din::io::Audio orig;
    orig.sample_rate = 24000;
    orig.samples.resize(2400);  // 100 ms sine wave at 440 Hz.
    for (size_t i = 0; i < orig.samples.size(); ++i)
        orig.samples[i] = 0.5f * std::sin(2.0f * 3.14159265f * 440.0f * static_cast<float>(i) / 24000.0f);

    const auto wav_path = std::filesystem::temp_directory_path() / "din_qwen3_tts_roundtrip_test.wav";
    din::io::SaveAudio(wav_path, orig);
    const auto loaded = din::io::LoadAudio(wav_path, 24000);
    std::error_code ec;
    std::filesystem::remove(wav_path, ec);

    Check(loaded.sample_rate == 24000, "Loaded sample rate mismatch");
    Check(loaded.samples.size() == orig.samples.size(), "Loaded sample count mismatch");
    float max_err = 0.0f;
    for (size_t i = 0; i < orig.samples.size(); ++i)
        max_err = std::max(max_err, std::abs(loaded.samples[i] - orig.samples[i]));
    Check(max_err < 1e-4f, "PCM16 WAV round-trip error exceeded expected quantization bound");
}
}  // namespace

int main()
{
    try
    {
        TestSuppressionAndPenalty();
        TestSamplingDeterminism();
        TestSaveLoadAudioRoundTrip();
        std::cout << "Qwen3-TTS unit tests passed\n";
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << "Qwen3-TTS unit test failed: " << error.what() << '\n';
        return 1;
    }
}
