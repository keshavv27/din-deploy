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

void TestTopPNucleusBoundary()
{
    using namespace din::tts::qwen3::detail;
    SamplingScratch scratch;

    // Probabilities 0.5 / 0.3 / 0.2 with top_p=0.7: HF TopPLogitsWarper keeps {0.5, 0.3}
    // because the 0.3 token is what pushes the cumulative total past 0.7.
    const std::vector<float> logits_interior{std::log(0.5f), std::log(0.3f), std::log(0.2f)};
    SamplerRng rng_interior(7);
    int counts[3] = {0, 0, 0};
    for (int i = 0; i < 500; ++i)
    {
        const auto tok = SampleToken(logits_interior, rng_interior, 1.0f, 0, 0.7f, false, scratch);
        Check(tok >= 0 && tok < 3, "Sampled token out of bounds");
        ++counts[tok];
    }
    Check(counts[0] > 0, "Top-1 token (p=0.5) must be kept at top_p=0.7");
    Check(counts[1] > 0, "Boundary-crossing token (p=0.3) must be kept at top_p=0.7");
    Check(counts[2] == 0, "Tail token (p=0.2) must be excluded at top_p=0.7");

    // Probabilities 0.7 / 0.2 / 0.1 with top_p=0.7: cumulative total already reaches 0.7
    // after token 0, so only token 0 should be kept.
    const std::vector<float> logits_exact{std::log(0.7f), std::log(0.2f), std::log(0.1f)};
    SamplerRng rng_exact(11);
    for (int i = 0; i < 100; ++i)
    {
        const auto tok = SampleToken(logits_exact, rng_exact, 1.0f, 0, 0.7f, false, scratch);
        Check(tok == 0, "Only token 0 should be kept when its probability already reaches top_p=0.7");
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
        TestTopPNucleusBoundary();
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
