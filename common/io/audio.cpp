// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#define MINIAUDIO_IMPLEMENTATION
#include "audio.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include <miniaudio.h>

namespace din::io
{
Audio LoadAudio(const std::filesystem::path& path, int target_rate)
{
    if (target_rate <= 0)
        throw std::invalid_argument("Audio sample rate must be positive");
    auto check = [](ma_result result)
    {
        if (result != MA_SUCCESS)
            throw std::runtime_error(std::string("Decode audio: ") + ma_result_description(result));
    };
    ma_decoder decoder;
    auto config = ma_decoder_config_init(ma_format_f32, 1, target_rate);
#ifdef _WIN32
    check(ma_decoder_init_file_w(path.c_str(), &config, &decoder));
#else
    check(ma_decoder_init_file(path.c_str(), &config, &decoder));
#endif
    struct Guard
    {
        ma_decoder* decoder;
        ~Guard()
        {
            ma_decoder_uninit(decoder);
        }
    } guard{&decoder};
    Audio audio;
    audio.sample_rate = target_rate;
    float block[16384];
    for (;;)
    {
        ma_uint64 count = 0;
        const auto status = ma_decoder_read_pcm_frames(&decoder, block, 16384, &count);
        if (status != MA_SUCCESS && status != MA_AT_END)
            check(status);
        audio.samples.insert(audio.samples.end(), block, block + count);
        if (status == MA_AT_END || count == 0)
            break;
    }
    if (audio.samples.empty())
        throw std::runtime_error("The audio file contains no samples");
    return audio;
}

void SaveAudio(const std::filesystem::path& path, const Audio& audio)
{
    if (audio.sample_rate <= 0)
        throw std::invalid_argument("Audio sample rate must be positive");
    if (audio.samples.empty())
        throw std::invalid_argument("Cannot save empty audio");
    const auto parent = path.parent_path();
    if (!parent.empty())
        std::filesystem::create_directories(parent);

    auto check = [](ma_result result)
    {
        if (result != MA_SUCCESS)
            throw std::runtime_error(std::string("Encode audio: ") + ma_result_description(result));
    };

    ma_encoder encoder;
    auto config = ma_encoder_config_init(ma_encoding_format_wav, ma_format_s16, 1,
                                         static_cast<ma_uint32>(audio.sample_rate));
#ifdef _WIN32
    check(ma_encoder_init_file_w(path.c_str(), &config, &encoder));
#else
    check(ma_encoder_init_file(path.c_str(), &config, &encoder));
#endif
    struct Guard
    {
        ma_encoder* encoder;
        ~Guard()
        {
            ma_encoder_uninit(encoder);
        }
    } guard{&encoder};

    constexpr size_t kChunk = 16384;
    std::vector<int16_t> pcm;
    pcm.reserve(std::min(kChunk, audio.samples.size()));
    for (size_t offset = 0; offset < audio.samples.size(); offset += kChunk)
    {
        const size_t count = std::min(kChunk, audio.samples.size() - offset);
        pcm.resize(count);
        for (size_t i = 0; i < count; ++i)
        {
            const float sample = audio.samples[offset + i];
            if (!std::isfinite(sample))
                throw std::invalid_argument("Audio contains non-finite samples");
            const float clamped = std::clamp(sample, -1.0f, 1.0f);
            pcm[i] = static_cast<int16_t>(std::lround(clamped * 32767.0f));
        }
        ma_uint64 written = 0;
        check(ma_encoder_write_pcm_frames(&encoder, pcm.data(), count, &written));
        if (written != count)
            throw std::runtime_error("Short write while encoding WAV audio");
    }
}
}  // namespace din::io
