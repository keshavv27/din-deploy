// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <span>
#include <stdexcept>
#include <vector>

namespace din::tts::qwen3::detail
{
// Deterministic cross-platform [0, 1) draw backed by MT19937-64 (avoids std::uniform_real_distribution
// ABI differences across standard libraries).
class SamplerRng
{
public:
    explicit SamplerRng(uint64_t seed)
        : engine_(seed)
    {
    }

    double NextUnit()
    {
        return static_cast<double>(engine_() >> 11) * (1.0 / 9007199254740992.0);
    }

private:
    std::mt19937_64 engine_;
};

inline void ApplyTalkerSuppression(std::span<float> logits, int64_t eos_id, bool suppress_eos)
{
    const size_t vocab = logits.size();
    const size_t control_start = vocab > 1024 ? vocab - 1024 : 0;
    const float neg_inf = -std::numeric_limits<float>::infinity();
    for (size_t i = control_start; i < vocab; ++i)
    {
        if (static_cast<int64_t>(i) != eos_id)
            logits[i] = neg_inf;
    }
    if (suppress_eos && eos_id >= 0 && static_cast<size_t>(eos_id) < vocab)
        logits[static_cast<size_t>(eos_id)] = neg_inf;
}

// Mirrors Hugging Face RepetitionPenaltyLogitsProcessor (deduplicated per unique token).
inline void ApplyRepetitionPenalty(std::span<float> logits, std::span<const int64_t> generated, float penalty,
                                   std::vector<uint8_t>& seen_scratch)
{
    if (penalty == 1.0f || generated.empty())
        return;
    if (penalty <= 0.0f || !std::isfinite(penalty))
        throw std::invalid_argument("repetition_penalty must be finite and positive");
    seen_scratch.assign(logits.size(), 0);
    for (int64_t token : generated)
    {
        if (token < 0 || static_cast<size_t>(token) >= logits.size())
            continue;
        const auto idx = static_cast<size_t>(token);
        if (seen_scratch[idx])
            continue;
        seen_scratch[idx] = 1;
        const float score = logits[idx];
        logits[idx] = score > 0.0f ? (score / penalty) : (score * penalty);
    }
}

struct SamplingScratch
{
    std::vector<int32_t> indices;
    std::vector<double> probs;
    std::vector<uint8_t> seen;
};

inline int64_t SampleToken(std::span<const float> logits, SamplerRng& rng, float temperature, int top_k, float top_p,
                           bool greedy, SamplingScratch& scratch)
{
    if (logits.empty())
        throw std::invalid_argument("Cannot sample from empty logits");
    const size_t vocab = logits.size();
    if (greedy || temperature <= 0.0f)
    {
        return static_cast<int64_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
    }
    if (!std::isfinite(temperature))
        throw std::invalid_argument("temperature must be finite");

    scratch.indices.resize(vocab);
    std::iota(scratch.indices.begin(), scratch.indices.end(), 0);

    size_t candidate_count = vocab;
    if (top_k > 0 && static_cast<size_t>(top_k) < vocab)
    {
        candidate_count = static_cast<size_t>(top_k);
        std::nth_element(scratch.indices.begin(), scratch.indices.begin() + static_cast<ptrdiff_t>(candidate_count),
                         scratch.indices.end(),
                         [&](int32_t a, int32_t b)
                         {
                             return logits[a] > logits[b];
                         });
    }

    const double inv_temp = 1.0 / static_cast<double>(temperature);
    double max_score = -std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < candidate_count; ++i)
    {
        const double s = static_cast<double>(logits[scratch.indices[i]]) * inv_temp;
        if (s > max_score)
            max_score = s;
    }
    if (!std::isfinite(max_score))
        throw std::runtime_error("All candidate logits are non-finite");

    scratch.probs.resize(candidate_count);
    double sum = 0.0;
    for (size_t i = 0; i < candidate_count; ++i)
    {
        const double s = static_cast<double>(logits[scratch.indices[i]]) * inv_temp;
        const double p = std::isfinite(s) ? std::exp(s - max_score) : 0.0;
        scratch.probs[i] = p;
        sum += p;
    }
    if (!(sum > 0.0) || !std::isfinite(sum))
        return static_cast<int64_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());

    for (double& p : scratch.probs)
        p /= sum;

    if (top_p > 0.0f && top_p < 1.0f)
    {
        // Sort candidate slice descending by probability, keep prefix with cum <= top_p (always keeping top-1).
        std::vector<size_t> order(candidate_count);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(),
                  [&](size_t a, size_t b)
                  {
                      return scratch.probs[a] > scratch.probs[b];
                  });
        double cum = 0.0;
        double kept_sum = 0.0;
        size_t kept = 0;
        for (size_t rank = 0; rank < candidate_count; ++rank)
        {
            const double p = scratch.probs[order[rank]];
            cum += p;
            if (rank == 0 || cum <= static_cast<double>(top_p))
            {
                kept_sum += p;
                kept = rank + 1;
            }
            else
            {
                break;
            }
        }
        const double u = rng.NextUnit() * kept_sum;
        double acc = 0.0;
        for (size_t rank = 0; rank < kept; ++rank)
        {
            acc += scratch.probs[order[rank]];
            if (u <= acc || rank + 1 == kept)
                return static_cast<int64_t>(scratch.indices[order[rank]]);
        }
    }

    const double u = rng.NextUnit();
    double acc = 0.0;
    for (size_t i = 0; i < candidate_count; ++i)
    {
        acc += scratch.probs[i];
        if (u <= acc || i + 1 == candidate_count)
            return static_cast<int64_t>(scratch.indices[i]);
    }
    return static_cast<int64_t>(scratch.indices[candidate_count - 1]);
}

}  // namespace din::tts::qwen3::detail
