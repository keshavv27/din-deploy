// SPDX-License-Identifier: Apache-2.0
#include "qwen3_tts.h"

#ifdef DIN_QWEN3_TTS_CUDA
#include <cuda_runtime_api.h>
#endif

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <variant>
#include <vector>

#include "nvtx_helper.h"
#include "ort_session.h"
#include "sampling.h"
#include "tokenizer.h"
#include <nlohmann/json.hpp>

namespace din::tts::qwen3::detail
{
using Json = nlohmann::json;
using BF16 = Ort::BFloat16_t;
using FP16 = Ort::Float16_t;
using din::common::OrtRunner;
template <class T>
using Buffer = din::common::TensorBuffer<T>;

class FloatBuffer
{
    using Storage = std::variant<Buffer<float>, Buffer<FP16>, Buffer<BF16>>;
    Storage buffer_;
    size_t count_ = 0;

    static Storage Make(OrtRunner& runner, const std::vector<int64_t>& shape, ONNXTensorElementDataType dtype)
    {
        switch (dtype)
        {
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT:
            return Storage(std::in_place_type<Buffer<float>>, runner, shape, runner.HasDeviceIo());
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16:
            return Storage(std::in_place_type<Buffer<FP16>>, runner, shape, runner.HasDeviceIo());
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16:
            return Storage(std::in_place_type<Buffer<BF16>>, runner, shape, runner.HasDeviceIo());
        default:
            throw std::runtime_error("Unsupported Qwen3-TTS tensor precision");
        }
    }

public:
    FloatBuffer(OrtRunner& runner, const std::vector<int64_t>& shape, ONNXTensorElementDataType dtype)
        : buffer_(Make(runner, shape, dtype))
    {
        count_ = 1;
        for (int64_t d : shape)
            count_ *= static_cast<size_t>(d);
    }

    [[nodiscard]] size_t Count() const { return count_; }

    void Fill(float value)
    {
        std::visit(
            [&](auto& buf)
            {
                using T = std::remove_pointer_t<decltype(buf.HostData())>;
                buf.Fill(T(value));
            },
            buffer_);
    }

    void WriteFloats(std::span<const float> src, size_t dst_offset = 0)
    {
        if (dst_offset + src.size() > count_)
            throw std::out_of_range("FloatBuffer::WriteFloats out of range");
        std::visit(
            [&](auto& buf)
            {
                using T = std::remove_pointer_t<decltype(buf.HostData())>;
                T* dst = buf.HostData() + dst_offset;
                if constexpr (std::is_same_v<T, float>)
                {
                    std::memcpy(dst, src.data(), src.size() * sizeof(float));
                }
                else
                {
                    for (size_t i = 0; i < src.size(); ++i)
                        dst[i] = T(src[i]);
                }
            },
            buffer_);
    }

    void ReadFloats(std::span<float> dst, size_t src_offset = 0) const
    {
        if (src_offset + dst.size() > count_)
            throw std::out_of_range("FloatBuffer::ReadFloats out of range");
        std::visit(
            [&](const auto& buf)
            {
                const auto* src = buf.HostData() + src_offset;
                using T = std::remove_cv_t<std::remove_pointer_t<decltype(src)>>;
                if constexpr (std::is_same_v<T, float>)
                {
                    std::memcpy(dst.data(), src, dst.size() * sizeof(float));
                }
                else
                {
                    for (size_t i = 0; i < dst.size(); ++i)
                        dst[i] = static_cast<float>(src[i]);
                }
            },
            buffer_);
    }

    template <class F>
    void WithHost(F&& fn)
    {
        std::visit(
            [&](auto& buf)
            {
                fn(buf.HostData());
            },
            buffer_);
    }

    Ort::Value& BindingValue()
    {
        return std::visit(
            [](auto& buf) -> Ort::Value&
            {
                return buf.BindingValue();
            },
            buffer_);
    }

    void CopyAsyncToDevice()
    {
        std::visit([](auto& buf) { buf.CopyAsyncToDevice(); }, buffer_);
    }

    void CopyAsyncToHost()
    {
        std::visit([](auto& buf) { buf.CopyAsyncToHost(); }, buffer_);
    }

    din::common::NotificationPtr CopyAsyncToHostWithNotification()
    {
        return std::visit([](auto& buf) { return buf.CopyAsyncToHostWithNotification(); }, buffer_);
    }
};

inline size_t ElementBytes(ONNXTensorElementDataType dtype)
{
    return dtype == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ? 4 : 2;
}

#ifdef DIN_QWEN3_TTS_CUDA
inline bool UsesCudaMemory(const OrtRunner& runner)
{
    if (!runner.HasDeviceIo())
        return false;
    const auto hardware = runner.ep_device.Device();
    return hardware.Type() == OrtHardwareDeviceType_GPU && hardware.VendorId() == 0x10DE;
}
#endif

inline void ZeroTensor(OrtRunner& runner, Ort::Value& value)
{
    const auto info = value.GetTensorTypeAndShapeInfo();
    const auto dtype = info.GetElementType();
    const auto bytes = info.GetElementCount() * ElementBytes(dtype);
    if (!runner.HasDeviceIo())
    {
        std::memset(value.GetTensorMutableRawData(), 0, bytes);
        return;
    }
#ifdef DIN_QWEN3_TTS_CUDA
    if (UsesCudaMemory(runner))
    {
        const auto status = cudaMemsetAsync(value.GetTensorMutableRawData(), 0, bytes,
                                            reinterpret_cast<cudaStream_t>(runner.compute_stream->GetHandle()));
        if (status != cudaSuccess)
            throw std::runtime_error(cudaGetErrorString(status));
        return;
    }
#endif
    std::vector<uint8_t> zeros(bytes, 0);
    const auto shape = info.GetShape();
    const auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    auto source = Ort::Value::CreateTensor(memory, zeros.data(), bytes, shape.data(), shape.size(), dtype);
    Ort::ThrowOnError(runner.env.CopyTensor(source, value, *runner.compute_stream));
    din::common::NotificationPtr done(*runner.compute_stream);
    done.Record();
    done.Sync();
}

inline Ort::Value TensorValue(OrtRunner& runner, const std::vector<int64_t>& shape, ONNXTensorElementDataType dtype)
{
    if (runner.HasDeviceIo())
        return Ort::Value::CreateTensor(runner.DeviceAllocator(), shape.data(), shape.size(), dtype);
    Ort::AllocatorWithDefaultOptions allocator;
    return Ort::Value::CreateTensor(allocator, shape.data(), shape.size(), dtype);
}

inline Json ReadJson(const std::filesystem::path& path)
{
    std::ifstream file(path);
    if (!file)
        throw std::runtime_error("Missing model asset: " + path.string() + "; export the model first");
    return Json::parse(file);
}

inline ONNXTensorElementDataType ParseDtype(const std::string& name)
{
    if (name == "bfloat16")
        return ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16;
    if (name == "float16")
        return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;
    if (name == "float32")
        return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
    throw std::runtime_error("Unsupported Qwen3-TTS export precision: " + name);
}

inline std::string LowerTrim(std::string_view text)
{
    const auto first = text.find_first_not_of(" \r\n\t");
    if (first == std::string_view::npos)
        return {};
    const auto last = text.find_last_not_of(" \r\n\t");
    std::string out(text.substr(first, last - first + 1));
    std::transform(out.begin(), out.end(), out.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return out;
}

inline std::string TalkerShape(int64_t seq, int64_t hidden, int64_t cap)
{
    const auto s = std::to_string(seq);
    return "inputs_embeds:1x" + s + "x" + std::to_string(hidden) + ",position_ids:1x" + s + ",attention_bias:1x1x" + s +
           "x" + std::to_string(cap) + ",logits_index:1";
}

inline std::string CpShape(int64_t seq, int64_t hidden, int64_t cap)
{
    return TalkerShape(seq, hidden, cap) + ",head_index:1";
}

struct StepBuffers
{
    FloatBuffer inputs_embeds;
    Buffer<int64_t> position_ids;
    FloatBuffer attention_bias;
    Buffer<int64_t> logits_index;
    std::unique_ptr<Buffer<int64_t>> head_index;
    FloatBuffer logits;
    std::unique_ptr<FloatBuffer> last_hidden;
    Ort::IoBinding binding;
    int64_t seq = 0;
    int64_t capacity = 0;

    StepBuffers(OrtRunner& runner, int64_t sequence, int64_t hidden, int64_t vocab, int64_t cap,
                ONNXTensorElementDataType dtype, bool has_head_index, bool has_last_hidden,
                std::vector<Ort::Value>& kv_cache)
        : inputs_embeds(runner, {1, sequence, hidden}, dtype)
        , position_ids(runner, {1, sequence}, runner.HasDeviceIo())
        , attention_bias(runner, {1, 1, sequence, cap}, dtype)
        , logits_index(runner, {1}, runner.HasDeviceIo())
        , head_index(has_head_index ? std::make_unique<Buffer<int64_t>>(runner, std::vector<int64_t>{1},
                                                                        runner.HasDeviceIo())
                                    : nullptr)
        , logits(runner, {1, vocab}, dtype)
        , last_hidden(has_last_hidden ? std::make_unique<FloatBuffer>(runner, std::vector<int64_t>{1, hidden}, dtype)
                                      : nullptr)
        , binding(runner.session)
        , seq(sequence)
        , capacity(cap)
    {
        binding.BindInput("inputs_embeds", inputs_embeds.BindingValue());
        binding.BindInput("position_ids", position_ids.BindingValue());
        binding.BindInput("attention_bias", attention_bias.BindingValue());
        binding.BindInput("logits_index", logits_index.BindingValue());
        if (head_index)
            binding.BindInput("head_index", head_index->BindingValue());
        for (size_t i = 0; i < kv_cache.size(); ++i)
        {
            binding.BindInput(("past_" + std::to_string(i)).c_str(), kv_cache[i]);
            binding.BindOutput(("present_" + std::to_string(i)).c_str(), kv_cache[i]);
        }
        binding.BindOutput("logits", logits.BindingValue());
        if (last_hidden)
            binding.BindOutput("last_hidden", last_hidden->BindingValue());
    }

    void FillCausalMeta(int64_t start_pos, int64_t valid_count, int64_t head_idx = -1)
    {
        for (int64_t i = 0; i < seq; ++i)
            position_ids.HostData()[i] = start_pos + i;
        attention_bias.WithHost(
            [&](auto* data)
            {
                using T = std::remove_pointer_t<decltype(data)>;
                for (int64_t i = 0; i < seq; ++i)
                {
                    const int64_t visible = std::min(capacity, start_pos + i + 1);
                    std::fill_n(data + i * capacity, visible, T(0.0f));
                    std::fill_n(data + i * capacity + visible, capacity - visible, T(-1e4f));
                }
            });
        logits_index.HostData()[0] = valid_count - 1;
        position_ids.CopyAsyncToDevice();
        attention_bias.CopyAsyncToDevice();
        logits_index.CopyAsyncToDevice();
        if (head_index)
        {
            head_index->HostData()[0] = head_idx;
            head_index->CopyAsyncToDevice();
        }
    }
};

}  // namespace din::tts::qwen3::detail

namespace din::tts::qwen3
{
using namespace detail;

struct Qwen3TtsPipeline::Impl
{
    Qwen3TtsConfig config;
    Json metadata;
    ONNXTensorElementDataType dtype = ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16;

    Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "din_tts_qwen3"};
    Ort::SyncStream stream{nullptr};

    std::unique_ptr<din::io::Tokenizer> tokenizer;
    std::unique_ptr<OrtRunner> text_embed;
    std::unique_ptr<OrtRunner> codec_embed;
    std::unique_ptr<OrtRunner> cp_embed;
    std::unique_ptr<OrtRunner> talker_prefill;
    std::unique_ptr<OrtRunner> talker_decode;
    std::unique_ptr<OrtRunner> cp_prefill;
    std::unique_ptr<OrtRunner> cp_decode;
    std::unique_ptr<OrtRunner> vocoder;

    Ort::RunOptions decode_options;

    int64_t hidden = 0;
    int64_t talker_vocab = 0;
    int64_t talker_layers = 0;
    int64_t talker_kv_heads = 0;
    int64_t talker_head_dim = 0;
    int64_t cache_capacity = 0;
    int64_t prefill_block = 0;

    int64_t num_code_groups = 0;
    int64_t cp_vocab = 0;
    int64_t cp_layers = 0;
    int64_t cp_kv_heads = 0;
    int64_t cp_head_dim = 0;
    int64_t cp_cache_capacity = 0;

    int sample_rate = 24000;
    int upsample_rate = 1920;
    int vocoder_frames = 300;
    int vocoder_left_context = 25;

    // Model variant metadata.
    std::string model_type;
    std::string model_size;
    bool supports_instruct = false;

    // Special token IDs from metadata.json.
    int64_t im_start_id = 0;
    int64_t im_end_id = 0;
    int64_t tts_pad_id = 0;
    int64_t tts_bos_id = 0;
    int64_t tts_eos_id = 0;
    int64_t codec_eos_id = 0;
    int64_t codec_think_id = 0;
    int64_t codec_nothink_id = 0;
    int64_t codec_think_bos_id = 0;
    int64_t codec_think_eos_id = 0;
    int64_t codec_pad_id = 0;
    int64_t codec_bos_id = 0;

    std::map<std::string, int64_t> speakers;
    std::map<std::string, std::string> speaker_dialects;
    std::map<std::string, int64_t> languages;

    // Cached host FP32 embedding tables populated once via codec_embed.onnx and cp_embed.onnx.
    std::vector<float> codec_table;  // [talker_vocab * hidden]
    std::vector<float> cp_table;     // [(num_code_groups - 1) * cp_vocab * hidden]
    std::vector<float> tts_bos_embed, tts_eos_embed, tts_pad_embed;
    std::vector<float> role_embeds;  // 3 * hidden (<|im_start|>assistant\n)

    // Persistent GPU-resident KV caches and IO bindings.
    std::vector<Ort::Value> talker_kv;
    std::vector<Ort::Value> cp_kv;
    std::unique_ptr<StepBuffers> talker_prefill_buf;
    std::unique_ptr<StepBuffers> talker_decode_buf;
    std::unique_ptr<StepBuffers> cp_prefill_buf;
    std::unique_ptr<StepBuffers> cp_decode_buf;

    // Static TRT-RTX vocoder buffers (when provider == "trt-rtx").
    std::unique_ptr<Buffer<int64_t>> vocoder_codes_buf;
    std::unique_ptr<Buffer<float>> vocoder_wav_buf;
    std::unique_ptr<Ort::IoBinding> vocoder_binding;

    std::unique_ptr<OrtRunner> MakeRunner(const std::string& name, const std::string& min_s, const std::string& opt_s,
                                          const std::string& max_s, const std::string& variant = "",
                                          bool use_cuda_graph = false)
    {
        din::common::ModelProfile profile;
        profile.min_shapes = min_s;
        profile.opt_shapes = opt_s;
        profile.max_shapes = max_s;
        const auto identity = metadata.contains("graphs") && metadata["graphs"].contains(name)
                                  ? metadata["graphs"][name].get<std::string>().substr(0, 16)
                                  : config.model_dir.filename().string();
        profile.cache_subpath = "qwen3_tts_" + name + "_" + identity + variant;
        profile.enable_cuda_graph = config.enable_cuda_graph && use_cuda_graph;
        if (!profile.enable_cuda_graph)
        {
            profile.extra_ep_options.emplace_back("enable_cuda_graph", "0");
            profile.cache_subpath += "_no_graph";
        }
        profile.embed_ep_context = false;
        return std::make_unique<OrtRunner>(
            env, (config.model_dir / (name + ".onnx")).string(), config.provider, config.ep_cache_dir.string(),
            din::common::EpContextOptions{(config.ep_context_dir / profile.cache_subpath).string()}, profile,
            stream ? &stream : nullptr);
    }

    std::vector<float> RunTextEmbed(std::span<const int64_t> ids)
    {
        if (ids.empty() || ids.size() > 1024)
            throw std::invalid_argument("text_embed expects 1..1024 tokens");
        const auto seq = static_cast<int64_t>(ids.size());
        Buffer<int64_t> input(*text_embed, {1, seq}, text_embed->HasDeviceIo());
        std::copy(ids.begin(), ids.end(), input.HostData());
        input.CopyAsyncToDevice();
        FloatBuffer output(*text_embed, {1, seq, hidden}, dtype);
        Ort::IoBinding binding(text_embed->session);
        binding.BindInput("text_ids", input.BindingValue());
        binding.BindOutput("text_embeds", output.BindingValue());
        text_embed->session.Run(Ort::RunOptions{}, binding);
        output.CopyAsyncToHostWithNotification().Sync();
        std::vector<float> out(static_cast<size_t>(seq * hidden));
        output.ReadFloats(out);
        return out;
    }

    void PopulateEmbeddingTables()
    {
        din::common::nvtx_scoped_range range{"qwen3_tts.load_embed_tables"};
        // 1. Talker codec embedding table: [talker_vocab, hidden] in chunks of <=512.
        codec_table.resize(static_cast<size_t>(talker_vocab * hidden));
        for (int64_t start = 0; start < talker_vocab; start += 512)
        {
            const int64_t count = std::min<int64_t>(512, talker_vocab - start);
            Buffer<int64_t> input(*codec_embed, {1, count}, codec_embed->HasDeviceIo());
            for (int64_t i = 0; i < count; ++i)
                input.HostData()[i] = start + i;
            input.CopyAsyncToDevice();
            FloatBuffer output(*codec_embed, {1, count, hidden}, dtype);
            Ort::IoBinding binding(codec_embed->session);
            binding.BindInput("codec_ids", input.BindingValue());
            binding.BindOutput("codec_embeds", output.BindingValue());
            codec_embed->session.Run(Ort::RunOptions{}, binding);
            output.CopyAsyncToHostWithNotification().Sync();
            output.ReadFloats(std::span<float>(codec_table.data() + start * hidden, static_cast<size_t>(count * hidden)));
        }

        // 2. Code Predictor residual embedding tables: [(num_code_groups - 1), cp_vocab, hidden] in chunks of <=32.
        const int64_t num_cp_groups = num_code_groups - 1;
        cp_table.resize(static_cast<size_t>(num_cp_groups * cp_vocab * hidden));
        for (int64_t g = 0; g < num_cp_groups; ++g)
        {
            for (int64_t start = 0; start < cp_vocab; start += 32)
            {
                const int64_t count = std::min<int64_t>(32, cp_vocab - start);
                Buffer<int64_t> g_in(*cp_embed, {1, count}, cp_embed->HasDeviceIo());
                Buffer<int64_t> t_in(*cp_embed, {1, count}, cp_embed->HasDeviceIo());
                for (int64_t i = 0; i < count; ++i)
                {
                    g_in.HostData()[i] = g;
                    t_in.HostData()[i] = start + i;
                }
                g_in.CopyAsyncToDevice();
                t_in.CopyAsyncToDevice();
                FloatBuffer output(*cp_embed, {1, count, hidden}, dtype);
                Ort::IoBinding binding(cp_embed->session);
                binding.BindInput("group_ids", g_in.BindingValue());
                binding.BindInput("token_ids", t_in.BindingValue());
                binding.BindOutput("embeds", output.BindingValue());
                cp_embed->session.Run(Ort::RunOptions{}, binding);
                output.CopyAsyncToHostWithNotification().Sync();
                const size_t offset = static_cast<size_t>((g * cp_vocab + start) * hidden);
                output.ReadFloats(std::span<float>(cp_table.data() + offset, static_cast<size_t>(count * hidden)));
            }
        }

        // 3. Static TTS special text embeddings & role prefix (<|im_start|>assistant\n).
        const std::vector<int64_t> special_ids{tts_bos_id, tts_eos_id, tts_pad_id};
        const auto special = RunTextEmbed(special_ids);
        const auto h = static_cast<size_t>(hidden);
        tts_bos_embed.assign(special.begin(), special.begin() + h);
        tts_eos_embed.assign(special.begin() + h, special.begin() + 2 * h);
        tts_pad_embed.assign(special.begin() + 2 * h, special.begin() + 3 * h);

        auto assistant_ids = tokenizer->Encode("assistant\n", false);
        std::vector<int64_t> role_ids{im_start_id};
        role_ids.insert(role_ids.end(), assistant_ids.begin(), assistant_ids.end());
        role_embeds = RunTextEmbed(role_ids);
    }

    std::span<const float> CodecRow(int64_t token_id) const
    {
        return {codec_table.data() + static_cast<size_t>(token_id * hidden), static_cast<size_t>(hidden)};
    }

    std::span<const float> CpRow(int64_t group, int64_t token_id) const
    {
        return {cp_table.data() + static_cast<size_t>((group * cp_vocab + token_id) * hidden),
                static_cast<size_t>(hidden)};
    }

    explicit Impl(Qwen3TtsConfig cfg)
        : config(std::move(cfg))
    {
        metadata = ReadJson(config.model_dir / "metadata.json");
        if (metadata.at("format_version") != 1 || metadata.at("task") != "tts")
            throw std::runtime_error("Unsupported Qwen3-TTS export format; re-export with export_qwen3_tts.py");
        dtype = ParseDtype(metadata.at("dtype").get<std::string>());
        if (config.provider == "cpu" && dtype != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
            throw std::runtime_error("CPU provider requires an FP32 Qwen3-TTS export (--dtype fp32)");

        const auto& tc = metadata.at("talker_config");
        const auto& cp = metadata.at("code_predictor_config");
        const auto& st = metadata.at("special_tokens");

        hidden = tc.at("hidden_size");
        talker_vocab = tc.at("vocab_size");
        talker_layers = tc.at("num_hidden_layers");
        talker_kv_heads = tc.at("num_key_value_heads");
        talker_head_dim = tc.at("head_dim");
        num_code_groups = tc.at("num_code_groups");
        cache_capacity = metadata.at("cache_capacity");
        prefill_block = metadata.at("prefill_block");

        cp_vocab = cp.at("vocab_size");
        cp_layers = cp.at("num_hidden_layers");
        cp_kv_heads = cp.at("num_key_value_heads");
        cp_head_dim = cp.at("head_dim");
        cp_cache_capacity = metadata.at("cp_cache_capacity");

        sample_rate = metadata.value("sample_rate", 24000);
        upsample_rate = metadata.value("upsample_rate", 1920);
        vocoder_frames = metadata.contains("vocoder_static_frames") && !metadata["vocoder_static_frames"].is_null()
                             ? metadata["vocoder_static_frames"].get<int>()
                             : config.vocoder_chunk_frames;
        vocoder_left_context = config.vocoder_left_context;
        if (vocoder_frames <= 0 || vocoder_left_context < 0 || vocoder_left_context >= vocoder_frames)
            throw std::invalid_argument("Invalid vocoder_chunk_frames / vocoder_left_context");

        model_type = metadata.value("tts_model_type", std::string{"custom_voice"});
        model_size = metadata.value("tts_model_size", std::string{"0b6"});
        supports_instruct = metadata.value(
            "supports_instruct",
            model_type == "voice_design" || (model_type == "custom_voice" && LowerTrim(model_size) != "0b6"));

        im_start_id = st.at("im_start_token_id");
        im_end_id = st.at("im_end_token_id");
        tts_pad_id = st.at("tts_pad_token_id");
        tts_bos_id = st.at("tts_bos_token_id");
        tts_eos_id = st.at("tts_eos_token_id");
        codec_eos_id = tc.at("codec_eos_token_id");
        codec_think_id = tc.at("codec_think_id");
        codec_nothink_id = tc.at("codec_nothink_id");
        codec_think_bos_id = tc.at("codec_think_bos_id");
        codec_think_eos_id = tc.at("codec_think_eos_id");
        codec_pad_id = tc.at("codec_pad_id");
        codec_bos_id = tc.at("codec_bos_id");

        for (const auto& [k, v] : metadata.at("speaker_ids").items())
            speakers[LowerTrim(k)] = v.get<int64_t>();
        if (metadata.contains("speaker_dialect"))
        {
            for (const auto& [k, v] : metadata.at("speaker_dialect").items())
                if (v.is_string())
                    speaker_dialects[LowerTrim(k)] = LowerTrim(v.get<std::string>());
        }
        for (const auto& [k, v] : metadata.at("language_ids").items())
            languages[LowerTrim(k)] = v.get<int64_t>();

        tokenizer = std::make_unique<din::io::Tokenizer>((config.model_dir / "tokenizer/tokenizer.json").string(),
                                                         din::io::TokenizerFormat::ByteBpeJson);

        if (config.provider == "trt-rtx")
        {
            din::common::RegisterTensorRTRTXProvider(env);
            stream = din::common::CreateTensorRTRTXComputeStream(env);
        }

        text_embed = MakeRunner("text_embed", "text_ids:1x1", "text_ids:1x32", "text_ids:1x1024", "", false);
        codec_embed = MakeRunner("codec_embed", "codec_ids:1x1", "codec_ids:1x16", "codec_ids:1x512", "", false);
        cp_embed = MakeRunner("cp_embed", "group_ids:1x1,token_ids:1x1", "group_ids:1x1,token_ids:1x1",
                              "group_ids:1x32,token_ids:1x32", "", false);

        const auto t_prefill_s = TalkerShape(prefill_block, hidden, cache_capacity);
        const auto t_decode_s = TalkerShape(1, hidden, cache_capacity);
        talker_prefill = MakeRunner("talker", t_prefill_s, t_prefill_s, t_prefill_s,
                                    "_prefill_kv" + std::to_string(cache_capacity), true);
        talker_decode = MakeRunner("talker", t_decode_s, t_decode_s, t_decode_s,
                                   "_decode_kv" + std::to_string(cache_capacity), true);

        const auto cp_prefill_s = CpShape(2, hidden, cp_cache_capacity);
        const auto cp_decode_s = CpShape(1, hidden, cp_cache_capacity);
        cp_prefill = MakeRunner("code_predictor", cp_prefill_s, cp_prefill_s, cp_prefill_s, "_prefill", true);
        cp_decode = MakeRunner("code_predictor", cp_decode_s, cp_decode_s, cp_decode_s, "_decode", true);

        const auto voc_s = "codes:1x" + std::to_string(num_code_groups) + "x" + std::to_string(vocoder_frames);
        vocoder = MakeRunner("vocoder", voc_s, voc_s, voc_s, "_f" + std::to_string(vocoder_frames), true);

        if (talker_decode->HasDeviceIo())
            decode_options.AddConfigEntry("disable_synchronize_execution_providers", "1");

        // Allocate persistent KV caches and static step bindings.
        const std::vector<int64_t> t_kv_shape{1, talker_kv_heads, cache_capacity, talker_head_dim};
        for (int64_t i = 0; i < 2 * talker_layers; ++i)
            talker_kv.push_back(TensorValue(*talker_decode, t_kv_shape, dtype));

        const std::vector<int64_t> cp_kv_shape{1, cp_kv_heads, cp_cache_capacity, cp_head_dim};
        for (int64_t i = 0; i < 2 * cp_layers; ++i)
            cp_kv.push_back(TensorValue(*cp_decode, cp_kv_shape, dtype));

        talker_prefill_buf = std::make_unique<StepBuffers>(*talker_prefill, prefill_block, hidden, talker_vocab,
                                                           cache_capacity, dtype, false, true, talker_kv);
        talker_decode_buf = std::make_unique<StepBuffers>(*talker_decode, 1, hidden, talker_vocab, cache_capacity,
                                                          dtype, false, true, talker_kv);
        cp_prefill_buf = std::make_unique<StepBuffers>(*cp_prefill, 2, hidden, cp_vocab, cp_cache_capacity, dtype, true,
                                                       false, cp_kv);
        cp_decode_buf = std::make_unique<StepBuffers>(*cp_decode, 1, hidden, cp_vocab, cp_cache_capacity, dtype, true,
                                                      false, cp_kv);

        if (vocoder->HasDeviceIo())
        {
            vocoder_codes_buf =
                std::make_unique<Buffer<int64_t>>(*vocoder, std::vector<int64_t>{1, num_code_groups, vocoder_frames},
                                                  true);
            vocoder_wav_buf = std::make_unique<Buffer<float>>(
                *vocoder, std::vector<int64_t>{1, 1, static_cast<int64_t>(vocoder_frames) * upsample_rate}, true);
            vocoder_binding = std::make_unique<Ort::IoBinding>(vocoder->session);
            vocoder_binding->BindInput("codes", vocoder_codes_buf->BindingValue());
            vocoder_binding->BindOutput("waveform", vocoder_wav_buf->BindingValue());
        }

        PopulateEmbeddingTables();
    }

    std::vector<float> DecodeVocoder(const std::vector<std::vector<int64_t>>& frames)
    {
        din::common::nvtx_scoped_range range{"qwen3_tts.vocoder"};
        const int total = static_cast<int>(frames.size());
        std::vector<float> wav;
        wav.reserve(static_cast<size_t>(total) * upsample_rate);

        if (!vocoder->HasDeviceIo())
        {
            // CPU EP: run exact dynamic frame length in one call when <= vocoder_frames, else chunked.
            const int chunk_max = vocoder_frames;
            int pos = 0;
            while (pos < total)
            {
                const int ctx_start = std::max(0, pos - vocoder_left_context);
                const int ctx_len = pos - ctx_start;
                const int valid_new = std::min(chunk_max - ctx_len, total - pos);
                const int valid_total = ctx_len + valid_new;

                Buffer<int64_t> codes_in(*vocoder, {1, num_code_groups, valid_total}, false);
                for (int64_t g = 0; g < num_code_groups; ++g)
                    for (int t = 0; t < valid_total; ++t)
                        codes_in.HostData()[g * valid_total + t] = frames[ctx_start + t][g];
                Buffer<float> wav_out(*vocoder, {1, 1, static_cast<int64_t>(valid_total) * upsample_rate}, false);
                Ort::IoBinding binding(vocoder->session);
                binding.BindInput("codes", codes_in.BindingValue());
                binding.BindOutput("waveform", wav_out.BindingValue());
                vocoder->session.Run(Ort::RunOptions{}, binding);
                const float* ptr = wav_out.HostData();
                wav.insert(wav.end(), ptr + ctx_len * upsample_rate, ptr + valid_total * upsample_rate);
                pos += valid_new;
            }
            return wav;
        }

        // TRT-RTX: fixed static window [1, 16, vocoder_frames] with CUDA graphs & right-padding.
        int pos = 0;
        while (pos < total)
        {
            const int ctx_start = std::max(0, pos - vocoder_left_context);
            const int ctx_len = pos - ctx_start;
            const int valid_new = std::min(vocoder_frames - ctx_len, total - pos);
            const int valid_total = ctx_len + valid_new;

            int64_t* dst = vocoder_codes_buf->HostData();
            for (int64_t g = 0; g < num_code_groups; ++g)
            {
                int64_t* row = dst + g * vocoder_frames;
                for (int t = 0; t < valid_total; ++t)
                    row[t] = frames[ctx_start + t][g];
                const int64_t pad_val = frames[ctx_start + valid_total - 1][g];
                std::fill_n(row + valid_total, vocoder_frames - valid_total, pad_val);
            }
            vocoder_codes_buf->CopyAsyncToDevice();
            vocoder->session.Run(decode_options, *vocoder_binding);
            vocoder_wav_buf->CopyAsyncToHostWithNotification().Sync();
            const float* ptr = vocoder_wav_buf->HostData();
            wav.insert(wav.end(), ptr + ctx_len * upsample_rate, ptr + valid_total * upsample_rate);
            pos += valid_new;
        }
        return wav;
    }

    SynthesisResult Synthesize(const SynthesisRequest& req)
    {
        din::common::nvtx_scoped_range total_range{"qwen3_tts.synthesize"};
        const auto t_start = std::chrono::steady_clock::now();

        if (req.text.empty())
            throw std::invalid_argument("Synthesis text must not be empty");
        if (req.max_new_tokens <= 0)
            throw std::invalid_argument("max_new_tokens must be positive");

        const auto spk_key = LowerTrim(req.speaker);
        const auto spk_it = speakers.find(spk_key);
        if (spk_it == speakers.end())
            throw std::invalid_argument("Unknown speaker: '" + req.speaker + "'");
        const int64_t speaker_token_id = spk_it->second;

        const auto lang_key = LowerTrim(req.language);
        int64_t language_id = -1;
        if (lang_key != "auto")
        {
            const auto lang_it = languages.find(lang_key);
            if (lang_it == languages.end())
                throw std::invalid_argument("Unknown language: '" + req.language + "'");
            language_id = lang_it->second;
        }
        if (lang_key == "chinese" || lang_key == "auto")
        {
            const auto d_it = speaker_dialects.find(spk_key);
            if (d_it != speaker_dialects.end())
            {
                const auto dl_it = languages.find(d_it->second);
                if (dl_it != languages.end())
                    language_id = dl_it->second;
            }
        }

        // Tokenize input text and embed via text_embed.onnx.
        const auto text_ids = tokenizer->Encode(req.text, false);
        if (text_ids.empty())
            throw std::invalid_argument("Input text produced zero tokens");
        const auto text_embeds = RunTextEmbed(text_ids);
        const size_t h = static_cast<size_t>(hidden);

        // Build CustomVoice prompt embeddings mirroring Qwen3TTSForConditionalGeneration.generate().
        std::vector<int64_t> codec_prefix;
        if (language_id < 0)
            codec_prefix = {codec_nothink_id, codec_think_bos_id, codec_think_eos_id};
        else
            codec_prefix = {codec_think_id, codec_think_bos_id, language_id, codec_think_eos_id};

        std::vector<int64_t> codec_ids = codec_prefix;
        codec_ids.push_back(speaker_token_id);
        codec_ids.push_back(codec_pad_id);
        codec_ids.push_back(codec_bos_id);

        std::vector<float> prefill;
        auto append_sum = [&](std::span<const float> a, std::span<const float> b)
        {
            const size_t base = prefill.size();
            prefill.resize(base + h);
            for (size_t i = 0; i < h; ++i)
                prefill[base + i] = a[i] + b[i];
        };

        // 0. Optional style instruction prefix (1.7B CustomVoice / VoiceDesign):
        //    <|im_start|>user\n{instruct}<|im_end|>\n (text track only).
        if (!req.instruct.empty())
        {
            if (!supports_instruct)
            {
                throw std::invalid_argument("--instruct is not supported by model '" + model_type + "' (" + model_size +
                                            "); use a 1.7B CustomVoice or VoiceDesign export");
            }
            const auto user_prefix = tokenizer->Encode("user\n", false);
            const auto ins_tokens = tokenizer->Encode(req.instruct, false);
            const auto nl_tokens = tokenizer->Encode("\n", false);
            std::vector<int64_t> instruct_ids;
            instruct_ids.reserve(2 + user_prefix.size() + ins_tokens.size() + nl_tokens.size());
            instruct_ids.push_back(im_start_id);
            instruct_ids.insert(instruct_ids.end(), user_prefix.begin(), user_prefix.end());
            instruct_ids.insert(instruct_ids.end(), ins_tokens.begin(), ins_tokens.end());
            instruct_ids.push_back(im_end_id);
            instruct_ids.insert(instruct_ids.end(), nl_tokens.begin(), nl_tokens.end());
            const auto instruct_embeds = RunTextEmbed(instruct_ids);
            prefill.insert(prefill.end(), instruct_embeds.begin(), instruct_embeds.end());
        }

        // 1. Role prefix: <|im_start|>assistant\n (3 tokens)
        prefill.insert(prefill.end(), role_embeds.begin(), role_embeds.end());

        // 2. Codec/speaker prefix: [tts_pad * (N-2), tts_bos] + codec_ids[:-1]
        const size_t n_pad = codec_ids.size() - 2;
        for (size_t i = 0; i < n_pad; ++i)
            append_sum(tts_pad_embed, CodecRow(codec_ids[i]));
        append_sum(tts_bos_embed, CodecRow(codec_ids[n_pad]));

        // 3. Text track (dual-track streaming default vs non-streaming mode).
        std::vector<float> trailing;  // [num_trailing * h]
        const auto codec_pad_e = CodecRow(codec_pad_id);
        const auto codec_bos_e = CodecRow(codec_bos_id);
        if (req.non_streaming_mode)
        {
            for (size_t t = 0; t < text_ids.size(); ++t)
                append_sum({text_embeds.data() + t * h, h}, codec_pad_e);
            append_sum(tts_eos_embed, codec_pad_e);
            append_sum(tts_pad_embed, codec_bos_e);
            trailing = tts_pad_embed;
        }
        else
        {
            append_sum({text_embeds.data(), h}, codec_bos_e);
            if (text_ids.size() > 1)
                trailing.insert(trailing.end(), text_embeds.begin() + h, text_embeds.end());
            trailing.insert(trailing.end(), tts_eos_embed.begin(), tts_eos_embed.end());
        }

        const size_t prefill_tokens = prefill.size() / h;
        const size_t trailing_tokens = trailing.size() / h;
        if (prefill_tokens >= static_cast<size_t>(cache_capacity))
            throw std::runtime_error("Prompt length exceeds exported Talker KV cache capacity");

        // Zero Talker KV cache on the shared stream before prefill.
        for (auto& kv : talker_kv)
            ZeroTensor(*talker_decode, kv);

        std::vector<float> talker_logits(static_cast<size_t>(talker_vocab));
        std::vector<float> talker_hidden(h);
        std::vector<float> cp_logits(static_cast<size_t>(cp_vocab));

        // Chunked static Talker prefill.
        const auto t_prefill0 = std::chrono::steady_clock::now();
        {
            din::common::nvtx_scoped_range range{"qwen3_tts.talker_prefill"};
            for (size_t offset = 0; offset < prefill_tokens; offset += static_cast<size_t>(prefill_block))
            {
                const size_t valid = std::min<size_t>(static_cast<size_t>(prefill_block), prefill_tokens - offset);
                talker_prefill_buf->inputs_embeds.Fill(0.0f);
                talker_prefill_buf->inputs_embeds.WriteFloats({prefill.data() + offset * h, valid * h}, 0);
                talker_prefill_buf->inputs_embeds.CopyAsyncToDevice();
                talker_prefill_buf->FillCausalMeta(static_cast<int64_t>(offset), static_cast<int64_t>(valid));
                talker_prefill->session.Run(Ort::RunOptions{}, talker_prefill_buf->binding);
            }
            talker_prefill_buf->logits.CopyAsyncToHost();
            talker_prefill_buf->last_hidden->CopyAsyncToHostWithNotification().Sync();
            talker_prefill_buf->logits.ReadFloats(talker_logits);
            talker_prefill_buf->last_hidden->ReadFloats(talker_hidden);
        }
        const float prefill_sec = std::chrono::duration<float>(std::chrono::steady_clock::now() - t_prefill0).count();

        // Autoregressive generation loop (12.5 Hz frames).
        SamplerRng rng(req.sampling.seed);
        SamplingScratch scratch;
        std::vector<int64_t> generated_code0;
        std::vector<std::vector<int64_t>> all_codes;
        std::vector<float> sum_embed(h);
        std::vector<float> cp_in0(2 * h);

        int64_t cur_pos = static_cast<int64_t>(prefill_tokens);
        const int max_frames =
            std::min(req.max_new_tokens, static_cast<int>(cache_capacity - static_cast<int64_t>(prefill_tokens)));
        bool reached_eos = false;
        double talker_decode_sec = 0.0;
        double code_predictor_sec = 0.0;

        for (int step = 0; step < max_frames; ++step)
        {
            ApplyTalkerSuppression(talker_logits, codec_eos_id, step < 2);
            ApplyRepetitionPenalty(talker_logits, generated_code0, req.sampling.repetition_penalty, scratch.seen);
            const int64_t code0 =
                SampleToken(talker_logits, rng, req.sampling.temperature, req.sampling.top_k, req.sampling.top_p,
                            req.sampling.greedy, scratch);
            if (code0 == codec_eos_id)
            {
                reached_eos = true;
                break;
            }
            generated_code0.push_back(code0);

            std::vector<int64_t> frame(static_cast<size_t>(num_code_groups));
            frame[0] = code0;
            const auto code0_e = CodecRow(code0);
            std::copy(code0_e.begin(), code0_e.end(), sum_embed.begin());

            // Inner 15-step Code Predictor loop with GPU-resident TensorScatter KV + CUDA graphs.
            const auto tcp0 = std::chrono::steady_clock::now();
            {
                din::common::nvtx_scoped_range range{"qwen3_tts.code_predictor"};
                for (auto& kv : cp_kv)
                    ZeroTensor(*cp_decode, kv);

                std::copy(talker_hidden.begin(), talker_hidden.end(), cp_in0.begin());
                std::copy(code0_e.begin(), code0_e.end(), cp_in0.begin() + h);
                cp_prefill_buf->inputs_embeds.WriteFloats(cp_in0, 0);
                cp_prefill_buf->inputs_embeds.CopyAsyncToDevice();
                cp_prefill_buf->FillCausalMeta(0, 2, 0);
                cp_prefill->session.Run(decode_options, cp_prefill_buf->binding);
                cp_prefill_buf->logits.CopyAsyncToHostWithNotification().Sync();
                cp_prefill_buf->logits.ReadFloats(cp_logits);

                int64_t tok = SampleToken(cp_logits, rng, req.sampling.cp_temperature, req.sampling.cp_top_k,
                                          req.sampling.cp_top_p, req.sampling.cp_greedy || req.sampling.greedy, scratch);
                frame[1] = tok;

                for (int64_t g = 1; g < num_code_groups - 1; ++g)
                {
                    const auto tok_e = CpRow(g - 1, tok);
                    for (size_t i = 0; i < h; ++i)
                        sum_embed[i] += tok_e[i];

                    cp_decode_buf->inputs_embeds.WriteFloats(tok_e, 0);
                    cp_decode_buf->inputs_embeds.CopyAsyncToDevice();
                    cp_decode_buf->FillCausalMeta(g + 1, 1, g);
                    cp_decode->session.Run(decode_options, cp_decode_buf->binding);
                    cp_decode_buf->logits.CopyAsyncToHostWithNotification().Sync();
                    cp_decode_buf->logits.ReadFloats(cp_logits);

                    tok = SampleToken(cp_logits, rng, req.sampling.cp_temperature, req.sampling.cp_top_k,
                                      req.sampling.cp_top_p, req.sampling.cp_greedy || req.sampling.greedy, scratch);
                    frame[static_cast<size_t>(g + 1)] = tok;
                }

                // Add final group (14) embedding to Talker feedback sum.
                const auto last_e = CpRow(num_code_groups - 2, tok);
                for (size_t i = 0; i < h; ++i)
                    sum_embed[i] += last_e[i];
            }
            code_predictor_sec += std::chrono::duration<double>(std::chrono::steady_clock::now() - tcp0).count();
            all_codes.push_back(std::move(frame));

            if (step + 1 == max_frames)
                break;

            // Add next trailing text embedding (or tts_pad) and run Talker decode step.
            const std::span<const float> trail =
                static_cast<size_t>(step) < trailing_tokens
                    ? std::span<const float>(trailing.data() + static_cast<size_t>(step) * h, h)
                    : std::span<const float>(tts_pad_embed);
            for (size_t i = 0; i < h; ++i)
                sum_embed[i] += trail[i];

            const auto td0 = std::chrono::steady_clock::now();
            {
                din::common::nvtx_scoped_range range{"qwen3_tts.talker_decode"};
                talker_decode_buf->inputs_embeds.WriteFloats(sum_embed, 0);
                talker_decode_buf->inputs_embeds.CopyAsyncToDevice();
                talker_decode_buf->FillCausalMeta(cur_pos++, 1);
                talker_decode->session.Run(decode_options, talker_decode_buf->binding);
                talker_decode_buf->logits.CopyAsyncToHost();
                talker_decode_buf->last_hidden->CopyAsyncToHostWithNotification().Sync();
                talker_decode_buf->logits.ReadFloats(talker_logits);
                talker_decode_buf->last_hidden->ReadFloats(talker_hidden);
            }
            talker_decode_sec += std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count();
        }

        if (all_codes.empty())
            throw std::runtime_error("Talker produced zero audio frames (immediate EOS)");

        const auto tv0 = std::chrono::steady_clock::now();
        auto samples = DecodeVocoder(all_codes);
        const float vocoder_sec = std::chrono::duration<float>(std::chrono::steady_clock::now() - tv0).count();
        const float total_sec = std::chrono::duration<float>(std::chrono::steady_clock::now() - t_start).count();

        SynthesisResult result;
        result.audio.sample_rate = sample_rate;
        result.audio.samples = std::move(samples);
        result.prefill_tokens = prefill_tokens;
        result.frames_generated = all_codes.size();
        result.reached_eos = reached_eos;
        result.audio_seconds = static_cast<float>(result.audio.Duration());
        result.prefill_seconds = prefill_sec;
        result.talker_decode_seconds = static_cast<float>(talker_decode_sec);
        result.code_predictor_seconds = static_cast<float>(code_predictor_sec);
        result.vocoder_seconds = vocoder_sec;
        result.total_seconds = total_sec;
        return result;
    }
};

Qwen3TtsPipeline::Qwen3TtsPipeline(Qwen3TtsConfig config)
    : impl_(std::make_unique<Impl>(std::move(config)))
{
}

Qwen3TtsPipeline::~Qwen3TtsPipeline() = default;

SynthesisResult Qwen3TtsPipeline::Synthesize(const SynthesisRequest& request)
{
    return impl_->Synthesize(request);
}

SynthesisResult Qwen3TtsPipeline::SynthesizeToFile(const SynthesisRequest& request,
                                                   const std::filesystem::path& wav_path)
{
    auto result = Synthesize(request);
    din::io::SaveAudio(wav_path, result.audio);
    return result;
}

std::string Qwen3TtsPipeline::ModelType() const
{
    return impl_->model_type;
}

std::string Qwen3TtsPipeline::ModelSize() const
{
    return impl_->model_size;
}

bool Qwen3TtsPipeline::SupportsInstruct() const
{
    return impl_->supports_instruct;
}

std::vector<std::string> Qwen3TtsPipeline::SupportedSpeakers() const
{
    std::vector<std::string> out;
    out.reserve(impl_->speakers.size());
    for (const auto& [name, _] : impl_->speakers)
        out.push_back(name);
    return out;
}

std::vector<std::string> Qwen3TtsPipeline::SupportedLanguages() const
{
    std::vector<std::string> out;
    out.reserve(impl_->languages.size());
    for (const auto& [name, _] : impl_->languages)
        out.push_back(name);
    return out;
}

}  // namespace din::tts::qwen3
