# SPDX-License-Identifier: Apache-2.0
"""Export Qwen3-TTS (12Hz) to standard opset-24 ONNX graphs for ORT and TensorRT RTX.

Default precision matches upstream checkpoints: BF16 for Talker/CodePredictor/embeddings
and FP32 for the 12Hz speech tokenizer decoder (vocoder). Use --dtype fp32 for CPU EP.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import types
from pathlib import Path
from types import MethodType

import onnx
import torch
import transformers
from huggingface_hub import snapshot_download
from torch import nn
from torch.nn import functional as F
from transformers import AutoTokenizer, PreTrainedModel
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from common.model_export.kv_cache import FixedKVCache  # noqa: E402

DEFAULT_MODEL = "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"
VARIANT_SUFFIX = {"custom_voice": "CustomVoice"}
VARIANT_SLUG = {"custom_voice": "customvoice"}
GRAPH_NAMES = ("text_embed", "codec_embed", "cp_embed", "talker", "code_predictor", "vocoder")
FORMAT_VERSION = 1


def import_qwen_tts_12hz():
    """Import Qwen3-TTS 12Hz model classes without triggering unused 25Hz/Gradio deps."""
    spec = importlib.util.find_spec("qwen_tts")
    if spec is None or spec.origin is None:
        raise ImportError(
            "qwen-tts is required for export. Install dependencies from tts/qwen3/requirements.txt "
            "and `pip install --no-deps qwen-tts==0.1.1`."
        )
    pkg_dir = Path(spec.origin).parent
    if "qwen_tts" not in sys.modules:
        for name, sub in (("qwen_tts", pkg_dir), ("qwen_tts.core", pkg_dir / "core")):
            mod = types.ModuleType(name)
            mod.__path__ = [str(sub)]
            sys.modules[name] = mod

        from qwen_tts.core.tokenizer_12hz.configuration_qwen3_tts_tokenizer_v2 import Qwen3TTSTokenizerV2Config
        from qwen_tts.core.tokenizer_12hz.modeling_qwen3_tts_tokenizer_v2 import Qwen3TTSTokenizerV2Model
        from qwen_tts.core.tokenizer_25hz.configuration_qwen3_tts_tokenizer_v1 import Qwen3TTSTokenizerV1Config

        class _UnusedV1Model(PreTrainedModel):
            config_class = Qwen3TTSTokenizerV1Config

        core_mod = sys.modules["qwen_tts.core"]
        core_mod.Qwen3TTSTokenizerV2Config = Qwen3TTSTokenizerV2Config
        core_mod.Qwen3TTSTokenizerV2Model = Qwen3TTSTokenizerV2Model
        core_mod.Qwen3TTSTokenizerV1Config = Qwen3TTSTokenizerV1Config
        core_mod.Qwen3TTSTokenizerV1Model = _UnusedV1Model

    from qwen_tts.core.models.modeling_qwen3_tts import (
        Qwen3TTSForConditionalGeneration,
        apply_rotary_pos_emb,
    )
    from qwen_tts.core.tokenizer_12hz.modeling_qwen3_tts_tokenizer_v2 import (
        EuclideanCodebook,
        Qwen3TTSTokenizerV2CausalConvNet,
        Qwen3TTSTokenizerV2Model,
        SnakeBeta,
    )

    return (
        Qwen3TTSForConditionalGeneration,
        apply_rotary_pos_emb,
        Qwen3TTSTokenizerV2Model,
        EuclideanCodebook,
        Qwen3TTSTokenizerV2CausalConvNet,
        SnakeBeta,
    )


class TtsFixedKVCache(FixedKVCache):
    """FixedKVCache adapter accepting HF's optional 4th `cache_kwargs` argument."""

    def update(self, key, value, layer_idx, cache_kwargs=None):
        return super().update(key, value, layer_idx)


def _manual_attention(q, k, v, bias, scale):
    scores = q @ k.transpose(-1, -2) * scale
    if bias is not None:
        scores = scores + bias
    return torch.softmax(scores.float(), dim=-1).to(v.dtype) @ v


def export_attention_fp32(module, query, key, value, attention_mask, scaling=None, **kwargs):
    # Fold GQA query groups into the query axis so TRT-RTX doesn't replicate full KV heads.
    batch, heads, sequence, width = query.shape
    kv_heads = key.shape[1]
    groups = heads // kv_heads
    if groups > 1:
        query = query.reshape(batch, kv_heads, groups * sequence, width)
        if attention_mask is not None:
            attention_mask = attention_mask.repeat(1, 1, groups, 1)
    output = _manual_attention(query, key, value, attention_mask, scaling)
    if groups > 1:
        output = output.reshape(batch, heads, sequence, width)
    return output.transpose(1, 2), None


def decode_attention(module, query, key, value, attention_mask, scaling=None, **kwargs):
    if query.dtype == torch.float32:
        return export_attention_fp32(module, query, key, value, attention_mask, scaling, **kwargs)
    output = F.scaled_dot_product_attention(
        query,
        key,
        value,
        attn_mask=attention_mask,
        scale=scaling,
        enable_gqa=query.shape[1] != key.shape[1],
    )
    return output.transpose(1, 2), None


ALL_ATTENTION_FUNCTIONS.register("qwen3_tts_decode", decode_attention)


def _compute_1d_rope(rotary_emb, x, position_ids):
    inv_freq = rotary_emb.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1)
    pos = position_ids[:, None, :].float()
    freqs = (inv_freq @ pos).transpose(1, 2)
    emb = torch.cat((freqs, freqs), dim=-1)
    cos = emb.cos() * rotary_emb.attention_scaling
    sin = emb.sin() * rotary_emb.attention_scaling
    return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


def _make_1d_talker_attn_forward(apply_rotary_pos_emb):
    """Replace redundant 3D MRoPE scatter with equivalent 1D RoPE (all 3 axes share position_ids)."""

    def forward(
        self,
        hidden_states,
        position_embeddings,
        attention_mask,
        past_key_values=None,
        cache_position=None,
        **kwargs,
    ):
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if past_key_values is not None:
            key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx)

        attention_interface = ALL_ATTENTION_FUNCTIONS[self.config._attn_implementation]
        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            scaling=self.scaling,
            **kwargs,
        )
        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        return self.o_proj(attn_output), attn_weights

    return forward


class TextEmbed(nn.Module):
    def __init__(self, talker):
        super().__init__()
        self.text_embedding = talker.model.text_embedding
        self.text_projection = talker.text_projection

    def forward(self, text_ids):
        return self.text_projection(self.text_embedding(text_ids))


class CodecEmbed(nn.Module):
    def __init__(self, talker):
        super().__init__()
        self.codec_embedding = talker.model.codec_embedding

    def forward(self, codec_ids):
        return self.codec_embedding(codec_ids)


class CpEmbed(nn.Module):
    """Unified lookup across all (num_code_groups - 1) residual Code Predictor tables."""

    def __init__(self, code_predictor):
        super().__init__()
        tables = [emb.weight.detach() for emb in code_predictor.model.codec_embedding]
        self.vocab_size = tables[0].shape[0]
        self.register_buffer("table", torch.cat(tables, dim=0))  # [(G-1)*V, talker_hidden]

    def forward(self, group_ids, token_ids):
        flat_ids = group_ids * self.vocab_size + token_ids
        return F.embedding(flat_ids, self.table)


class TalkerDecoder(nn.Module):
    """Unified Talker prefill and single-token decode with fixed-capacity TensorScatter KV cache."""

    def __init__(self, talker, apply_rotary_pos_emb):
        super().__init__()
        self.model = talker.model
        self.codec_head = talker.codec_head
        self.model.config._attn_implementation = "qwen3_tts_decode"
        attn_fwd = _make_1d_talker_attn_forward(apply_rotary_pos_emb)
        for layer in self.model.layers:
            layer.self_attn.forward = MethodType(attn_fwd, layer.self_attn)

    def forward(self, inputs_embeds, position_ids, attention_bias, logits_index, *past):
        x = inputs_embeds
        rotary = _compute_1d_rope(self.model.rotary_emb, x, position_ids)
        cache = TtsFixedKVCache(past, position_ids, tensor_scatter=True)
        for layer in self.model.layers:
            x = layer(
                x,
                attention_mask=attention_bias,
                position_embeddings=rotary,
                past_key_values=cache,
            )[0]
        hidden = self.model.norm(x)
        selected = hidden.index_select(1, logits_index).squeeze(1)  # [1, hidden]
        logits = self.codec_head(selected)  # [1, vocab]
        return logits, selected, *cache.present


class CodePredictorDecoder(nn.Module):
    """Unified Code Predictor prefill (seq=2) and step decode (seq=1) with TensorScatter KV."""

    def __init__(self, code_predictor):
        super().__init__()
        self.model = code_predictor.model
        self.projection = code_predictor.small_to_mtp_projection
        self.model.config._attn_implementation = "qwen3_tts_decode"
        # Stack all 15 per-group LM head weights into [num_groups-1, vocab, cp_hidden].
        self.register_buffer(
            "lm_head_weights",
            torch.stack([head.weight.detach() for head in code_predictor.lm_head], dim=0),
        )

    def forward(self, inputs_embeds, position_ids, attention_bias, logits_index, head_index, *past):
        x = self.projection(inputs_embeds)
        rotary = _compute_1d_rope(self.model.rotary_emb, x, position_ids)
        cache = TtsFixedKVCache(past, position_ids, tensor_scatter=True)
        for layer in self.model.layers:
            x = layer(
                x,
                attention_mask=attention_bias,
                position_embeddings=rotary,
                past_key_values=cache,
            )[0]
        hidden = self.model.norm(x)
        selected = hidden.index_select(1, logits_index).squeeze(1)  # [1, cp_hidden]
        weight = self.lm_head_weights.index_select(0, head_index).squeeze(0)  # [vocab, cp_hidden]
        logits = F.linear(selected, weight)  # [1, vocab]
        return logits, *cache.present


def _optimize_vocoder_modules(decoder, EuclideanCodebook, CausalConvNet, SnakeBeta):
    """Fold constant transforms and simplify stride-1 causal padding before tracing."""
    for mod in decoder.modules():
        if isinstance(mod, CausalConvNet) and mod.stride == 1:
            # For stride=1, padding = kernel_size - 1 => ideal_length == length => extra_padding == 0.
            mod._get_extra_padding_for_conv1d = MethodType(lambda self, hidden_state: 0, mod)
        elif isinstance(mod, SnakeBeta):
            with torch.no_grad():
                alpha_exp = torch.exp(mod.alpha.float()).view(1, -1, 1).to(mod.alpha.dtype)
                beta_inv = (1.0 / (torch.exp(mod.beta.float()) + mod.no_div_by_zero)).view(1, -1, 1).to(mod.beta.dtype)
            mod.register_buffer("_alpha_exp", alpha_exp)
            mod.register_buffer("_beta_inv", beta_inv)

            def _snake_forward(self, hidden_states):
                return hidden_states + self._beta_inv * torch.sin(hidden_states * self._alpha_exp).square()

            mod.forward = MethodType(_snake_forward, mod)
        elif isinstance(mod, EuclideanCodebook):
            with torch.no_grad():
                emb = (mod.embedding_sum.float() / mod.cluster_usage.float().clamp(min=mod.epsilon)[:, None]).to(
                    mod.embedding_sum.dtype
                )
            mod.register_buffer("_folded_embedding", emb)
            mod.decode = MethodType(lambda self, codes: F.embedding(codes, self._folded_embedding), mod)


class VocoderDecoder(nn.Module):
    """12Hz RVQ codes [1, 16, T] -> 24 kHz mono waveform [1, 1, 1920*T]."""

    def __init__(self, speech_decoder, EuclideanCodebook, CausalConvNet, SnakeBeta):
        super().__init__()
        self.decoder = speech_decoder
        self.window_size = speech_decoder.config.sliding_window
        _optimize_vocoder_modules(self.decoder, EuclideanCodebook, CausalConvNet, SnakeBeta)
        self.decoder.pre_transformer.config._attn_implementation = "qwen3_tts_decode"

    def forward(self, codes):
        dec = self.decoder
        hidden = dec.quantizer.decode(codes)
        hidden = dec.pre_conv(hidden).transpose(1, 2)

        # Run pre_transformer with explicit pure-tensor sliding-window causal bias (avoids torch.vmap).
        pt = dec.pre_transformer
        h = pt.input_proj(hidden)
        seq = h.shape[1]
        pos = torch.arange(seq, device=codes.device, dtype=torch.int64)
        position_ids = pos.unsqueeze(0)
        diff = pos[:, None] - pos[None, :]
        allowed = (diff >= 0) & (diff < self.window_size)
        bias = torch.zeros((1, 1, seq, seq), dtype=h.dtype, device=codes.device).masked_fill(
            ~allowed[None, None], -1e4
        )
        rotary = _compute_1d_rope(pt.rotary_emb, h, position_ids)
        for layer in pt.layers:
            h = layer(
                h,
                attention_mask=bias,
                position_ids=position_ids,
                position_embeddings=rotary,
            )
        hidden = pt.output_proj(pt.norm(h)).permute(0, 2, 1)

        for blocks in dec.upsample:
            for block in blocks:
                hidden = block(hidden)
        wav = hidden
        for block in dec.decoder:
            wav = block(wav)
        return wav.clamp(min=-1.0, max=1.0).float()


def export_onnx(module, args, path: Path, names, outputs, shapes):
    print(f"Exporting {path.name}", flush=True)
    path.unlink(missing_ok=True)
    path.with_suffix(".onnx.data").unlink(missing_ok=True)
    torch.onnx.export(
        module.eval(),
        args,
        str(path),
        input_names=names,
        output_names=outputs,
        dynamo=True,
        optimize=True,
        dynamic_shapes=shapes,
        opset_version=24,
        external_data=True,
    )
    onnx.checker.check_model(str(path))
    print(f"Checked {path}", flush=True)


def save_metadata(output: Path, metadata: dict):
    metadata["graphs"] = {}
    for name in GRAPH_NAMES:
        if not (output / f"{name}.onnx").is_file():
            continue
        digest = hashlib.sha256()
        for suffix in (".onnx", ".onnx.data"):
            p = output / f"{name}{suffix}"
            if p.exists():
                with p.open("rb") as fh:
                    while chunk := fh.read(8 * 1024 * 1024):
                        digest.update(chunk)
        metadata["graphs"][name] = digest.hexdigest()
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


@torch.inference_mode()
def export_text_embed(model, output: Path):
    seq = torch.export.Dim("sequence", min=1, max=1024)
    export_onnx(
        TextEmbed(model.talker),
        (torch.ones(1, 4, dtype=torch.int64),),
        output / "text_embed.onnx",
        ["text_ids"],
        ["text_embeds"],
        {"text_ids": {1: seq}},
    )


@torch.inference_mode()
def export_codec_embed(model, output: Path):
    seq = torch.export.Dim("sequence", min=1, max=512)
    export_onnx(
        CodecEmbed(model.talker),
        (torch.ones(1, 4, dtype=torch.int64),),
        output / "codec_embed.onnx",
        ["codec_ids"],
        ["codec_embeds"],
        {"codec_ids": {1: seq}},
    )


@torch.inference_mode()
def export_cp_embed(model, output: Path):
    seq = torch.export.Dim("sequence", min=1, max=32)
    export_onnx(
        CpEmbed(model.talker.code_predictor),
        (torch.zeros(1, 2, dtype=torch.int64), torch.ones(1, 2, dtype=torch.int64)),
        output / "cp_embed.onnx",
        ["group_ids", "token_ids"],
        ["embeds"],
        {"group_ids": {1: seq}, "token_ids": {1: seq}},
    )


@torch.inference_mode()
def export_talker(model, output: Path, cache_capacity: int, prefill_block: int, apply_rotary_pos_emb):
    dtype = model.dtype
    tc = model.config.talker_config
    past = tuple(
        torch.zeros(1, tc.num_key_value_heads, cache_capacity, tc.head_dim, dtype=dtype)
        for _ in range(2 * tc.num_hidden_layers)
    )
    seq = torch.export.Dim("sequence", min=1, max=prefill_block)
    inputs = (
        torch.zeros(1, 3, tc.hidden_size, dtype=dtype),
        torch.arange(3, dtype=torch.int64)[None],
        torch.zeros(1, 1, 3, cache_capacity, dtype=dtype),
        torch.tensor([2], dtype=torch.int64),
        *past,
    )
    names = ["inputs_embeds", "position_ids", "attention_bias", "logits_index"]
    export_onnx(
        TalkerDecoder(model.talker, apply_rotary_pos_emb),
        inputs,
        output / "talker.onnx",
        names + [f"past_{i}" for i in range(len(past))],
        ["logits", "last_hidden"] + [f"present_{i}" for i in range(len(past))],
        {
            "inputs_embeds": {1: seq},
            "position_ids": {1: seq},
            "attention_bias": {2: seq},
            "logits_index": {},
            "past": tuple({} for _ in past),
        },
    )


@torch.inference_mode()
def export_code_predictor(model, output: Path):
    dtype = model.dtype
    tc = model.config.talker_config
    cp = tc.code_predictor_config
    cp_capacity = cp.num_code_groups  # 16 positions: [talker_hidden, code_0, code_1..code_14]
    past = tuple(
        torch.zeros(1, cp.num_key_value_heads, cp_capacity, cp.head_dim, dtype=dtype)
        for _ in range(2 * cp.num_hidden_layers)
    )
    seq = torch.export.Dim("sequence", min=1, max=2)
    inputs = (
        torch.zeros(1, 2, tc.hidden_size, dtype=dtype),
        torch.arange(2, dtype=torch.int64)[None],
        torch.zeros(1, 1, 2, cp_capacity, dtype=dtype),
        torch.tensor([1], dtype=torch.int64),
        torch.tensor([0], dtype=torch.int64),
        *past,
    )
    names = ["inputs_embeds", "position_ids", "attention_bias", "logits_index", "head_index"]
    export_onnx(
        CodePredictorDecoder(model.talker.code_predictor),
        inputs,
        output / "code_predictor.onnx",
        names + [f"past_{i}" for i in range(len(past))],
        ["logits"] + [f"present_{i}" for i in range(len(past))],
        {
            "inputs_embeds": {1: seq},
            "position_ids": {1: seq},
            "attention_bias": {2: seq},
            "logits_index": {},
            "head_index": {},
            "past": tuple({} for _ in past),
        },
    )


@torch.inference_mode()
def export_vocoder(speech_tok, output: Path, static_frames: int | None, cls_tuple):
    EuclideanCodebook, CausalConvNet, SnakeBeta = cls_tuple
    speech_dec = speech_tok.decoder.eval()
    wrapper = VocoderDecoder(speech_dec, EuclideanCodebook, CausalConvNet, SnakeBeta).eval()

    num_q = speech_dec.config.num_quantizers
    if static_frames is not None:
        dummy = torch.zeros(1, num_q, static_frames, dtype=torch.int64)
        shapes = None
    else:
        dummy = torch.zeros(1, num_q, 16, dtype=torch.int64)
        shapes = {"codes": {2: torch.export.Dim("frames", min=1, max=300)}}

    export_onnx(
        wrapper,
        (dummy,),
        output / "vocoder.onnx",
        ["codes"],
        ["waveform"],
        shapes,
    )


def resolve_checkpoint(model_id_or_path: str, revision: str | None, download_dir: Path | None) -> Path:
    local = Path(model_id_or_path)
    if local.is_dir():
        return local
    target = download_dir or Path("artifacts/qwen3_tts/hf_checkpoints") / model_id_or_path.replace("/", "--")
    return Path(snapshot_download(model_id_or_path, revision=revision, local_dir=str(target)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        "--checkpoint",
        dest="model",
        help="HF model ID or local checkpoint directory (overrides --size/--variant)",
    )
    parser.add_argument("--size", choices=["0.6B", "1.7B"], help="Model size when using default HF ID (default: 0.6B)")
    parser.add_argument(
        "--variant",
        choices=sorted(VARIANT_SUFFIX),
        default="custom_voice",
        help="Model variant when using default HF ID (default: custom_voice)",
    )
    parser.add_argument("--revision", help="Optional HF revision or commit")
    parser.add_argument("--download-dir", type=Path, help="Local cache directory for HF checkpoint download")
    parser.add_argument("--output", type=Path, help="Output ONNX artifact directory")
    parser.add_argument("--dtype", choices=["original", "fp16", "fp32"], default="original")
    parser.add_argument("--vocoder-dtype", choices=["fp32", "fp16", "bf16"], default="fp32")
    parser.add_argument(
        "--vocoder-frames",
        type=int,
        default=None,
        help="Optional static vocoder frame count (e.g., 300). Default exports dynamic 1..300.",
    )
    parser.add_argument("--cache-capacity", type=int, choices=range(256, 8193, 256), default=2048, metavar="TOKENS")
    parser.add_argument("--prefill-block", type=int, choices=[64, 128, 256], default=128)
    parser.add_argument("--only", choices=GRAPH_NAMES, help="Re-export a single subgraph")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    precision = "bf16" if args.dtype == "original" else args.dtype
    default_size = args.size or "0.6B"
    default_model = f"Qwen/Qwen3-TTS-12Hz-{default_size}-{VARIANT_SUFFIX[args.variant]}"
    if args.output is None:
        if args.model:
            tag = Path(args.model).name.lower().replace("qwen3-tts-12hz-", "").removeprefix("hf-")
        else:
            tag = f"{default_size.lower()}-{VARIANT_SLUG[args.variant]}"
        args.output = Path(f"artifacts/qwen3_tts/{tag}-onnx-{precision}")

    metadata_path = args.output / "metadata.json"
    existing = json.loads(metadata_path.read_text(encoding="utf-8")) if args.only and metadata_path.exists() else {}
    existing_source = existing.get("source", {})
    args.model = args.model or (existing_source.get("model") if args.size is None else None) or default_model
    args.revision = args.revision if args.revision is not None else existing_source.get("revision")

    if existing:
        if existing_source.get("model") != args.model or existing_source.get("revision") != args.revision:
            parser.error("Partial export (--only) requires the original checkpoint and revision; use a new --output")
        requested_dtype = {"original": "bfloat16", "fp16": "float16", "fp32": "float32"}[args.dtype]
        if args.only != "vocoder" and existing.get("dtype") != requested_dtype:
            parser.error(
                f"Partial export (--only {args.only}) requires matching --dtype ({existing.get('dtype')}); "
                "use a new --output directory to change precision"
            )

    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)

    (
        Qwen3TTSForConditionalGeneration,
        apply_rotary_pos_emb,
        Qwen3TTSTokenizerV2Model,
        EuclideanCodebook,
        CausalConvNet,
        SnakeBeta,
    ) = import_qwen_tts_12hz()

    ckpt_dir = resolve_checkpoint(args.model, args.revision, args.download_dir)
    need_talker = args.only != "vocoder" or not existing
    need_vocoder = args.only in (None, "vocoder") or not existing

    model = None
    if need_talker:
        torch_dtype = {"original": "auto", "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
        model = Qwen3TTSForConditionalGeneration.from_pretrained(
            ckpt_dir,
            dtype=torch_dtype,
            attn_implementation="eager",
        ).eval()
        if model.config.tts_model_type != "custom_voice":
            print(
                f"Warning: tested primarily on custom_voice; exporting tts_model_type={model.config.tts_model_type}",
                flush=True,
            )

    # Load the 12Hz speech tokenizer independently at its own precision so --dtype fp16
    # does not silently truncate the native FP32 vocoder weights before upcasting.
    speech_tok = None
    vocoder_dtype_name = {"fp32": "float32", "fp16": "float16", "bf16": "bfloat16"}[args.vocoder_dtype]
    if need_vocoder:
        vocoder_torch_dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[args.vocoder_dtype]
        speech_tok = Qwen3TTSTokenizerV2Model.from_pretrained(
            ckpt_dir / "speech_tokenizer",
            dtype=vocoder_torch_dtype,
            attn_implementation="eager",
        ).eval()

    # Save HF fast tokenizer (including tokenizer.json for C++ din::io::Tokenizer ByteBpeJson).
    if args.only is None or not (args.output / "tokenizer/tokenizer.json").exists():
        tokenizer = AutoTokenizer.from_pretrained(ckpt_dir)
        tokenizer.save_pretrained(args.output / "tokenizer")

    if args.only in (None, "text_embed"):
        export_text_embed(model, args.output)
    if args.only in (None, "codec_embed"):
        export_codec_embed(model, args.output)
    if args.only in (None, "cp_embed"):
        export_cp_embed(model, args.output)
    if args.only in (None, "talker"):
        export_talker(model, args.output, args.cache_capacity, args.prefill_block, apply_rotary_pos_emb)
    if args.only in (None, "code_predictor"):
        export_code_predictor(model, args.output)
    if args.only in (None, "vocoder"):
        export_vocoder(
            speech_tok,
            args.output,
            args.vocoder_frames,
            (EuclideanCodebook, CausalConvNet, SnakeBeta),
        )

    if args.only and existing:
        # Preserve metadata for untouched graphs; update only fields owned by the re-exported graph.
        metadata = dict(existing)
        if args.only == "talker":
            metadata["cache_capacity"] = args.cache_capacity
            metadata["prefill_block"] = args.prefill_block
            metadata["dtype"] = str(model.dtype).removeprefix("torch.")
        elif args.only == "vocoder":
            dc = speech_tok.config.decoder_config
            metadata["vocoder_dtype"] = vocoder_dtype_name
            metadata["vocoder_static_frames"] = args.vocoder_frames
            metadata["upsample_rate"] = int(speech_tok.decoder.total_upsample)
            metadata["vocoder_config"] = {
                "num_quantizers": dc.num_quantizers,
                "sliding_window": dc.sliding_window,
                "upsample_rates": list(dc.upsample_rates),
                "upsampling_ratios": list(dc.upsampling_ratios),
            }
        metadata["torch"] = torch.__version__
        metadata["transformers"] = transformers.__version__
    else:
        cfg = model.config
        tc = cfg.talker_config
        cp = tc.code_predictor_config
        dc = speech_tok.config.decoder_config
        gen_cfg_path = ckpt_dir / "generation_config.json"
        gen_cfg = json.loads(gen_cfg_path.read_text(encoding="utf-8")) if gen_cfg_path.exists() else {}

        metadata = {
            "format_version": FORMAT_VERSION,
            "task": "tts",
            "tts_model_type": cfg.tts_model_type,
            "tts_model_size": cfg.tts_model_size,
            "supports_instruct": cfg.tts_model_type == "voice_design"
            or (cfg.tts_model_type == "custom_voice" and "0b6" not in str(cfg.tts_model_size).lower()),
            "tokenizer_type": cfg.tokenizer_type,
            "dtype": str(model.dtype).removeprefix("torch."),
            "vocoder_dtype": vocoder_dtype_name,
            "vocoder_static_frames": args.vocoder_frames,
            "opset": 24,
            "batch_size": 1,
            "cache_capacity": args.cache_capacity,
            "prefill_block": args.prefill_block,
            "cp_cache_capacity": cp.num_code_groups,
            "sample_rate": 24000,
            "upsample_rate": int(speech_tok.decoder.total_upsample),
            "talker_config": {
                "hidden_size": tc.hidden_size,
                "text_hidden_size": tc.text_hidden_size,
                "vocab_size": tc.vocab_size,
                "text_vocab_size": tc.text_vocab_size,
                "num_hidden_layers": tc.num_hidden_layers,
                "num_attention_heads": tc.num_attention_heads,
                "num_key_value_heads": tc.num_key_value_heads,
                "head_dim": tc.head_dim,
                "num_code_groups": tc.num_code_groups,
                "codec_eos_token_id": tc.codec_eos_token_id,
                "codec_think_id": tc.codec_think_id,
                "codec_nothink_id": tc.codec_nothink_id,
                "codec_think_bos_id": tc.codec_think_bos_id,
                "codec_think_eos_id": tc.codec_think_eos_id,
                "codec_pad_id": tc.codec_pad_id,
                "codec_bos_id": tc.codec_bos_id,
            },
            "code_predictor_config": {
                "hidden_size": cp.hidden_size,
                "vocab_size": cp.vocab_size,
                "num_hidden_layers": cp.num_hidden_layers,
                "num_attention_heads": cp.num_attention_heads,
                "num_key_value_heads": cp.num_key_value_heads,
                "head_dim": cp.head_dim,
                "num_code_groups": cp.num_code_groups,
            },
            "vocoder_config": {
                "num_quantizers": dc.num_quantizers,
                "sliding_window": dc.sliding_window,
                "upsample_rates": list(dc.upsample_rates),
                "upsampling_ratios": list(dc.upsampling_ratios),
            },
            "special_tokens": {
                "im_start_token_id": cfg.im_start_token_id,
                "im_end_token_id": cfg.im_end_token_id,
                "tts_pad_token_id": cfg.tts_pad_token_id,
                "tts_bos_token_id": cfg.tts_bos_token_id,
                "tts_eos_token_id": cfg.tts_eos_token_id,
            },
            "speaker_ids": dict(tc.spk_id or {}),
            "speaker_dialect": dict(tc.spk_is_dialect or {}),
            "language_ids": dict(tc.codec_language_id or {}),
            "generation_defaults": gen_cfg,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "source": {"model": args.model, "revision": args.revision},
        }
    save_metadata(args.output, metadata)
    print(f"Wrote metadata to {args.output / 'metadata.json'}", flush=True)


if __name__ == "__main__":
    main()
